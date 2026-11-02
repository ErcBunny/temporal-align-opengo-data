"""The audit of the ImbalanSense recordings (data): the model on every recording as exported, and with the right foot
shifted further (evaluation.imbalansense_inject_ms, both signs).

Correction: audit_core.lr_refine's bounded adaptive search around 0/head/tail, with rising-boundary
expansion, score-gain and gait-period guards, and a window-confirmed weak-peak fallback. Candidate-centred
sweeps cover hypotheses outside the wide curve; shorter windows handle long gaps. R'[i] = R[i + c].
The corrected recording is scored again; P(desync) is diagnostic, never the selection objective.

Writes to paths.out: imbalansense.csv (per recording and shift: features and P(desync) per head),
imbalansense_curves.npz (per recording the mean curve over the wide span, and around a correction beyond it) and
imbalansense_corrected.csv (per recording: the correction and P(desync) before and after per head)."""

import json
import time

import numpy as np
import pandas as pd

from audit_core.lr_refine import REFINEMENT_COLUMNS

from .calibrate import MODELS, predict, scorers, signed, wide_span
from .data import read, timing_class
from .score import features, refinement
from .settings import resolve


def run(cfg):
    """Score and correct every recording; write the tables."""
    out = resolve(cfg['paths']['out'])
    root = resolve(cfg['paths']['imbalansense'])
    meta = pd.read_csv(root / 'metadata.csv')
    meta = meta.set_index('recording_id')
    sc = scorers(cfg)
    heads = json.load(open(out / 'heads.json'))
    span, g = wide_span(cfg), cfg['data']['grid_ms']
    inner = cfg['session']['span_ms'] // g
    shifts = signed(cfg['evaluation']['imbalansense_inject_ms'])
    options = cfg['imbalansense']
    half = max(options['max_refine_ms'] // g + inner, options['rescue_max_ms'] // g + 1)
    rows, corr, curves, ids = [], [], {m: [] for m in MODELS}, []
    local_centre, locals_ = [], {m: [] for m in MODELS}
    files = sorted((root / 'raw_recordings').glob('*.txt'))
    started = time.time()
    for k, path in enumerate(files, 1):
        rid = path.stem
        L, R, bad, timing = read(path, cfg['corpus']['max_gap_frames'])
        info = dict(recording=rid, timing=timing_class(timing['start_off_ms'], timing['span_diff_ms']), **timing)
        if rid in meta.index:
            m = meta.loc[rid]
            info.update(user=m['user'], condition=m['condition'], intensity=m['intensity'])
        mean = {}
        for model in MODELS:
            c, starts = sc[model].curves(L, R, span, cfg, bad=bad, shrink=True)
            if c is None:
                rows.append(dict(info, model=model, shift_ms=0, n_windows=0))
                curves[model].append(np.full(2 * span + 1, np.nan, np.float32))
                continue
            mean[model] = curve = c.mean(axis=0)
            curves[model].append(curve.astype(np.float32))
            for d in shifts:
                rows.append(dict(info, model=model, shift_ms=d, n_windows=len(starts),
                                 **features(curve, int(round(d / g)), inner, g)))
        ids.append(rid)

        best, around, half = refinement(sc, L, R, bad, timing, cfg, options, mean, span)
        empty = dict(correction_ms=None, correction_rows=None, candidate=None,
                     **{key: None for key in REFINEMENT_COLUMNS})
        c = dict(info, **(empty if best is None else best))
        local = {m: np.full(2 * half + 1, np.nan, np.float32) for m in MODELS}
        centre = 0
        if best is not None:
            for model in MODELS:
                for when, d in (('before', 0), ('after', best['correction_rows'])):
                    got = around(model, d)
                    if got is None:
                        continue
                    cv, cen, hw = got
                    corr.append(dict(c, model=model, when=when, shift_ms=d * g, n_windows=1,
                                     **features(cv, d - cen, inner, g)))
                    if when == 'after' and hw == half:
                        local[model], centre = cv.astype(np.float32), cen
        else:
            corr.append(dict(c, model='ours', when='before', n_windows=0))
        local_centre.append(centre)
        for m in MODELS:
            locals_[m].append(local[m])
        if k % 50 == 0 or k == len(files):
            print(f'  fit [{k}/{len(files)}] {rid} ({time.time() - started:.0f} s)', flush=True)
    df = pd.DataFrame(rows)
    df['label'] = -1
    usable = df['n_windows'] > 0
    pred = predict(df[usable].reset_index(drop=True), heads)
    df = pd.concat([pred, df[~usable]], ignore_index=True)
    df.to_csv(out / 'imbalansense.csv', index=False)
    np.savez(out / 'imbalansense_curves.npz', recording=np.array(ids), span=span, grid_ms=g, local_half=half,
             local_centre=np.array(local_centre), **{m: np.stack(v) for m, v in curves.items()},
             **{f'local_{m}': np.stack(v) for m, v in locals_.items()})
    cd = pd.DataFrame(corr)
    cd['label'] = -1
    ok = cd['n_windows'] > 0
    cd = pd.concat([predict(cd[ok].reset_index(drop=True), heads), cd[~ok]], ignore_index=True)
    cd.to_csv(out / 'imbalansense_corrected.csv', index=False)
    d0 = df[(df['shift_ms'] == 0)]
    print(f'ImbalanSense: {d0["recording"].nunique()} recordings; usable: '
          + ', '.join(f'{m} {int((g["n_windows"] > 0).sum())}' for m, g in d0.groupby('model')), flush=True)
