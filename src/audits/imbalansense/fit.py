"""The audit of the ImbalanSense recordings (data): the model on every recording as exported, and with the right foot
shifted further (evaluation.imbalansense_inject_ms, both signs).

Correction: among the candidate shifts 0 (as exported), +start_off (head) and +end_off (tail), each moved to its
curve's local maximum within +/- imbalansense.refine_ms, the one of the highest score; a candidate beyond the wide
sweep gets a sweep centred on it (score.Scorer.curves(center=)); where long gaps leave no full-length window, shorter
ones (shrink). The recording corrected by it (R'[i] = R[i + c]) is scored again (P(desync) after, from a curve
reaching c +/- the sweep).

Writes to paths.out: imbalansense.csv (per recording and shift: features and P(desync) per head),
imbalansense_curves.npz (per recording the mean curve over the wide span, and around a correction beyond it) and
imbalansense_corrected.csv (per recording: the correction and P(desync) before and after per head)."""

import json

import numpy as np
import pandas as pd

from .calibrate import MODELS, predict, scorers, signed, wide_span
from .data import read, timing_class
from .score import features
from .settings import resolve


def correction(around, timing, g, refine):
    """(shift in frames, which candidates) of the highest refined candidate: per candidate (as exported, head, tail)
    the peak of the curve around it (``around(c)``: (curve, its centre, its half-width) or None) within +/- refine
    frames; named after every candidate whose peak lies within 20 ms of the winner (e.g. 'head = tail' where both ends
    agree); None without one."""
    peaks = {}
    for name, ms in (('as exported', 0.0), ('head', timing['start_off_ms']), ('tail', timing['end_off_ms'])):
        c = int(round(ms / g))
        got = around(c)
        if got is None:
            continue
        cv, cen, half = got
        j0 = c - cen + half
        j = j0 - refine + int(np.argmax(cv[j0 - refine:j0 + refine + 1]))
        peaks[name] = (cen + j - half, float(cv[j]))
    if not peaks:
        return None
    k = max(peaks.values(), key=lambda v: v[1])[0]
    return k, ' = '.join(n for n, (v, _) in peaks.items() if abs(v - k) * g <= 20)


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
    refine = cfg['imbalansense']['refine_ms'] // g
    half = refine + inner
    rows, corr, curves, ids = [], [], {m: [] for m in MODELS}, []
    local_centre, locals_ = [], {m: [] for m in MODELS}
    for path in sorted((root / 'raw_recordings').glob('*.txt')):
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

        def around(model, c):
            """A curve reaching c +/- (refine + the sweep): the wide one if it does, else one centred on c."""
            if model in mean and abs(c) + half <= span:
                return mean[model], 0, span
            cv, _ = sc[model].curves(L, R, half, cfg, bad=bad, center=c, shrink=True)
            return None if cv is None else (cv.mean(axis=0), c, half)

        best = correction(lambda c: around('ours', c), timing, g, refine)
        c = dict(info, correction_ms=None if best is None else best[0] * g, candidate=None if best is None else best[1])
        local = {m: np.full(2 * half + 1, np.nan, np.float32) for m in MODELS}
        centre = 0
        if best is not None:
            for model in MODELS:
                for when, d in (('before', 0), ('after', best[0])):
                    got = around(model, d)
                    if got is None:
                        continue
                    cv, cen, hw = got
                    corr.append(dict(c, model=model, when=when, shift_ms=d * g, n_windows=1,
                                     **features(cv, d - cen, inner, g)))
                    if when == 'after' and cen != 0:
                        local[model], centre = cv.astype(np.float32), cen
        else:
            corr.append(dict(c, model='ours', when='before', n_windows=0))
        local_centre.append(centre)
        for m in MODELS:
            locals_[m].append(local[m])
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
