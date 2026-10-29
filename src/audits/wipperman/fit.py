"""Apply the existing ImbalanSense L/R model to Wipperman's bilateral raw exports, without retraining.
Refine rising candidate boundaries; weak internal peaks get a bounded, window-confirmed fallback.
The raw-score gain and gait-period guards do not use P(desync) as an optimization target.
"""

import hashlib
import json
import time

import numpy as np
import pandas as pd

from audits.imbalansense.calibrate import MODELS, predict
from audits.imbalansense.score import Scorer, features

from .data import insole_files, read
from .settings import resolve
from .signals import confirm_peak, stride_ms

from audits.gaitvibe.fit import meta, prepare_model as copy_model, signed
from audit_core.lr_refine import adaptive_correction

DATA_COLUMNS = ['take', 'subject', 'condition', 'duration_s', 'timing', 'start_off_ms', 'span_diff_ms', 'end_off_ms',
                'gap_rows_l', 'gap_rows_r', 'omitted_rows', 'long_gap_rows', 'model', 'shift_ms', 'n_windows', 's0',
                'sbest', 'abs_best_ms', 'sharp', 'best_ms', 'label', 'p_platt', 'p_logit']
CORRECTED_COLUMNS = ['take', 'subject', 'condition', 'duration_s', 'timing', 'start_off_ms', 'span_diff_ms',
                     'end_off_ms', 'gap_rows_l', 'gap_rows_r', 'omitted_rows', 'long_gap_rows', 'correction_ms',
                     'correction_rows', 'candidate', 'model', 'when', 'shift_ms', 'n_windows', 's0', 'sbest',
                     'abs_best_ms', 'sharp', 'best_ms', 'label', 'p_platt', 'p_logit']
REFINEMENT_COLUMNS = ['initial_correction_ms', 'refinement_ms', 'refinement_limit_ms', 'refinement_status',
                      'score_gain', 'stride_ms', 'search_boundary', 'periodic_rejected', 'rescue_status',
                      'rescue_correction_ms', 'rescue_score', 'rescue_vote_fraction', 'rescue_windows']
CORRECTED_COLUMNS += REFINEMENT_COLUMNS


def prepare_model(cfg):
    """Copy the trained artifacts unchanged and record hashes proving their provenance; no training stage."""
    dst = copy_model(cfg)
    import yaml
    model_cfg = yaml.safe_load((dst / 'config.yaml').read_text())
    for key in ('grid_ms', 'channels', 'window_samples'):
        if model_cfg['data'][key] != cfg['data'][key]:
            raise SystemExit(f'data.{key} must match the trained model')
    manifest = dict(source=str(resolve(cfg['paths']['model'])), training=False, calibration=False,
                    sha256={name: hashlib.sha256((dst / name).read_bytes()).hexdigest()
                            for name in ('best.pt', 'norm.npz', 'heads.json', 'config.yaml')})
    (dst / 'provenance.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return dst


def wide_span(cfg):
    """The wide sweep's half-width in frames (wipperman.sweep_ms)."""
    return cfg['wipperman']['sweep_ms'] // cfg['data']['grid_ms']


def run(cfg):
    """Score and correct every session; write the tables."""
    out = resolve(cfg['paths']['out'])
    out.mkdir(parents=True, exist_ok=True)
    model_dir = prepare_model(cfg)
    sc = {m: Scorer(model_dir) for m in MODELS}
    heads = json.load(open(model_dir / 'heads.json'))
    g = cfg['data']['grid_ms']
    span, inner = wide_span(cfg), cfg['session']['span_ms'] // g
    shifts = signed(cfg['wipperman']['inject_ms'])
    half = max(cfg['wipperman']['max_refine_ms'] // g + inner, cfg['wipperman']['rescue_max_ms'] // g + 1)
    files = insole_files(resolve(cfg['paths']['wipperman']))
    rows, corr, takes = [], [], []
    curves = {m: [] for m in MODELS}
    local_centre, locals_ = [], {m: [] for m in MODELS}
    started = time.time()
    for k, path in enumerate(files, 1):
        L, R, bad, info = read(path, cfg['data']['max_gap_frames'])
        takes.append(info['take'])
        mean = {}
        for model in MODELS:
            c, starts = sc[model].curves(L, R, span, cfg, bad=bad, shrink=True)
            # Short recordings cannot cover +/-2.2 s plus a scoring window. Keep the trained head's
            # full +/-200 ms sweep and all injected shifts; unsearched outer shifts remain NaN.
            used_span = span
            if c is None:
                used_span = max(inner + max(abs(d) for d in shifts) // g, half)
                c, starts = sc[model].curves(L, R, used_span, cfg, bad=bad, shrink=True)
            if c is None:
                rows.append(dict(meta(info), model=model, shift_ms=0, n_windows=0))
                curves[model].append(np.full(2 * span + 1, np.nan, np.float32))
                continue
            curve = np.full(2 * span + 1, np.nan)
            curve[span - used_span:span + used_span + 1] = c.mean(axis=0)
            mean[model] = curve
            curves[model].append(curve.astype(np.float32))
            for d in shifts:
                rows.append(dict(meta(info), model=model, shift_ms=d, n_windows=len(starts),
                                 **features(curve, int(round(d / g)), inner, g)))

        local_cache = {}

        def around(model, c):
            """A curve reaching c +/- (refine + the sweep): the wide one if it does, else one centred on c."""
            if (model in mean and abs(c) + half <= span
                    and np.isfinite(mean[model][span + c - half:span + c + half + 1]).all()):
                return mean[model], 0, span
            key = (model, c)
            if key not in local_cache:
                cv, _ = sc[model].curves(L, R, half, cfg, bad=bad, center=c, shrink=True)
                local_cache[key] = None if cv is None else (cv.mean(axis=0), c, half)
            return local_cache[key]

        period = stride_ms(L, R, bad, cfg)
        best = adaptive_correction(lambda c: around('ours', c), info, g, cfg['wipperman'], period,
                                   confirm=lambda rows: confirm_peak(sc['ours'], L, R, bad, cfg, rows, cfg['wipperman']))
        empty = dict(correction_ms=None, correction_rows=None, candidate=None,
                     **{key: None for key in REFINEMENT_COLUMNS})
        c = dict(meta(info), **(empty if best is None else best))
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
        if k % 10 == 0 or k == len(files):
            print(f'  fit [{k}/{len(files)}] {info["take"]} ({time.time() - started:.0f} s)', flush=True)

    df = pd.DataFrame(rows).reindex(columns=DATA_COLUMNS)
    df['label'] = -1
    usable = df['n_windows'] > 0
    df = pd.concat([predict(df[usable].reset_index(drop=True), heads), df[~usable]], ignore_index=True)
    df = df.reindex(columns=DATA_COLUMNS)
    df.to_csv(out / 'wipperman.csv', index=False)
    np.savez(out / 'wipperman_curves.npz', take=np.array(takes), span=span, grid_ms=g, local_half=half,
             local_centre=np.array(local_centre), **{m: np.stack(v) for m, v in curves.items()},
             **{f'local_{m}': np.stack(v) for m, v in locals_.items()})
    cd = pd.DataFrame(corr).reindex(columns=CORRECTED_COLUMNS)
    cd['label'] = -1
    ok = cd['n_windows'] > 0
    cd = pd.concat([predict(cd[ok].reset_index(drop=True), heads), cd[~ok]], ignore_index=True)
    cd = cd.reindex(columns=CORRECTED_COLUMNS)
    cd.to_csv(out / 'wipperman_corrected.csv', index=False)
    d0 = df[df['shift_ms'] == 0]
    usable = d0[d0['n_windows'] > 0]
    print(f'Wipperman: {d0["take"].nunique()} sessions; usable: '
          + ', '.join(f'{m} {g["take"].nunique()}' for m, g in usable.groupby('model')), flush=True)
    best_of = cd[cd['model'] == 'ours'].drop_duplicates('take').set_index('take')
    print('  corrections (ms): ' + str(best_of['correction_ms'].value_counts(dropna=False).head(12).to_dict()))
    print(f'  flagged before (logit): '
          f'{int((best_of[best_of["when"] == "before"]["p_logit"] >= 0.5).sum()) if (best_of["when"] == "before").any() else 0}',
          flush=True)
    return out
