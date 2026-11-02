"""The audit of the GaitVibe sessions (data): the L/R score model trained by the ImbalanSense audit on every Stage 2
OpenGo insole text export, and with the right foot shifted further (gaitvibe.inject_ms, both signs).

Correction: audit_core.lr_refine's bounded adaptive search around 0/head/tail, with rising-boundary
expansion, score-gain and gait-period guards, and a window-confirmed weak-peak fallback. Candidate-centred
sweeps cover hypotheses outside the wide curve; shorter windows handle long gaps. R'[i] = R[i + c].
The corrected recording is scored again; P(desync) is diagnostic, never the selection objective.

Writes to paths.out: model/ (the encoder and heads copied from paths.model, the model-level tables and the corpus
tables it reports), gaitvibe.csv (per session and shift: features and P(desync) per head), gaitvibe_curves.npz (per
session the mean curve over the wide sweep, and around a correction beyond it) and gaitvibe_corrected.csv (per session:
the correction and P(desync) before and after per head)."""

import json
import shutil
import time

import numpy as np
import pandas as pd

from audit_core.lr_refine import REFINEMENT_COLUMNS

from audits.imbalansense.calibrate import MODELS, predict
from audits.imbalansense.score import Scorer, features, refinement

from .data import insole_files, read
from .settings import resolve

# The files of the ImbalanSense audit (paths.model) the GaitVibe audit applies and reports: the encoder, the heads and
# the model-level tables the report's training, held-out and calibration sections read.
MODEL_FILES = ('best.pt', 'norm.npz', 'heads.json', 'config.yaml', 'metrics.csv', 'evaluation.csv',
               'rates_by_shift.csv', 'sessions_test.csv', 'split.csv')

DATA_COLUMNS = ['take', 'subject', 'condition', 'duration_s', 'timing', 'start_off_ms', 'span_diff_ms', 'end_off_ms',
                'gap_rows_l', 'gap_rows_r', 'omitted_rows', 'long_gap_rows', 'model', 'shift_ms', 'n_windows', 's0',
                'sbest', 'abs_best_ms', 'sharp', 'best_ms', 'label', 'p_platt', 'p_logit']
CORRECTED_COLUMNS = ['take', 'subject', 'condition', 'duration_s', 'timing', 'start_off_ms', 'span_diff_ms',
                     'end_off_ms', 'gap_rows_l', 'gap_rows_r', 'omitted_rows', 'long_gap_rows', 'correction_ms',
                     'correction_rows', 'candidate', 'model', 'when', 'shift_ms', 'n_windows', 's0', 'sbest',
                     'abs_best_ms', 'sharp', 'best_ms', 'label', 'p_platt', 'p_logit']
CORRECTED_COLUMNS += REFINEMENT_COLUMNS


def prepare_model(cfg):
    """paths.out/model: the L/R encoder, its heads and the model-level tables copied from paths.model (the
    ImbalanSense audit's output), and its corpus tables under model/corpus; returns the directory."""
    out = resolve(cfg['paths']['out'])
    dst = out / 'model'
    src = resolve(cfg['paths']['model'])
    missing = [name for name in MODEL_FILES if not (src / name).exists()]
    if missing:
        raise SystemExit(f'{src}: missing {missing} (paths.model: run the ImbalanSense audit first)')
    (dst / 'corpus').mkdir(parents=True, exist_ok=True)
    for name in MODEL_FILES:
        shutil.copyfile(src / name, dst / name)
    corpus = resolve(cfg['paths']['model_corpus'])
    tables = sorted(corpus.glob('*.csv'))
    if not tables:
        raise SystemExit(f'{corpus}: no *.csv (paths.model_corpus: the corpus stage\'s tables)')
    for table in tables:
        shutil.copyfile(table, dst / 'corpus' / table.name)
    return dst


def signed(shifts):
    """Each shift with both signs (0 once), in increasing order."""
    return sorted({s for v in shifts for s in (v, -v)})


def wide_span(cfg):
    """The wide sweep's half-width in frames (gaitvibe.sweep_ms)."""
    return cfg['gaitvibe']['sweep_ms'] // cfg['data']['grid_ms']


def meta(info):
    """A table row's session metadata (both tables)."""
    return dict(take=info['take'], subject=info['subject'], condition=info['condition'],
                duration_s=info['duration_s'], timing=info['timing'], start_off_ms=info['start_off_ms'],
                span_diff_ms=info['span_diff_ms'], end_off_ms=info['end_off_ms'], gap_rows_l=info['gap_rows_l'],
                gap_rows_r=info['gap_rows_r'], omitted_rows=info['omitted_rows'],
                long_gap_rows=info['long_gap_rows'])


def run(cfg):
    """Score and correct every session; write the tables."""
    out = resolve(cfg['paths']['out'])
    out.mkdir(parents=True, exist_ok=True)
    model_dir = prepare_model(cfg)
    sc = {m: Scorer(model_dir) for m in MODELS}
    heads = json.load(open(model_dir / 'heads.json'))
    g = cfg['data']['grid_ms']
    span, inner = wide_span(cfg), cfg['session']['span_ms'] // g
    shifts = signed(cfg['gaitvibe']['inject_ms'])
    options = cfg['gaitvibe']
    half = max(options['max_refine_ms'] // g + inner, options['rescue_max_ms'] // g + 1)
    files = insole_files(resolve(cfg['paths']['gaitvibe']))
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
            if c is None:
                rows.append(dict(meta(info), model=model, shift_ms=0, n_windows=0))
                curves[model].append(np.full(2 * span + 1, np.nan, np.float32))
                continue
            mean[model] = curve = c.mean(axis=0)
            curves[model].append(curve.astype(np.float32))
            for d in shifts:
                rows.append(dict(meta(info), model=model, shift_ms=d, n_windows=len(starts),
                                 **features(curve, int(round(d / g)), inner, g)))

        best, around, half = refinement(sc, L, R, bad, info, cfg, options, mean, span)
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
    df.to_csv(out / 'gaitvibe.csv', index=False)
    np.savez(out / 'gaitvibe_curves.npz', take=np.array(takes), span=span, grid_ms=g, local_half=half,
             local_centre=np.array(local_centre), **{m: np.stack(v) for m, v in curves.items()},
             **{f'local_{m}': np.stack(v) for m, v in locals_.items()})
    cd = pd.DataFrame(corr).reindex(columns=CORRECTED_COLUMNS)
    cd['label'] = -1
    ok = cd['n_windows'] > 0
    cd = pd.concat([predict(cd[ok].reset_index(drop=True), heads), cd[~ok]], ignore_index=True)
    cd = cd.reindex(columns=CORRECTED_COLUMNS)
    cd.to_csv(out / 'gaitvibe_corrected.csv', index=False)
    d0 = df[df['shift_ms'] == 0]
    usable = d0[d0['n_windows'] > 0]
    print(f'GaitVibe: {d0["take"].nunique()} sessions; usable: '
          + ', '.join(f'{m} {g["take"].nunique()}' for m, g in usable.groupby('model')), flush=True)
    best_of = cd[cd['model'] == 'ours'].drop_duplicates('take').set_index('take')
    print('  corrections (ms): ' + str(best_of['correction_ms'].value_counts(dropna=False).head(12).to_dict()))
    print(f'  flagged before (logit): '
          f'{int((best_of[best_of["when"] == "before"]["p_logit"] >= 0.5).sum()) if (best_of["when"] == "before").any() else 0}',
          flush=True)
    return out
