"""The audit of the GaitVibe sessions (data): the L/R score model trained by the ImbalanSense audit on every Stage 2
OpenGo insole text export, and with the right foot shifted further (gaitvibe.inject_ms, both signs).

Correction: among the candidate shifts 0 (as exported), +start_off (head) and +end_off (tail), each moved to its
curve's local maximum within +/- gaitvibe.refine_ms, the one of the highest score; a candidate beyond the wide sweep
gets a sweep centred on it (score.Scorer.curves(center=)); where long gaps leave no full-length window, shorter ones
(shrink). The session corrected by it (R'[i] = R[i + c]) is scored again (P(desync) after, from a curve reaching c +/-
the sweep).

Writes to paths.out: model/ (the encoder and heads copied from paths.model, the model-level tables and the corpus
tables it reports), gaitvibe.csv (per session and shift: features and P(desync) per head), gaitvibe_curves.npz (per
session the mean curve over the wide sweep, and around a correction beyond it) and gaitvibe_corrected.csv (per session:
the correction and P(desync) before and after per head)."""

import json
import shutil
import time

import numpy as np
import pandas as pd

from audits.imbalansense.calibrate import MODELS, predict
from audits.imbalansense.score import Scorer, features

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
        lo, hi = max(0, j0 - refine), min(len(cv), j0 + refine + 1)
        j = lo + int(np.argmax(cv[lo:hi]))
        peaks[name] = (cen + j - half, float(cv[j]))
    if not peaks:
        return None
    k = max(peaks.values(), key=lambda v: v[1])[0]
    return k, ' = '.join(n for n, (v, _) in peaks.items() if abs(v - k) * g <= 20)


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
    refine = cfg['gaitvibe']['refine_ms'] // g
    half = refine + inner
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

        def around(model, c):
            """A curve reaching c +/- (refine + the sweep): the wide one if it does, else one centred on c."""
            if model in mean and abs(c) + half <= span:
                return mean[model], 0, span
            cv, _ = sc[model].curves(L, R, half, cfg, bad=bad, center=c, shrink=True)
            return None if cv is None else (cv.mean(axis=0), c, half)

        best = correction(lambda c: around('ours', c), info, g, refine)
        c = dict(meta(info), correction_ms=None if best is None else best[0] * g,
                 correction_rows=None if best is None else int(best[0]),
                 candidate=None if best is None else best[1])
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
