"""Shared inference, calibrated heads and output tables for learned L/R audits."""

import shutil
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .configspec import resolve
from .lr_refine import REFINEMENT_COLUMNS
from .lr_score import features, refinement
from . import lr_snapshot

MODELS = ('ours',)
MODEL_FILES = ('best.pt', 'norm.npz', 'heads.json', 'config.yaml', 'metrics.csv', 'evaluation.csv',
               'rates_by_shift.csv', 'sessions_test.csv', 'split.csv')
DATA_COLUMNS = ['take', 'subject', 'condition', 'duration_s', 'timing', 'start_off_ms', 'span_diff_ms', 'end_off_ms',
                'gap_rows_l', 'gap_rows_r', 'omitted_rows', 'long_gap_rows', 'model', 'shift_ms', 'n_windows', 's0',
                'sbest', 'abs_best_ms', 'sharp', 'best_ms', 'label', 'p_platt', 'p_logit']
CORRECTED_COLUMNS = ['take', 'subject', 'condition', 'duration_s', 'timing', 'start_off_ms', 'span_diff_ms',
                     'end_off_ms', 'gap_rows_l', 'gap_rows_r', 'omitted_rows', 'long_gap_rows', 'correction_ms',
                     'correction_rows', 'candidate', 'model', 'when', 'shift_ms', 'n_windows', 's0', 'sbest',
                     'abs_best_ms', 'sharp', 'best_ms', 'label', 'p_platt', 'p_logit'] + REFINEMENT_COLUMNS


def signed(shifts):
    """Each shift with both signs (zero once), in increasing order."""
    return sorted({s for v in shifts for s in (v, -v)})


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def predict(rows, heads):
    """Apply unchanged calibrated Platt and logistic heads."""
    out = rows.copy()
    for name in ('platt', 'logit'):
        out[f'p_{name}'] = np.nan
        for model, head in heads.items():
            sel = out['model'] == model
            h = head[name]
            x = (out.loc[sel, h['columns']].to_numpy(float) - h['mean']) / h['std']
            out.loc[sel, f'p_{name}'] = sigmoid(x @ np.array(h['coef']) + h['intercept'])
    return out


def copy_model(cfg):
    """Copy inference artifacts and model/corpus report tables without retraining."""
    dst, src = resolve(cfg['paths']['out']) / 'model', resolve(cfg['paths']['model'])
    missing = [name for name in MODEL_FILES if not (src / name).exists()]
    if missing:
        raise SystemExit(f'{src}: missing {missing} (paths.model: run the ImbalanSense audit first)')
    tables = lr_snapshot.tables(src, fallback=resolve(cfg['paths']['model_corpus']))
    (dst / 'corpus').mkdir(parents=True, exist_ok=True)
    for name in MODEL_FILES:
        shutil.copyfile(src / name, dst / name)
    for table in tables.values():
        shutil.copyfile(table, dst / 'corpus' / table.name)
    if (src / lr_snapshot.MANIFEST).exists():
        shutil.copyfile(src / lr_snapshot.MANIFEST, dst / lr_snapshot.MANIFEST)
    else:
        (dst / lr_snapshot.MANIFEST).unlink(missing_ok=True)
    return dst


def session_metadata(info):
    """Common raw-export session columns, in their established output order."""
    return {key: info[key] for key in DATA_COLUMNS[:12]}


@dataclass
class Scores:
    rows: list
    corrected: list
    ids: list
    curves: dict
    local_curves: dict
    local_centres: list
    half: int


def score_recordings(files, read, cfg, scorers, options, span, shifts, *, id_column='take',
                     metadata=lambda info: info, short_sweep=False, progress_every=10):
    """One inference loop; dataset adapters retain readers and metadata.

    Only raw-export audits that already used a shorter wide sweep enable
    ``short_sweep``. Unsearched outer shifts remain NaN, never invented scores.
    Candidate selection and window confirmation use the existing scorer.
    """
    grid = cfg['data']['grid_ms']
    inner = cfg['session']['span_ms'] // grid
    half = max(options['max_refine_ms'] // grid + inner, options['rescue_max_ms'] // grid + 1)
    rows, corrected, ids = [], [], []
    curves, local_curves = ({model: [] for model in scorers} for _ in range(2))
    local_centres, started = [], time.time()
    for k, path in enumerate(files, 1):
        left, right, bad, info = read(path)
        ids.append(info[id_column])
        meta = metadata(info)
        mean = {}
        for model, scorer in scorers.items():
            c, starts = scorer.curves(left, right, span, cfg, bad=bad, shrink=True)
            used_span = span
            if short_sweep and c is None:
                used_span = max(inner + max(abs(d) for d in shifts) // grid, half)
                c, starts = scorer.curves(left, right, used_span, cfg, bad=bad, shrink=True)
            if c is None:
                rows.append(dict(meta, model=model, shift_ms=0, n_windows=0))
                curves[model].append(np.full(2 * span + 1, np.nan, np.float32))
                continue
            if short_sweep:
                curve = np.full(2 * span + 1, np.nan)
                curve[span - used_span:span + used_span + 1] = c.mean(axis=0)
            else:
                curve = c.mean(axis=0)
            mean[model] = curve
            curves[model].append(curve.astype(np.float32))
            for shift in shifts:
                rows.append(dict(meta, model=model, shift_ms=shift, n_windows=len(starts),
                                 **features(curve, int(round(shift / grid)), inner, grid)))

        best, around, half = refinement(scorers, left, right, bad, info, cfg, options, mean, span)
        empty = dict(correction_ms=None, correction_rows=None, candidate=None,
                     **{key: None for key in REFINEMENT_COLUMNS})
        correction = dict(meta, **(empty if best is None else best))
        local = {model: np.full(2 * half + 1, np.nan, np.float32) for model in scorers}
        centre = 0
        if best is not None:
            for model in scorers:
                for when, shift in (('before', 0), ('after', best['correction_rows'])):
                    got = around(model, shift)
                    if got is None:
                        continue
                    curve, cen, width = got
                    corrected.append(dict(correction, model=model, when=when, shift_ms=shift * grid, n_windows=1,
                                          **features(curve, shift - cen, inner, grid)))
                    if when == 'after' and width == half:
                        local[model], centre = curve.astype(np.float32), cen
        else:
            corrected.append(dict(correction, model='ours', when='before', n_windows=0))
        local_centres.append(centre)
        for model in scorers:
            local_curves[model].append(local[model])
        if k % progress_every == 0 or k == len(files):
            print(f'  fit [{k}/{len(files)}] {info[id_column]} ({time.time() - started:.0f} s)', flush=True)
    return Scores(rows, corrected, ids, curves, local_curves, local_centres, half)


def write_scores(out, name, scores, cfg, heads, span, *, id_column='take', columns=None, corrected_columns=None):
    """Write existing table and curve formats, retaining row/column order."""
    def table(rows, columns):
        frame = pd.DataFrame(rows)
        if columns is not None:
            frame = frame.reindex(columns=columns)
        frame['label'] = -1
        usable = frame['n_windows'] > 0
        frame = pd.concat([predict(frame[usable].reset_index(drop=True), heads), frame[~usable]], ignore_index=True)
        return frame if columns is None else frame.reindex(columns=columns)
    frame = table(scores.rows, columns)
    frame.to_csv(out / f'{name}.csv', index=False)
    np.savez(out / f'{name}_curves.npz', **{id_column: np.array(scores.ids)}, span=span,
             grid_ms=cfg['data']['grid_ms'], local_half=scores.half, local_centre=np.array(scores.local_centres),
             **{model: np.stack(values) for model, values in scores.curves.items()},
             **{f'local_{model}': np.stack(values) for model, values in scores.local_curves.items()})
    corrected = table(scores.corrected, corrected_columns)
    corrected.to_csv(out / f'{name}_corrected.csv', index=False)
    return frame, corrected


def print_session_summary(name, frame, corrected):
    before = frame[frame['shift_ms'] == 0]
    usable = before[before['n_windows'] > 0]
    print(f'{name}: {before["take"].nunique()} sessions; usable: '
          + ', '.join(f'{model} {rows["take"].nunique()}' for model, rows in usable.groupby('model')), flush=True)
    best = corrected[corrected['model'] == 'ours'].drop_duplicates('take').set_index('take')
    print('  corrections (ms): ' + str(best['correction_ms'].value_counts(dropna=False).head(12).to_dict()))
    print(f'  flagged before (logit): '
          f'{int((best[best["when"] == "before"]["p_logit"] >= 0.5).sum()) if (best["when"] == "before").any() else 0}',
          flush=True)
