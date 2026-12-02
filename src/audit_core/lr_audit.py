"""Shared inference, calibrated heads and output tables for learned L/R audits."""

import shutil
import time
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .configspec import resolve
from .lr_refine import REFINEMENT_COLUMNS
from .lr_score import features, refinement
from . import lr_snapshot

MODELS = ('ours',)
FEATURE_SUPPORT_COLUMNS = ['feature_window_samples', 'feature_protocol', 'feature_status']
MODEL_FILES = ('best.pt', 'norm.npz', 'heads.json', 'config.yaml', 'metrics.csv', 'evaluation.csv',
               'rates_by_shift.csv', 'sessions_test.csv', 'split.csv')
DATA_COLUMNS = ['take', 'subject', 'condition', 'duration_s', 'timing', 'start_off_ms', 'span_diff_ms', 'end_off_ms',
                'gap_rows_l', 'gap_rows_r', 'omitted_rows', 'long_gap_rows', 'model', 'shift_ms', 'n_windows', 'used_span_ms', 'short_sweep_status', 's0',
                'sbest', 'abs_best_ms', 'sharp', 'best_ms', 'label', 'p_platt', 'p_logit'] + FEATURE_SUPPORT_COLUMNS
CORRECTED_COLUMNS = ['take', 'subject', 'condition', 'duration_s', 'timing', 'start_off_ms', 'span_diff_ms',
                     'end_off_ms', 'gap_rows_l', 'gap_rows_r', 'omitted_rows', 'long_gap_rows', 'correction_ms',
                     'correction_rows', 'candidate', 'model', 'when', 'shift_ms', 'n_windows', 'used_span_ms', 'short_sweep_status', 's0', 'sbest',
                     'abs_best_ms', 'sharp', 'best_ms', 'label', 'p_platt', 'p_logit'] + REFINEMENT_COLUMNS + FEATURE_SUPPORT_COLUMNS


def recording_columns(metadata, *, corrected=False):
    """Dataset metadata followed by the shared model-score column contract."""
    common = CORRECTED_COLUMNS[12:] if corrected else DATA_COLUMNS[12:]
    return list(dict.fromkeys([*metadata, *common]))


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
    """Copy inference artifacts and the model's saved corpus tables without retraining."""
    dst, src = resolve(cfg['paths']['out']) / 'model', resolve(cfg['paths']['model'])
    missing = [name for name in MODEL_FILES if not (src / name).exists()]
    if missing:
        raise SystemExit(f'{src}: missing {missing} (paths.model: run src/train_lr.py first)')
    validate_model(cfg, src)
    try:
        tables = lr_snapshot.tables(src)
    except ValueError as exc:
        raise SystemExit(f'{src}: {exc} (paths.model: run src/train_lr.py first)') from exc
    (dst / 'corpus').mkdir(parents=True, exist_ok=True)
    for name in MODEL_FILES:
        if name == 'config.yaml':
            from .runner import copy_config
            copy_config(src/name, dst/name)
        else:
            shutil.copyfile(src / name, dst / name)
    for table in tables.values():
        shutil.copyfile(table, dst / 'corpus' / table.name)
    return dst


def validate_model(cfg, model_dir, *, heads=True):
    """Validate the input contract independently of the dataset applying the model."""
    import yaml
    from .lr_score import FEATURES
    root = Path(model_dir)
    model = yaml.safe_load((root/'config.yaml').read_text())
    for key in ('grid_ms', 'channels', 'window_samples'):
        if cfg['data'][key] != model['data'][key]:
            raise SystemExit(f'data.{key} must match the trained model')
    trained_span = model.get('session', {}).get('span_ms')
    consumer_span = cfg.get('session', {}).get('span_ms')
    if trained_span is not None and consumer_span is not None and consumer_span != trained_span:
        raise SystemExit('session.span_ms must match the trained model')
    channels = len(model['data']['channels'])
    if model['model']['backbone'] != 'cnn' or model['model'].get('in_channels', channels) != channels:
        raise SystemExit('Model architecture/channel count does not match its configuration')
    import torch
    from .lr_model import MoCoV3
    architecture = dict(model, model=dict(model['model'], in_channels=channels))
    try:
        with torch.device('meta'):
            expected = MoCoV3(architecture).state_dict()
        weights = torch.load(root/'best.pt', map_location='cpu', weights_only=True)['model']
        if weights.keys() != expected.keys() or any(weights[k].shape != v.shape or
                not torch.isfinite(weights[k]).all() for k, v in expected.items()):
            raise ValueError('Checkpoint architecture or values do not match')
    except (KeyError, RuntimeError, ValueError, TypeError) as exc:
        raise SystemExit(f'Invalid model checkpoint: {exc}') from exc
    with np.load(root/'norm.npz') as norm:
        for key in ('mean', 'std'):
            if norm[key].shape != (channels,) or not np.isfinite(norm[key]).all():
                raise SystemExit('Invalid model normalization shape or values')
        if not (norm['std'] > 0).all():
            raise SystemExit('Model normalization scales must be positive')
    if heads:
        data = json.loads((root/'heads.json').read_text())
        if set(data) != set(MODELS):
            raise SystemExit('Calibrated heads must cover the configured model')
        for item in data.values():
            for key in ('platt', 'logit'):
                head = item[key]
                count = len(head['columns'])
                if not count or len(set(head['columns'])) != count or not set(head['columns']) <= set(FEATURES):
                    raise SystemExit('Unsupported model head features')
                for field in ('mean', 'std', 'coef'):
                    values = np.asarray(head[field], float)
                    if values.shape != (count,) or not np.isfinite(values).all():
                        raise SystemExit('Invalid calibrated head dimensions or values')
                if not (np.asarray(head['std']) > 0).all() or not np.isfinite(head['intercept']):
                    raise SystemExit('Invalid calibrated head normalization')
    return model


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
    support: list = field(default_factory=list)
    curve_counts: dict = field(default_factory=dict)
    selection_path: object = None


def selection_support_notes(selection_mode):
    if selection_mode == 'simple':
        return (
            'Candidate 0/head/tail anchors are filtered to those whose +/-common_support_radius_ms neighbourhood has non-empty common support (longest feasible window down to min_window).',
            'All remaining shift candidates are scored on their shared common windows at the longest feasible window length.',
        )
    return (
        'Each shift uses its own valid windows; no search-range common crop.',
        'Only specific competing maps are rescored on pairwise common windows.',
    )


def score_recordings(files, read, cfg, scorers, options, span, shifts, *, id_column='take',
                     metadata=lambda info: info, selection_path=None, progress_every=10):
    """One inference loop; dataset adapters retain readers and metadata.

    The diagnostic sweep and head-feature cohorts never constrain coarse
    nominations. Unsearched/invalid cells remain NaN, with actual counts.
    ``selection_path`` streams each recording's support evidence to that JSON
    file as it finishes, so peak memory does not grow with the cohort; without
    it the evidence is retained for write_scores().
    """
    grid = cfg['data']['grid_ms']
    inner = cfg['session']['span_ms'] // grid
    half = inner
    rows, corrected, ids = [], [], []
    curves, local_curves = ({model: [] for model in scorers} for _ in range(2))
    curve_counts = {model: [] for model in scorers}
    support_records = []
    selection = None
    if selection_path is not None:
        from .alignfile import finite
        coarse_note, cmp_note = selection_support_notes(options.get('selection_mode', 'simple'))
        selection_path = Path(selection_path)
        selection_tmp = selection_path.with_name(f'.{selection_path.name}.tmp')
        selection = selection_tmp.open('w', encoding='utf-8')
        selection.write('{\n "version": 1,\n'
            f' "coarse_support": {json.dumps(coarse_note)},\n'
            f' "comparison_support": {json.dumps(cmp_note)},\n'
            ' "takes": {\n')
        first_evidence = True
    local_centres, started = [], time.time()
    for k, path in enumerate(files, 1):
        left, right, bad, info = read(path)
        ids.append(info[id_column])
        meta = metadata(info)
        mean, sweep_evidence, matrices = {}, {}, {}
        evidence = dict(recording=info[id_column], diagnostics={}, features={}, models={})
        for model, scorer in scorers.items():
            matrix = scorer.diagnostic(left, right, span, cfg, bad=bad, shrink=True)
            used_span = span
            policy = options.get('short_sweep', dict(enabled=False, span_ms=0))
            enabled = policy['enabled']
            if enabled and (matrix.values is None or not matrix.counts.any()):
                needed = inner + max((abs(d) for d in shifts), default=0)//grid
                used_span = min(span, max(policy['span_ms']//grid, needed, half))
                matrix = scorer.diagnostic(left, right, used_span, cfg, bad=bad, shrink=True)
            matrices[model] = matrix
            sweep_evidence[model] = dict(used_span_ms=used_span*grid,
                short_sweep_status='unavailable' if not matrix.counts.any() else 'short' if used_span < span else 'full')
            curve = np.full(2*span+1, np.nan)
            counts = np.zeros(2*span+1, int)
            curve[span-used_span:span+used_span+1] = matrix.mean
            counts[span-used_span:span+used_span+1] = matrix.counts
            mean[model] = curve
            curves[model].append(curve.astype(np.float32))
            curve_counts[model].append(counts)
            evidence['diagnostics'][model] = dict(window_samples=matrix.window,
                starts=matrix.starts.tolist(), center=matrix.center, half=matrix.half, counts=matrix.counts.tolist())
            evidence['features'][model] = dict(injected={})
            for shift in shifts if matrix.counts.any() else [0]:
                feature = matrix.feature(int(round(shift/grid)), inner, grid)
                evidence['features'][model]['injected'][str(shift)] = feature
                rows.append(dict(meta, model=model, shift_ms=shift,
                                 short_sweep_status=sweep_evidence[model]['short_sweep_status'], **feature))

        best, around, half = refinement(scorers, left, right, bad, info, cfg, options, mean, span, diagnostics=matrices)
        evidence['models'] = {model: value.metadata() for model, value in around.support.items()}
        evidence['selection'] = best
        empty = dict(correction_ms=None, correction_rows=None, candidate=None,
                     **{key: None for key in REFINEMENT_COLUMNS})
        correction = dict(meta, **(empty if best is None else best))
        local = {model: np.full(2 * half + 1, np.nan, np.float32) for model in scorers}
        centre = 0
        if best is not None:
            for model in scorers:
                for when, shift in (('before', 0), ('after', best['correction_rows'])):
                    matrix = around.matrix(model, shift)
                    feature = matrix.feature(shift, inner, grid)
                    evidence['features'][model][when] = feature
                    protocol = ('local' if matrix.protocol == 'local_fixed_slice' else
                                sweep_evidence[model]['short_sweep_status'])
                    corrected.append(dict(correction, model=model, when=when, shift_ms=shift*grid,
                                          short_sweep_status=protocol, **feature))
                    if when == 'after' and matrix.protocol == 'local_fixed_slice':
                        local[model], centre = matrix.mean.astype(np.float32), matrix.center
        else:
            corrected.append(dict(correction, model='ours', when='before', n_windows=0, **sweep_evidence['ours']))
        local_centres.append(centre)
        for model in scorers:
            local_curves[model].append(local[model])
        if selection is None:
            support_records.append(evidence)
        else:
            block = json.dumps(str(info[id_column])) + ': ' + json.dumps(finite(evidence), indent=1)
            selection.write(('' if first_evidence else ',\n') + '  ' + block.replace('\n', '\n  '))
            first_evidence = False
        if k % progress_every == 0 or k == len(files):
            print(f'  fit [{k}/{len(files)}] {info[id_column]} ({time.time() - started:.0f} s)', flush=True)
    if selection is not None:
        selection.write('\n }\n}\n')
        selection.close()
        selection_tmp.replace(selection_path)
    return Scores(rows, corrected, ids, curves, local_curves, local_centres, half, support_records, curve_counts,
                  selection_path if selection is not None else None)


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
             **{f'local_{model}': np.stack(values) for model, values in scores.local_curves.items()},
             **{f'counts_{model}': np.stack(values) for model, values in scores.curve_counts.items()})
    if scores.selection_path is None:
        from .alignfile import finite
        mode = cfg.get(name, {}).get('selection_mode', 'simple') if isinstance(cfg.get(name), dict) else 'simple'
        coarse_note, cmp_note = selection_support_notes(mode)
        (out/f'{name}_selection.json').write_text(json.dumps(finite(dict(
            version=1, coarse_support=coarse_note, comparison_support=cmp_note,
            takes={key: evidence for key, evidence in zip(scores.ids, scores.support)})), indent=1)+'\n')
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
