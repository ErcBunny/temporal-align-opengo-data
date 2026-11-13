"""The L/R trainer configuration, checked on loading, and its input checks.

The trainer reads each selected dataset's audit deliverables (its raw data root and its alignment file) and builds
the positive corpus; every selected dataset must contribute usable runs. Paths are relative to the repository root.
"""

import json
import os
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np
import yaml

from audit_core import configspec as _configspec, runner as _runner
from audit_core.opengo import CHANNELS

# The audits whose alignment files and raw data the training corpus is built from.
DATASETS = ('hgom', 'humaps', 'kedl', 'prism', 'underpressure', 'wgpd', 'step2motion')

# Shared path/worker helpers, also used by the corpus builder.
resolve = _configspec.resolve
physical_cores = _runner.physical_cores


def spec():
    """The config's sections, key -> type (audit_core.configspec): every key required, no other."""
    from audit_core.configspec import list_of, mapping, mapping_of, null_or, one_of
    ints = list_of(int)
    return {
        'paths': {'corpus': 'path', 'out': 'path'},
        'corpus': {'datasets': mapping_of(DATASETS, mapping(data='path', alignment='path')), 'min_ncc': float,
                   'ignore_flags': list_of(str), 'max_gap_frames': int, 'min_run_s': float, 'jobs': null_or(int)},
        'data': {'grid_ms': int, 'channels': list_of(str), 'window_samples': int, 'min_window': int,
                 'split': mapping(val=float, test=float), 'seed': int},
        'activity': {'min_force_std_n': float, 'min_onsets': int},
        'negatives': {'n_per_item': int, 'main_range_ms': ints, 'hard_range_ms': ints, 'hard_fraction': float,
                      'stride_tolerance_ms': float},
        'augment': {'enable': bool, 'amp_scale': list_of(float), 'gauss_noise_std': float,
                    'channel_dropout_p': float, 'mag_warp_sigma': float, 'mag_warp_knots': int,
                    'axis_jitter_std': float},
        'model': {'backbone': one_of('cnn'), 'hidden': int, 'depth': int, 'proj_dim': int, 'pred_dim': int,
                  'momentum': float, 'temperature': float},
        'train': {'epochs': int, 'windows_per_epoch': int, 'batch_size': int, 'lr': float, 'weight_decay': float,
                  'warmup_epochs': int, 'num_workers': int, 'amp': bool, 'log_every': int,
                  'early_stop': mapping(enable=bool, min_delta=float, patience=int, min_epochs=int)},
        'session': {'span_ms': int, 'n_windows': int, 'synced_max_ms': float, 'desync_min_ms': float},
        'evaluation': {'session_s': float, 'max_sessions_per_dataset': int, 'shifts_ms': ints,
                       'large_shifts_ms': ints},
    }


def load_config(path):
    """The YAML config, checked against spec(), with the channel count for the model."""
    with open(path, encoding='utf-8') as stream:
        cfg = yaml.safe_load(stream)
    if not isinstance(cfg, dict):
        raise SystemExit(f'config: {path} is not a mapping')
    _configspec.check_sections(cfg, spec(), path)
    missing = set(DATASETS) - set(cfg['corpus']['datasets'])
    if missing:
        raise SystemExit('train_lr: corpus.datasets must list every audited dataset the model is trained on; '
                         f'missing {sorted(missing)}')
    data, session, evaluation = cfg['data'], cfg['session'], cfg['evaluation']
    if data['channels'] != CHANNELS:
        raise SystemExit(f'config: data.channels must be {CHANNELS} (the readers\' columns, in order)')
    if data['grid_ms'] != 10 or data['window_samples'] < 2:
        raise SystemExit('train: data.grid_ms must be 10 and window_samples positive')
    if not 2 <= data['min_window'] <= data['window_samples']:
        raise SystemExit('train: data.min_window must be between 2 and window_samples')
    if session['span_ms'] <= 0 or session['span_ms'] % data['grid_ms']:
        raise SystemExit('train: session.span_ms must be positive whole grid steps')
    if evaluation['session_s'] <= 0:
        raise SystemExit('train: evaluation.session_s must be positive')
    if not evaluation['shifts_ms'] and not evaluation['large_shifts_ms']:
        raise SystemExit('train: evaluation needs at least one read-off shift')
    cfg['_path'] = Path(path)
    cfg['_channels'] = list(data['channels'])
    cfg['model']['in_channels'] = len(cfg['_channels'])
    return cfg


def check_audit_inputs(cfg):
    """Check every selected dataset's data root and alignment file before the corpus build.

    Returns {dataset: takes}; exits with the complete missing/unreadable list, so the trainer never starts a
    corpus or training run on an incomplete set of audit results."""
    counts, problems = {}, []
    for dataset, source in cfg['corpus']['datasets'].items():
        data, alignment = resolve(source['data']), resolve(source['alignment'])
        if not data.is_dir():
            problems.append(f'{dataset}: data root missing: {source["data"]}')
        if not alignment.is_file():
            problems.append(f'{dataset}: alignment file missing: {source["alignment"]}')
            continue
        try:
            with open(alignment, encoding='utf-8') as stream:
                document = json.load(stream)
        except (OSError, ValueError) as exc:
            problems.append(f'{dataset}: alignment file unreadable: {source["alignment"]} ({exc})')
            continue
        takes = document.get('takes') if isinstance(document, dict) else None
        if not isinstance(takes, dict) or not takes:
            problems.append(f'{dataset}: alignment file has no takes: {source["alignment"]}')
            continue
        counts[dataset] = len(takes)
    if problems:
        raise SystemExit(
            'train_lr: incomplete inputs for the selected audited datasets ('
            + ', '.join(cfg['corpus']['datasets']) + '):\n  ' + '\n  '.join(problems)
            + '\nRun the dataset audits first or fix their paths in the training config.')
    return counts


def check_model_files(cfg, names, stage):
    """Check that the model bundle has the artifacts ``stage`` reads."""
    root = resolve(cfg['paths']['out'])
    missing = [name for name in names if not (root / name).is_file()]
    if missing:
        raise SystemExit(f'train_lr: {stage} needs {", ".join(missing)} in {cfg["paths"]["out"]}; '
                         'run the earlier stages first.')


def check_saved_corpus(cfg, stage):
    """Check that the model bundle carries its saved training arrays (calibration reads them, not the workspace)."""
    root = resolve(cfg['paths']['out']) / 'corpus'
    missing = [f'corpus/{dataset}.{suffix}' for dataset in cfg['corpus']['datasets']
               for suffix in ('npz', 'csv') if not (root / f'{dataset}.{suffix}').is_file()]
    if missing:
        raise SystemExit(f'train_lr: {stage} needs the model bundle\'s saved training arrays in '
                         f'{cfg["paths"]["out"]}: missing {", ".join(missing)}; run the train stage first.')


def check_corpus_files(cfg):
    """Check that every selected dataset's corpus arrays and table exist and are non-empty."""
    root = resolve(cfg['paths']['corpus'])
    problems = []
    for dataset in cfg['corpus']['datasets']:
        npz, csv = root / f'{dataset}.npz', root / f'{dataset}.csv'
        missing = [path.name for path in (npz, csv) if not path.is_file()]
        if missing:
            problems.append(f'{dataset}: missing {", ".join(missing)}')
            continue
        try:
            with np.load(npz) as arrays:
                if arrays['L'].shape[0] == 0:
                    problems.append(f'{dataset}: empty corpus arrays')
        except (OSError, KeyError, ValueError) as exc:
            problems.append(f'{dataset}: unreadable corpus arrays ({exc})')
    if problems:
        raise SystemExit(
            f'train_lr: incomplete training corpus in {cfg["paths"]["corpus"]} for '
            + ', '.join(cfg['corpus']['datasets']) + ':\n  ' + '\n  '.join(problems)
            + '\nRun the corpus stage first.')
