"""The configuration: its sections and keys (SPEC, checked on loading) and the paths."""

import os
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import yaml

from audit_core.lr_refine import check_refinement, refinement_spec

REPO = Path(__file__).resolve().parents[3]

DATASETS = ('hgom', 'humaps', 'kedl', 'prism', 'underpressure', 'wgpd')
# The channels the corpus readers and ImbalanSense's reader give per foot, in their order (data.channels names them).
CHANNELS = ['total_force', 'acc_x', 'acc_y', 'acc_z', 'cop_x', 'cop_y']


def spec():
    """The config's sections, key -> type (audit_core.configspec): every key required, no other."""
    from audit_core.configspec import list_of, mapping, mapping_of, null_or, one_of
    from audit_core.figures import VIEWS
    ints = list_of(int)
    return {
        'paths': {'corpus': 'path', 'out': 'path', 'imbalansense': 'path'},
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
                       'large_shifts_ms': ints, 'imbalansense_inject_ms': ints},
        'imbalansense': refinement_spec(),
        'display': {'curves': one_of(*VIEWS)},
        'figure': {'min_width_px': int, 'title_px': int, 'row_height_px': int, 'colorbar_space_px': int,
                   'validate': bool},
    }


def resolve(p):
    p = Path(p)
    return p if p.is_absolute() else REPO / p


def load_config(path):
    """The YAML config, checked against spec(), with the channel count for the model."""
    from audit_core.configspec import check_sections
    with open(path) as f:
        cfg = yaml.safe_load(f)
    check_sections(cfg, spec(), path)
    if cfg['data']['channels'] != CHANNELS:
        raise SystemExit(f'config: data.channels must be {CHANNELS} (the readers\' columns, in order)')
    check_refinement(cfg['imbalansense'], cfg['data']['grid_ms'])
    cfg['_path'] = Path(path)
    cfg['_channels'] = list(cfg['data']['channels'])
    cfg['model']['in_channels'] = len(cfg['_channels'])
    return cfg


def physical_cores():
    try:
        cores = set()
        with open('/proc/cpuinfo') as f:
            phys = core = None
            for line in f:
                if line.startswith('physical id'):
                    phys = line.split(':')[1].strip()
                elif line.startswith('core id'):
                    core = line.split(':')[1].strip()
                    cores.add((phys, core))
        return max(1, len(cores))
    except OSError:
        return os.cpu_count() or 1
