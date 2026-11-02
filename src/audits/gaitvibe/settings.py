"""The configuration: its sections and keys (SPEC, checked on loading) and the paths."""

import os
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import yaml

from audit_core.lr_refine import check_refinement, refinement_spec

REPO = Path(__file__).resolve().parents[3]

# The six channels each foot's reader returns, in their order: the trained L/R encoder's input (the model's
# config.yaml has the same channels; the corpus readers of the ImbalanSense audit built them on OpenGo's six).
CHANNELS = ['total_force', 'acc_x', 'acc_y', 'acc_z', 'cop_x', 'cop_y']


def spec():
    """The config's sections, key -> type (audit_core.configspec): every key required, no other."""
    from audit_core.configspec import list_of, one_of
    from audit_core.figures import VIEWS
    ints = list_of(int)
    return {
        'paths': {'out': 'path', 'model': 'path', 'model_corpus': 'path', 'gaitvibe': 'path'},
        'data': {'grid_ms': int, 'channels': list_of(str), 'window_samples': int, 'min_window': int,
                 'max_gap_frames': int},
        'activity': {'min_force_std_n': float, 'min_onsets': int},
        'session': {'span_ms': int, 'n_windows': int, 'synced_max_ms': float, 'desync_min_ms': float},
        'gaitvibe': {**refinement_spec(), 'sweep_ms': int, 'inject_ms': ints},
        'display': {'curves': one_of(*VIEWS)},
        'figure': {'min_width_px': int, 'title_px': int, 'row_height_px': int, 'colorbar_space_px': int,
                   'validate': bool},
    }


def resolve(p):
    p = Path(p)
    return p if p.is_absolute() else REPO / p


def load_config(path):
    """The YAML config, checked against spec(), with the path it was read from and the channels."""
    from audit_core.configspec import check_sections
    with open(path) as f:
        cfg = yaml.safe_load(f)
    check_sections(cfg, spec(), path)
    if cfg['data']['channels'] != CHANNELS:
        raise SystemExit(f'config: data.channels must be {CHANNELS} (the trained encoder\'s input, in order)')
    check_refinement(cfg['gaitvibe'], cfg['data']['grid_ms'])
    cfg['_path'] = Path(path)
    cfg['_channels'] = list(cfg['data']['channels'])
    return cfg


def physical_cores():
    """The number of physical CPU cores (hyperthreads counted once), else of CPUs: the pages' worker processes."""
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
