"""The configuration: its sections and keys (SPEC, checked on loading) and the paths."""

import os
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import yaml

REPO = Path(__file__).resolve().parents[3]

# The six channels each foot's reader returns, in their order: the trained L/R encoder's input (the model's
# config.yaml has the same channels; the corpus readers of the ImbalanSense audit built them on OpenGo's six).
CHANNELS = ['total_force', 'acc_x', 'acc_y', 'acc_z', 'cop_x', 'cop_y']
MODEL_SOURCE = 'ImbalanSense L/R model'


def spec():
    """The config's sections, key -> type (audit_core.configspec): every key required, no other."""
    from audit_core.configspec import list_of, one_of
    from audit_core.figures import VIEWS
    ints = list_of(int)
    return {
        'paths': {'out': 'path', 'model': 'path', 'model_corpus': 'path', 'wipperman': 'path'},
        'data': {'grid_ms': int, 'channels': list_of(str), 'window_samples': int, 'min_window': int,
                 'max_gap_frames': int},
        'activity': {'min_force_std_n': float, 'min_onsets': int},
        'session': {'span_ms': int, 'n_windows': int, 'synced_max_ms': float, 'desync_min_ms': float},
        'wipperman': {'refine_ms': int, 'max_refine_ms': int, 'min_score_gain': float,
                     'stride_fraction': float, 'alias_tolerance_ms': int, 'weak_score_max': float,
                     'rescue_max_ms': int, 'rescue_stride_fraction': float, 'rescue_min_score': float,
                     'rescue_min_windows': int, 'rescue_vote_fraction': float, 'rescue_vote_tolerance_ms': int,
                     'sweep_ms': int, 'inject_ms': ints},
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
    if cfg['data']['grid_ms'] != 10:
        raise SystemExit('config: data.grid_ms must be 10 (raw OpenGo grid and trained model)')
    opt = cfg['wipperman']
    if not (0 < opt['refine_ms'] <= opt['max_refine_ms'] and opt['min_score_gain'] >= 0
            and 0 < opt['stride_fraction'] < 0.5 and opt['alias_tolerance_ms'] >= 0
            and opt['refine_ms'] % 10 == opt['max_refine_ms'] % 10 == 0):
        raise SystemExit('config: invalid adaptive refinement bounds')
    if not (0 <= opt['weak_score_max'] < opt['rescue_min_score'] <= 1
            and opt['rescue_max_ms'] >= opt['max_refine_ms'] and opt['rescue_max_ms'] % 10 == 0
            and 0 < opt['rescue_stride_fraction'] < 0.5 and opt['rescue_min_windows'] >= 1
            and 0 < opt['rescue_vote_fraction'] <= 1 and opt['rescue_vote_tolerance_ms'] >= 0):
        raise SystemExit('config: invalid weak-peak fallback bounds')
    cfg['_path'] = Path(path)
    cfg['_channels'] = list(cfg['data']['channels'])
    return cfg


from audits.gaitvibe.settings import physical_cores
