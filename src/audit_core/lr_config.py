"""Configuration shared by inference-only learned L/R audits."""

from pathlib import Path

import yaml

from .configspec import check_sections, list_of, one_of
from .figures import VIEWS
from .lr_refine import check_refinement, refinement_spec
from .opengo import CHANNELS


def inference_spec(dataset):
    """Common schema with the dataset's existing path and correction section names."""
    return {
        'paths': {'out': 'path', 'model': 'path', 'model_corpus': 'path', dataset: 'path'},
        'data': {'grid_ms': int, 'channels': list_of(str), 'window_samples': int, 'min_window': int,
                 'max_gap_frames': int},
        'activity': {'min_force_std_n': float, 'min_onsets': int},
        'session': {'span_ms': int, 'n_windows': int, 'synced_max_ms': float, 'desync_min_ms': float},
        dataset: {**refinement_spec(), 'sweep_ms': int, 'inject_ms': list_of(int)},
        'display': {'curves': one_of(*VIEWS)},
        'figure': {'min_width_px': int, 'title_px': int, 'row_height_px': int, 'colorbar_space_px': int,
                   'validate': bool},
    }


def load_inference_config(path, dataset):
    """Retain strict key, channel-order and refinement checks and their error messages."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    check_sections(cfg, inference_spec(dataset), path)
    if cfg['data']['channels'] != CHANNELS:
        raise SystemExit(f'config: data.channels must be {CHANNELS} (the trained encoder\'s input, in order)')
    check_refinement(cfg[dataset], cfg['data']['grid_ms'])
    cfg['_path'] = Path(path)
    cfg['_channels'] = list(cfg['data']['channels'])
    return cfg
