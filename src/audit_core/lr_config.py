"""Configuration shared by inference-only learned L/R audits."""

from pathlib import Path

from .configspec import check_sections, list_of, one_of, read, mapping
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
        dataset: {**refinement_spec(), 'sweep_ms': int, 'inject_ms': list_of(int),
                  'short_sweep': mapping(enabled=bool, span_ms=int)},
        'display': {'curves': one_of(*VIEWS)},
        'figure': {'min_width_px': int, 'title_px': int, 'row_height_px': int, 'colorbar_space_px': int,
                   'validate': bool},
    }


def load_inference_config(path, dataset):
    """Retain strict key, channel-order and refinement checks and their error messages."""
    _, cfg = read(path)
    check_sections(cfg, inference_spec(dataset), path)
    if cfg['data']['channels'] != CHANNELS:
        raise SystemExit(f'config: data.channels must be {CHANNELS} (the trained encoder\'s input, in order)')
    check_refinement(cfg[dataset], cfg['data']['grid_ms'])
    check_inference_policy(cfg, cfg[dataset])
    cfg['_path'] = Path(path)
    cfg['_channels'] = list(cfg['data']['channels'])
    return cfg


def check_inference_policy(cfg, options):
    import numpy as np
    data, session = cfg['data'], cfg['session']
    if data['grid_ms'] != 10 or data['window_samples'] < 2:
        raise SystemExit('L/R readers require a 10 ms grid and a positive model window')
    if not 2 <= data['min_window'] <= data['window_samples']:
        raise SystemExit('data.min_window must be between 2 and window_samples')
    if data.get('max_gap_frames', 0) < 0 or session['n_windows'] <= 0:
        raise SystemExit('Invalid gap/window policy')
    if (not np.isfinite(cfg['activity']['min_force_std_n']) or cfg['activity']['min_force_std_n'] < 0
            or cfg['activity']['min_onsets'] < 0):
        raise SystemExit('Activity thresholds must be finite and nonnegative')
    if session['span_ms'] <= 0 or session['span_ms'] % data['grid_ms']:
        raise SystemExit('session.span_ms must be positive whole grid steps')
    short = options['short_sweep']
    if short['span_ms'] <= 0 or short['span_ms'] % data['grid_ms']:
        raise SystemExit('short_sweep.span_ms must be positive whole grid steps')
