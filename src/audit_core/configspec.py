"""The YAML config of an audit: the setting types, the sections every audit shares, read() and load().

An audit's SETTINGS map config section -> key -> (constant, type), its RUN_SETTINGS section -> key -> type
(read by main() only; 'path': relative to REPO_ROOT). Every key must be present and no other key may
appear. check_sections() checks a config of section -> key -> type alone (an audit that reads its config as a
nested mapping).

Every config's top-level ``audit`` key names the audit it runs (src/run_audit.py dispatches on it); read() returns
the name and the config without that key, and every audit's load_config reads its config through it."""

from pathlib import Path
from typing import NamedTuple

import numpy as np
import yaml

from .figures import CONTOUR_COLORS, VIEWS

REPO_ROOT = Path(__file__).resolve().parents[2]

# The top-level key of every config naming the audit it runs; src/run_audit.py dispatches on it.
AUDIT = 'audit'


def read(path):
    """(audit, cfg) of the YAML config at ``path``: the top-level ``audit`` key names the audit, and ``cfg`` is the
    config with that key removed (the sections an audit's load or check_sections reads)."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise SystemExit(f'config: {path} is not a mapping')
    name = cfg.pop(AUDIT, None)
    if not isinstance(name, str) or not name:
        raise SystemExit(f'config: {path}: needs the top-level {AUDIT}: key naming the audit it runs '
                         f'(src/run_audit.py dispatches on it)')
    return name, cfg


def audit(path):
    """The audit named by the top-level ``audit`` key of the config at ``path``."""
    return read(path)[0]


def resolve(path):
    """Resolve an audit path relative to the repository, retaining absolute paths."""
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def subset_of(*options):
    """Config type: a non-empty list of distinct values from ``options``."""
    return ('subset_of', options)


def one_of(*options):
    """Config type: one of ``options``."""
    return ('one_of', options)


def null_or(typ):
    """Config type: ``typ`` or null."""
    return ('null_or', typ)


def list_of(typ):
    """Config type: a list of ``typ``."""
    return ('list_of', typ)


def validate_foot_offset(offset):
    """A foot-frame-fixed offset in metres, with a foot-scale guard against unit errors."""
    if len(offset) != 3 or not np.isfinite(offset).all():
        raise ValueError('omc.foot_offset_m must contain three finite metre coordinates')
    if np.any(np.abs(offset) > 0.25):
        raise ValueError('omc.foot_offset_m coordinates must be within [-0.25, 0.25] metres')


def validate_foot_geometry(settings):
    """Relative triangle conditioning and a physical angular-speed limit."""
    sine = settings['FOOT_MIN_TRIANGLE_SINE']
    speed = settings['FOOT_MAX_ANGULAR_SPEED']
    if not np.isfinite(sine) or not 0 < sine < 1:
        raise ValueError('omc.foot_min_triangle_sine must be finite and within (0, 1)')
    if not np.isfinite(speed) or speed <= 0:
        raise ValueError('omc.foot_max_angular_speed_rad_s must be finite and positive')


def mapping(**keys):
    """Config type: a mapping of exactly the ``keys`` (key -> type)."""
    return ('mapping', keys)


def mapping_of(options, typ):
    """Config type: a non-empty mapping of keys from ``options`` to ``typ``."""
    return ('mapping_of', (tuple(options), typ))


class Grid(NamedTuple):
    """A search grid (config type 'grid'): every fine step from min to max (values), searched every coarse
    step first (correct())."""
    values: np.ndarray
    coarse_step: float

    @property
    def fine_step(self):
        return float(self.values[1] - self.values[0])


def check_type(where, value, typ):
    """``value`` read for config key ``where`` as type ``typ`` (see SETTINGS / RUN_SETTINGS)."""
    kind = typ[0] if isinstance(typ, tuple) else None
    if kind == 'null_or':
        return None if value is None else check_type(where, value, typ[1])
    if kind == 'list_of':
        if not isinstance(value, list):
            raise SystemExit(f'config: {where} must be a list, got {value!r}')
        return [check_type(f'{where}[{i}]', v, typ[1]) for i, v in enumerate(value)]
    if kind == 'mapping':
        if not isinstance(value, dict) or set(value) != set(typ[1]):
            raise SystemExit(f'config: {where} must be a mapping of {", ".join(typ[1])}, got {value!r}')
        return {k: check_type(f'{where}.{k}', value[k], t) for k, t in typ[1].items()}
    if kind == 'mapping_of':
        options, inner = typ[1]
        if not isinstance(value, dict) or not value or not set(value) <= set(options):
            raise SystemExit(f'config: {where} must be a non-empty mapping with keys from {list(options)}, '
                             f'got {value!r}')
        return {k: check_type(f'{where}.{k}', v, inner) for k, v in value.items()}
    if kind == 'one_of':
        if value not in typ[1]:
            raise SystemExit(f'config: {where} must be one of {list(typ[1])}, got {value!r}')
        return value
    if kind == 'subset_of':
        if not isinstance(value, list) or not value or len(set(value)) < len(value) \
                or not set(value) <= set(typ[1]):
            raise SystemExit(f'config: {where} must be a non-empty list of distinct values from '
                             f'{list(typ[1])}, got {value!r}')
        return value
    if typ == 'path':
        if not isinstance(value, str):
            raise SystemExit(f'config: {where} must be a path, got {value!r}')
        return REPO_ROOT / value
    if typ == 'grid':
        keys = ('min', 'max', 'coarse_step', 'fine_step')
        if not isinstance(value, dict) or set(value) != set(keys):
            raise SystemExit(f'config: {where} must be a mapping of {", ".join(keys)}, got {value!r}')
        lo, hi, coarse, fine = (check_type(f'{where}.{k}', value[k], float) for k in keys)
        if fine <= 0 or hi - lo < fine or abs((hi-lo)/fine-round((hi-lo)/fine)) > 1e-9:
            raise SystemExit(f'config: {where} needs fine_step > 0 and max at least a fine step above min')
        if coarse < fine or abs(coarse / fine - round(coarse / fine)) > 1e-9:
            raise SystemExit(f'config: {where}.coarse_step must be a whole multiple of fine_step')
        return Grid(np.arange(lo, hi + fine / 2, fine), coarse)
    # YAML has no separate float syntax for whole numbers, so a float key takes an int too; bool is
    # an int subclass in Python and is never accepted as a number.
    ok = isinstance(value, bool) if typ is bool else \
        not isinstance(value, bool) and isinstance(value, (int, float) if typ is float else typ)
    if not ok:
        raise SystemExit(f'config: {where} must be {typ.__name__}, got {value!r}')
    if typ in (int, float) and not np.isfinite(value):
        raise SystemExit(f'config: {where} must be finite')
    return float(value) if typ is float else value


def read_sections(cfg, spec):
    """{section: {key: checked value}} of the sections in ``spec``; every key must be present."""
    out = {}
    for section, keys in spec.items():
        values = cfg.get(section)
        if not isinstance(values, dict):
            raise SystemExit(f'config: missing section {section}')
        missing, unknown = set(keys) - set(values), set(values) - set(keys)
        if missing or unknown:
            raise SystemExit(f'config: section {section}: missing {sorted(missing)}, unknown {sorted(unknown)}')
        out[section] = {key: check_type(f'{section}.{key}', values[key], typ) for key, typ in keys.items()}
    return out


# The sections (or the part of a section) every audit has: key -> (constant, type). An audit's SETTINGS
# take them as they are or extend them, e.g. {**FIGURE, 'walkway_group_height': (...)}.
CONSTANTS = {
    'g': ('G', float),
}
INSOLE_ACC = {
    'insole_acc_signal': ('INSOLE_ACC_SIGNAL', one_of('vqf_world', 'mahony_world', 'body')),
}
VECTOR_HAMPEL = {'vector_hampel': ('VECTOR_HAMPEL_MODE', one_of('rotation_invariant', 'coordinate'))}
FOOT_GEOMETRY = {
    'foot_min_triangle_sine': ('FOOT_MIN_TRIANGLE_SINE', float),
    'foot_max_angular_speed_rad_s': ('FOOT_MAX_ANGULAR_SPEED', float),
}
SIGNALS = {
    'imu_lowpass_hz': ('IMU_LOWPASS_HZ', float),
    'imu_lowpass_order': ('IMU_LOWPASS_ORDER', int),
    'ncc_lowpass_hz': ('NCC_LP_HZ', float),
    'ncc_lowpass_order': ('NCC_LP_ORDER', int),
}
NCC_DELTA = {
    'win_s': ('NCC_WIN_S', float),
    'step_s': ('NCC_STEP_S', float),
    'maxlag_s': ('NCC_MAXLAG_S', float),
    'max_gap_s': ('NCC_MAX_GAP_S', float),
}
REPORTING = {
    'edge_guard_s': ('REPORT_EDGE_S', float),
}
BREAKPOINTS = {
    'max_shift_s': ('CP_MAX_SHIFT_S', float),
    'edge_s': ('EDGE_S', float),
    'min_search_s': ('MIN_SEARCH_S', float),
    'min_shift_ms': ('CP_MIN_SHIFT_MS', float),
    'min_gain': ('CP_MIN_GAIN', float),
    'median_window_s': ('CP_MEDIAN_WINDOW_S', float),
    'min_common_s': ('CP_MIN_COMMON_S', float),
    'local_support_fraction': ('CP_LOCAL_SUPPORT_FRACTION', float),
    'min_split_s': ('CP_MIN_SPLIT_S', float),
    'min_side_ncc': ('CP_MIN_SIDE_NCC', float),
    'merge_max_step_ms': ('MERGE_MAX_STEP_MS', float),
    'merge_max_ncc_loss': ('MERGE_MAX_NCC_LOSS', float),
    'min_misfit_removed': ('MIN_MISFIT_REMOVED', float),
    'reaccept_window_s': ('REACCEPT_WINDOW_S', float),
}
# correction without site_rate_ppm (SITE_RATE, for an audit with sites besides the feet)
CORRECTION = {
    'rate_ppm': ('CORR_RATES_PPM', 'grid'),
    'offset_ms': ('CORR_OFFSETS_MS', 'grid'),
    'rate_plateau_tolerance': ('RATE_PLATEAU_TOL', float),
    # The floor limits the next halving, even the first; enabled is the explicit on/off switch.
    'rate_refinement': ('RATE_REFINEMENT', mapping(enabled=bool, min_points=int, min_step_ppm=float)),
    'ellipse_fit_drop': ('ELLIPSE_FIT_DROP', float),
    'peak_tie_tolerance': ('PEAK_TIE_TOL', float),
    'min_excitation': ('MIN_EXCITATION', float),
    'activity_window_s': ('ACTIVITY_WINDOW_S', float),
    'min_active_s': ('MIN_ACTIVE_S', float),
    'motion_thresholds': ('MOTION_THRESHOLDS', mapping(acc=float, angvel=float)),
    'margin_range_s': ('MARGIN_RANGE_S', float),
    'margin_exclude_ms': ('MARGIN_EXCLUDE_MS', float),
}
SITE_RATE = {
    'site_rate_ppm': ('SITE_RATES_PPM', 'grid'),
}
# quality: the flags of fitting.quality_flags() (an audit adds its own)
QUALITY = {
    'min_ncc': ('QUALITY_MIN_NCC', float),
    'min_margin': ('QUALITY_MIN_MARGIN', float),
}
DISPLAY = {
    'curves': ('CURVES', one_of(*VIEWS)),
    'search_ncc_range': ('SEARCH_NCC_RANGE', float),
    'search_contours': ('SEARCH_CONTOURS', list_of(float)),
    'search_ncc_decimals': ('SEARCH_NCC_DECIMALS', int),
}
# figure without the heights of the audit's own subplot groups
FIGURE = {
    'row_height_px': ('ROW_HEIGHT_PX', int),
    'foot_group_height': ('FOOT_GROUP_HEIGHT', float),
    'search_row_height': ('SEARCH_ROW_HEIGHT', float),
    'breakpoint_group_height': ('BREAKPOINT_GROUP_HEIGHT', float),
    'validate': ('VALIDATE_FIGURES', bool),
    'colorbar_space_px': ('COLORBAR_SPACE_PX', int),
    'min_width_px': ('MIN_WIDTH_PX', int),
    'title_px': ('FIGURE_TITLE_PX', int),
}


def run_settings(data):
    """An audit's RUN_SETTINGS: its data section (key -> type) and the output and run sections all share."""
    return {
        'data': data,
        'output': {'dir': 'path', 'alignment_dir': 'path'},
        'run': {'jobs': null_or(int), 'serve': null_or(int)},
    }


def check_sections(cfg, spec, path):
    """The config ``cfg`` (read from ``path``) checked against ``spec`` (section -> key -> type): no unknown section,
    every key present, no other key, each of its type."""
    if not isinstance(cfg, dict):
        raise SystemExit(f'config: {path} is not a mapping')
    unknown = set(cfg) - set(spec)
    if unknown:
        raise SystemExit(f'config: unknown sections {sorted(unknown)}')
    read_sections(cfg, spec)


def load(path, settings_spec, run_spec):
    """The run settings ({section: {key: value}} of ``run_spec``) and the module settings ({constant: value}
    of ``settings_spec``) from the YAML config at ``path`` (after read()), with the checks of the shared
    sections."""
    _, cfg = read(path)
    unknown = set(cfg) - set(settings_spec) - set(run_spec)
    if unknown:
        raise SystemExit(f'config: unknown sections {sorted(unknown)}')
    run = read_sections(cfg, run_spec)
    types = {section: {key: typ for key, (_, typ) in keys.items()} for section, keys in settings_spec.items()}
    values = read_sections(cfg, types)
    settings = {const: values[section][key] for section, keys in settings_spec.items()
                for key, (const, _) in keys.items()}
    edge = settings.get('REPORT_EDGE_S', 0.)
    if not np.isfinite(edge) or edge < 0:
        raise SystemExit('config: reporting.edge_guard_s must be finite and nonnegative')
    if 'NCC_WIN_S' in settings and settings['NCC_STEP_S'] > settings['NCC_WIN_S']:
        raise SystemExit('config: ncc_delta.step_s must not exceed ncc_delta.win_s')
    if 'NCC_WIN_S' in settings and settings['NCC_MAXLAG_S'] >= settings['NCC_WIN_S']:
        raise SystemExit('config: ncc_delta.maxlag_s must be shorter than ncc_delta.win_s')
    if 'NCC_MAX_GAP_S' in settings and (not np.isfinite(settings['NCC_MAX_GAP_S'])
                                       or not 0 <= settings['NCC_MAX_GAP_S'] < settings['NCC_WIN_S']):
        raise SystemExit('config: ncc_delta.max_gap_s must be finite, nonnegative and shorter than win_s')
    if 'SEARCH_CONTOURS' in settings and len(settings['SEARCH_CONTOURS']) > len(CONTOUR_COLORS) - 1:
        raise SystemExit(f'config: display.search_contours takes at most {len(CONTOUR_COLORS) - 1} levels')
    if 'CP_MAX_SHIFT_S' in settings and (not np.isfinite(settings['CP_MAX_SHIFT_S']) or settings['CP_MAX_SHIFT_S'] < 0):
        raise SystemExit('config: breakpoints.max_shift_s must be finite and nonnegative')
    if 'CP_MIN_COMMON_S' in settings and (not np.isfinite(settings['CP_MIN_COMMON_S'])
                                         or settings['CP_MIN_COMMON_S'] <= 0):
        raise SystemExit('config: breakpoints.min_common_s must be finite and positive')
    if 'RATE_REFINEMENT' in settings:
        refine = settings['RATE_REFINEMENT']
        if refine['min_points'] < 3 or not np.isfinite(refine['min_step_ppm']) or refine['min_step_ppm'] <= 0:
            raise SystemExit('config: correction.rate_refinement needs min_points >= 3 and finite min_step_ppm > 0')
    positive = ('MIN_SEARCH_S', 'MIN_EXCITATION', 'ACTIVITY_WINDOW_S', 'CP_MIN_SPLIT_S',
                'CP_MIN_SHIFT_MS', 'MARGIN_RANGE_S', 'MARGIN_EXCLUDE_MS', 'OMC_LP_HZ', 'OMC_LP_ORDER',
                'NCC_LP_HZ', 'NCC_LP_ORDER', 'IMU_LOWPASS_ORDER', 'G', 'NCC_WIN_S', 'NCC_STEP_S',
                'RATE_PLATEAU_TOL', 'ELLIPSE_FIT_DROP')
    nonnegative = ('EDGE_S', 'MIN_ACTIVE_S', 'GLITCH_WINDOW_S', 'GLITCH_SIGMAS', 'IMU_LOWPASS_HZ',
                   'PEAK_TIE_TOL', 'MERGE_MAX_STEP_MS', 'MERGE_MAX_NCC_LOSS', 'REACCEPT_WINDOW_S',
                   'NCC_MAXLAG_S', 'DROPOUT_MARGIN_S', 'CP_MEDIAN_WINDOW_S')
    for key in positive + nonnegative:
        if key in settings and (not np.isfinite(settings[key]) or
                (settings[key] <= 0 if key in positive else settings[key] < 0)):
            raise SystemExit(f'config: {key} must be finite and {"positive" if key in positive else "nonnegative"}')
    for key in ('CP_MIN_GAIN', 'CP_MIN_SIDE_NCC', 'CP_LOCAL_SUPPORT_FRACTION', 'MIN_MISFIT_REMOVED',
                'QUALITY_MIN_NCC', 'QUALITY_MIN_MARGIN'):
        if key in settings and (not np.isfinite(settings[key]) or not 0 <= settings[key] <= 1):
            raise SystemExit(f'config: {key} must be within [0, 1]')
    for value in settings.get('MOTION_THRESHOLDS', {}).values():
        if not np.isfinite(value) or value <= 0:
            raise SystemExit('config: correction.motion_thresholds must be finite and positive')
    return run, settings
