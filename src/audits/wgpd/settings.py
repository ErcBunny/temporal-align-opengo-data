"""The WearGait-PD audit's configuration: its pairs and constants, the config sections (SETTINGS, RUN_SETTINGS) and the
settings read from them, which the other modules read as S.NAME (apply_settings() sets them here and in
audit_core.params, in main() and in every worker process)."""

from pathlib import Path

from audit_core import configspec, figures, sigproc
from audit_core import params as P


FPS = 100.0                  # every stream of a take is on the walkway's 100 Hz frames
FEET = ['L_Foot', 'R_Foot']
SIDE = {'L_Foot': 'L', 'R_Foot': 'R'}
SITES = {'NLS': 'JHOC', 'HC': 'Bayview', 'WPD': 'Seattle', 'WHC': 'Seattle'}
# The 13 Xsens MTw sites (two Awinda stations, one recording).
XSENS_ALL = ['Forehead', 'Xiphoid', 'LowerBack', 'L_Wrist', 'R_Wrist', 'L_MidLatThigh', 'R_MidLatThigh', 'L_LatShank',
             'R_LatShank', 'L_Ankle', 'R_Ankle', 'L_DorsalFoot', 'R_DorsalFoot']
# The walkway check of each foot: its key in the summary and its label.
WALKWAY = {'L_Foot': 'walkway_L', 'R_Foot': 'walkway_R'}
WALKWAY_LABELS = {'walkway_L': 'L Walkway', 'walkway_R': 'R Walkway'}
# The Newton check's reference (labels in figures.NEWTON_LABELS).
NEWTON_REFS = ['lowerback']
NEWTON_LABELS = {'lowerback': 'L4/L5 IMU'}
NEWTON_DESCRIPTIONS = {
    'lowerback': 'the LowerBack (L4/L5) Xsens FreeAcc_U, its vertical acc in the earth frame with gravity removed '
                 'by the Xsens filter: a proxy for the centre of mass (the 13 IMUs give no segment positions)',
}
# The bands of the Xsens error frames and of the walkway check's frames off the mat, in their light versions.
PAIR_COLORS = {'Xsens error': figures.GRAY, 'off mat': '#A0A0A0'}


# The settings, all from the config (load_config); main() and the worker processes set these module
# constants and the shared code's (audit_core.params) with apply_settings(). config section -> key ->
# (constant, type).
SETTINGS = {
    'constants': configspec.CONSTANTS,
    'data_checks': {
        'grid_tolerance_s': ('GRID_TOL_S', float),
        'min_data_s': ('MIN_DATA_S', float),
        'native_acc_max': ('NATIVE_ACC_MAX', float),
    },
    'xsens': {
        'max_acc': ('XSENS_MAX_ACC', float),
        'max_gyro': ('XSENS_MAX_GYR', float),
        'error_margin_s': ('XSENS_ERROR_MARGIN_S', float),
        'splice_min_deg': ('SPLICE_MIN_DEG', float),
        'splice_min_sensors': ('SPLICE_MIN_SENSORS', int),
    },
    'methods': {
        **configspec.INSOLE_ACC,
        'fit_lowpass_hz': ('FIT_LP_HZ', float),
        'fit_lowpass_order': ('FIT_LP_ORDER', int),
        'foot_channels': ('FOOT_CHANNELS', configspec.subset_of(*sigproc.FOOT_CHANNEL_NAMES)),
        'walkway_pass_gap_s': ('WALKWAY_PASS_GAP_S', float),
        'walkway_min_s': ('WALKWAY_MIN_S', float),
    },
    'shank_sync': {
        'baseline_ms': ('SYNC_BASELINE_MS', float),
        'max_lag_s': ('SYNC_MAX_LAG_S', float),
        'max_deviation_ms': ('SYNC_MAX_DEV_MS', float),
        'min_ncc': ('SYNC_MIN_NCC', float),
    },
    'walkway_xsens': {
        'max_shift_stride': ('WX_MAX_SHIFT_STRIDE', float),
        'stride_range_s': ('STRIDE_RANGE_S', configspec.list_of(float)),
        'stride_min_acf': ('STRIDE_MIN_ACF', float),
        'max_shift_s': ('WX_MAX_SHIFT_S', float),
        'rate_ppm': ('WX_RATES_PPM', 'grid'),
        'min_cover_s': ('WX_MIN_COVER_S', float),
        'pass_min_s': ('WX_PASS_MIN_S', float),
        'pass_window_s': ('WX_PASS_WINDOW_S', float),
        'pass_min_ncc': ('WX_PASS_MIN_NCC', float),
        'max_offset_ms': ('WX_MAX_OFFSET_MS', float),
    },
    'status': {
        'common_max_dt_s': ('COMMON_MAX_DT_S', float),
        'common_max_step_diff_ms': ('COMMON_MAX_STEP_DIFF_MS', float),
        'common_offset_ms': ('COMMON_OFFSET_MS', float),
        'common_max_lr_ms': ('COMMON_MAX_LR_MS', float),
    },
    'signals': configspec.SIGNALS,
    'ncc_delta': configspec.NCC_DELTA,
    'reporting': configspec.REPORTING,
    'breakpoints': configspec.BREAKPOINTS,
    'correction': configspec.CORRECTION,
    'quality': {
        **configspec.QUALITY,
        'walkway_drop': ('QUALITY_WALKWAY_DROP', float),
        'walkway_min_ncc': ('QUALITY_WALKWAY_MIN_NCC', float),
    },
    'display': configspec.DISPLAY,
    'figure': {**configspec.FIGURE, 'walkway_group_height': ('WALKWAY_GROUP_HEIGHT', float)},
}
RUN_SETTINGS = configspec.run_settings({'dir': 'path', 'cache_dir': 'path', 'subject': configspec.null_or(str),
                                        'task': configspec.null_or(str)})

G: float
GRID_TOL_S: float
MIN_DATA_S: float
NATIVE_ACC_MAX: float
XSENS_MAX_ACC: float
XSENS_MAX_GYR: float
XSENS_ERROR_MARGIN_S: float
SPLICE_MIN_DEG: float
SPLICE_MIN_SENSORS: int
FIT_LP_HZ: float
FIT_LP_ORDER: int
FOOT_CHANNELS: list
WALKWAY_PASS_GAP_S: float
WALKWAY_MIN_S: float
SYNC_BASELINE_MS: float
SYNC_MAX_LAG_S: float
SYNC_MAX_DEV_MS: float
SYNC_MIN_NCC: float
WX_MAX_SHIFT_STRIDE: float
STRIDE_RANGE_S: list
STRIDE_MIN_ACF: float
WX_MAX_SHIFT_S: float
WX_RATES_PPM: tuple      # configspec.Grid
WX_MIN_COVER_S: float
WX_PASS_MIN_S: float
WX_PASS_WINDOW_S: float
WX_PASS_MIN_NCC: float
WX_MAX_OFFSET_MS: float
COMMON_MAX_DT_S: float
COMMON_MAX_STEP_DIFF_MS: float
COMMON_OFFSET_MS: float
COMMON_MAX_LR_MS: float
IMU_LOWPASS_HZ: float
IMU_LOWPASS_ORDER: int
NCC_LP_HZ: float
CP_MAX_SHIFT_S: float
EDGE_S: float
QUALITY_MIN_NCC: float
QUALITY_MIN_MARGIN: float
QUALITY_SHIFT_EDGE_S: float
QUALITY_WALKWAY_DROP: float
QUALITY_WALKWAY_MIN_NCC: float
FOOT_GROUP_HEIGHT: float
WALKWAY_GROUP_HEIGHT: float
SEARCH_ROW_HEIGHT: float
BREAKPOINT_GROUP_HEIGHT: float
# Not config keys: load_config() sets them from data.dir and data.cache_dir (read_columns()); it also sets
# XSENS_SITES (none: the feet only) and NEWTON_REFS for the shared code.
DATA_DIR: Path
CACHE_DIR: Path


def apply_settings(settings):
    """Overwrite the tunable module constants, here and the shared code's (worker processes do not see
    main()'s values)."""
    globals().update(settings)
    configuration = P.configure(settings)
    figures.apply_style(pair_colors=PAIR_COLORS, newton_labels=NEWTON_LABELS)
    return configuration


def load_config(path):
    """The run settings ({section: {key: value}} of RUN_SETTINGS) and the module settings ({constant: value}
    of SETTINGS) from the YAML config at ``path`` (configspec.load())."""
    run, settings = configspec.load(path, SETTINGS, RUN_SETTINGS)
    if not settings['WX_MAX_SHIFT_S'] < settings['CP_MAX_SHIFT_S']:
        raise SystemExit('config: walkway_xsens.max_shift_s must be shorter than breakpoints.max_shift_s')
    lo, hi = (settings['STRIDE_RANGE_S'] + [0, 0])[:2]
    if len(settings['STRIDE_RANGE_S']) != 2 or not 0 < lo < hi:
        raise SystemExit('config: walkway_xsens.stride_range_s must be [low, high] with 0 < low < high')
    if not 0 < settings['WX_MAX_SHIFT_STRIDE'] < 0.5:
        raise SystemExit('config: walkway_xsens.max_shift_stride must be within (0, 0.5): under half a stride')
    if not settings['WX_MAX_SHIFT_STRIDE'] * hi < settings['CP_MAX_SHIFT_S']:
        raise SystemExit('config: walkway_xsens.max_shift_stride x stride_range_s[1] must be shorter than '
                         'breakpoints.max_shift_s')
    settings.update(DATA_DIR=run['data']['dir'], CACHE_DIR=run['data']['cache_dir'], XSENS_SITES=[],
                    NEWTON_REFS=NEWTON_REFS)
    return run, settings
