"""The Grouvel 2023 (human gait and other movements) audit's configuration: its pairs and constants, the config sections
(SETTINGS, RUN_SETTINGS) and the settings read from them, which the other modules read as S.NAME (apply_settings()
sets them here and in audit_core.params, in main() and in every worker process)."""

from audit_core import configspec, figures, sigproc
from audit_core import params as P


INSOLE_FPS = 100.0           # the insoles' nominal rate: the even grid their samples are put on for the clock fit
OMC_FPS = 100.0              # c3d POINT:RATE (checked)
# The 8 Physilogs (feet, shanks, thighs, pelvis, trunk), each on its own 4-marker cluster (<site>1..4 in the c3d).
PHYSILOG_SITES = ['LF', 'RF', 'LS', 'RS', 'LT', 'RT', 'SA', 'TR']
FEET = ['L_Foot', 'R_Foot']
SIDE = {'L_Foot': 'L', 'R_Foot': 'R'}
GO_SIDE = {'L_Foot': 'left', 'R_Foot': 'right'}
# The Physilog 6S on each foot: its file's site code (PXX_S01_<site>_Inertial_sensor.BIN).
FOOT_SITE = {'L_Foot': 'LF', 'R_Foot': 'RF'}
PHYSILOG_TICK_HZ = 512.0     # the .BIN records' tick counter; acc and gyro every 2 ticks (256 Hz)
PHYSILOG_TICKS_PER_SAMPLE = 2


NEWTON_REF = 'pelvis'        # the Newton check's reference (P.NEWTON_REFS): the |acc| of newton.site's Physilog


def apply_settings(settings):
    """Overwrite the tunable module constants, here and the shared code's (worker processes do not see
    main()'s values)."""
    globals().update(settings)
    configuration = P.configure(settings)
    figures.apply_style(pair_colors=PAIR_COLORS,
                        newton_labels={NEWTON_REF: f'{settings["NEWTON_SITE"]} Physilog |a|'})
    return configuration


# The settings, all from the config (load_config); main() and the worker processes set these module
# constants and the shared code's (audit_core.params) with apply_settings(). config section -> key ->
# (constant, type).
SETTINGS = {
    'constants': configspec.CONSTANTS,
    'reporting': configspec.REPORTING,
    'smoothing': {
        'lowpass_hz': ('OMC_LP_HZ', float),
        'lowpass_order': ('OMC_LP_ORDER', int),
        'central_differences': ('OMC_CENTRAL_DIFFS', int),
        'clip_margin_s': ('CLIP_MARGIN_S', float),
    },
    'physilog': {
        'acc_lsb_per_g': ('PHYSILOG_ACC_LSB_PER_G', float),
        'gyro_lsb_per_dps': ('PHYSILOG_GYR_LSB_PER_DPS', float),
    },
    'methods': {
        **configspec.INSOLE_ACC,
        'match_omc': ('MATCH_OMC', bool),
        'foot_channels': ('FOOT_CHANNELS', configspec.subset_of(*sigproc.FOOT_CHANNEL_NAMES)),
    },
    'plates': {
        'contact_n': ('PLATE_CONTACT_N', float),
    },
    'clock': {
        'insole_search_s': ('CLOCK_INSOLE_SEARCH_S', float),
        'physilog_search_s': ('CLOCK_PHYSILOG_SEARCH_S', float),
        'margin_exclude_s': ('CLOCK_MARGIN_EXCLUDE_S', float),
    },
    'omc': {**configspec.VECTOR_HAMPEL,
        **configspec.FOOT_GEOMETRY,
        'glitch_sigmas': ('GLITCH_SIGMAS', float),
        'glitch_window_s': ('GLITCH_WINDOW_S', float),
        'dropout_margin_s': ('OMC_DROPOUT_MARGIN_S', float),
        'foot_offset_m': ('FOOT_OFFSET_M', configspec.list_of(float)),
    },
    'qtm': {
        'search_s': ('QTM_SEARCH_S', float),
        'min_ncc': ('QTM_MIN_NCC', float),
        'min_margin': ('QTM_MIN_MARGIN', float),
        'accepted_anchors': ('QTM_ACCEPTED', configspec.list_of(str)),
        'crop_beyond_s': ('QTM_CROP_BEYOND_S', float),
        'crop_agree_frames': ('QTM_CROP_AGREE_FRAMES', int),
        'skip_sessions': ('QTM_SKIP', configspec.list_of(str)),
    },
    'breakpoints': configspec.BREAKPOINTS,
    'correction': configspec.CORRECTION,
    'quality': configspec.QUALITY,
    'newton': {
        'site': ('NEWTON_SITE', str),
        'lowpass_hz': ('NCC_LP_HZ', float),
        'lowpass_order': ('NCC_LP_ORDER', int),
    },
    'display': {
        **configspec.DISPLAY,
        'bin_s': ('BIN_S', float),
        'anchor_view_s': ('ANCHOR_VIEW_S', float),
        'qtm_search_ncc_range': ('QTM_SEARCH_NCC_RANGE', float),
    },
    'figure': {
        **configspec.FIGURE,
        'sync_group_height': ('SYNC_GROUP_HEIGHT', float),
        'force_group_height': ('FORCE_GROUP_HEIGHT', float),
        'qtm_group_height': ('QTM_GROUP_HEIGHT', float),
        'rod_group_height': ('ROD_GROUP_HEIGHT', float),
        'newton_group_height': ('NEWTON_GROUP_HEIGHT', float),
        'crop_row_height': ('CROP_ROW_HEIGHT', float),
    },
}
RUN_SETTINGS = {
    'data': {'dir': 'path', 'subject': configspec.null_or(str), 'timezone': str},
    'output': {'dir': 'path', 'alignment_dir': 'path'},
    'run': {'jobs': configspec.null_or(int), 'serve': configspec.null_or(int)},
}


# The settings the Grouvel modules read (S.NAME).
G: float
MATCH_OMC: bool
OMC_LP_HZ: float
OMC_LP_ORDER: int
OMC_CENTRAL_DIFFS: int
CLIP_MARGIN_S: float
PHYSILOG_ACC_LSB_PER_G: float
PHYSILOG_GYR_LSB_PER_DPS: float
CLOCK_INSOLE_SEARCH_S: float
CLOCK_PHYSILOG_SEARCH_S: float
CLOCK_MARGIN_EXCLUDE_S: float
FOOT_OFFSET_M: list
FOOT_MIN_TRIANGLE_SINE: float
FOOT_MAX_ANGULAR_SPEED: float
PLATE_CONTACT_N: float
OMC_DROPOUT_MARGIN_S: float
QTM_SEARCH_S: float
QTM_MIN_NCC: float
QTM_MIN_MARGIN: float
QTM_ACCEPTED: list
QTM_CROP_BEYOND_S: float
QTM_CROP_AGREE_FRAMES: int
QTM_SKIP: list
QTM_GROUP_HEIGHT: float
ROD_GROUP_HEIGHT: float
BIN_S: float
ANCHOR_VIEW_S: float
QTM_SEARCH_NCC_RANGE: float
CROP_ROW_HEIGHT: float
FOOT_GROUP_HEIGHT: float
BREAKPOINT_GROUP_HEIGHT: float
SEARCH_ROW_HEIGHT: float
SYNC_GROUP_HEIGHT: float
FORCE_GROUP_HEIGHT: float
NEWTON_GROUP_HEIGHT: float
NEWTON_SITE: str


def load_config(path):
    """The run settings ({section: {key: value}} of RUN_SETTINGS) and the module settings ({constant: value}
    of SETTINGS) from the YAML config at ``path`` (configspec.load())."""
    run, settings = configspec.load(path, SETTINGS, RUN_SETTINGS)
    configspec.validate_foot_offset(settings['FOOT_OFFSET_M'])
    configspec.validate_foot_geometry(settings)
    if settings['BIN_S'] <= 0:
        raise SystemExit('config: display.bin_s must be positive')
    settings.update(XSENS_SITES=[], NEWTON_REFS=[NEWTON_REF])         # no pairs besides the feet
    return run, settings


# The bands of the QTM recordings on the session pages, drawn in their light version.
PAIR_COLORS = {'uncropped trial': '#7F8FAD', 'cropped trial': '#E69F00', 'rod impact': '#D1495B'}
# The OMC references of the trials (the anatomical foot) and the plate force of each foot.
OMC_COLOR = figures.C3
PLATE_COLORS = {'L_Foot': figures.C5, 'R_Foot': figures.C4}
# The colors of the Physilog sync subplot: one per slave site.
PAIR_COLORS.update({site: color for site, color in zip(
    ['LF', 'RF', 'LS', 'RS', 'LT', 'RT', 'SA', 'TR'],
    [figures.C0, figures.C1, figures.C2, figures.C3, figures.C4, figures.C5, '#FF6692', '#B6E880'])})
