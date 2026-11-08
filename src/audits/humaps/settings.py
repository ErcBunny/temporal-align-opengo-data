"""The HUMAPS-4D audit's configuration: its pairs and constants, the config sections (SETTINGS, RUN_SETTINGS) and the
settings read from them, which the other modules read as S.NAME (apply_settings() sets them here and in
audit_core.params, in main() and in every worker process)."""

from plotly.colors import qualitative

from audit_core import configspec, figures, sigproc
from audit_core import params as P


FEET = ['L_Foot', 'R_Foot']
FOOT_SIDES = {'L_Foot': 'Left', 'R_Foot': 'Right'}
FOOT_COLUMNS = {'L_Foot': 'left', 'R_Foot': 'right'}
# The 16 Delsys sensors (one electrode IMU each, the EMG and IMU of a site sit together); the names are
# the imu.csv column prefixes. methods.imu_sites picks the ones audited.
ALL_IMU_SITES = ['Arm_Left', 'Arm_Right', 'Forearm_Left', 'Forearm_Right',
                 'Thigh-Front_Left', 'Thigh-Front_Right', 'Thigh-Outward_Left', 'Thigh-Outward_Right',
                 'Thigh-Back_Left', 'Thigh-Back_Right',
                 'Leg-Outward_Left', 'Leg-Outward_Right', 'Leg-Inward_Left', 'Leg-Inward_Right',
                 'Leg-Back_Left', 'Leg-Back_Right']
OMC_FPS = 120.0              # skeleton.csv: consecutive Frame values, Time = (Frame - 1) / 120 (to 1e-5)
JOINT_NAMES = ['Hips', 'Spine', 'Spine1', 'Spine2', 'Neck', 'Head',
               'LeftShoulder', 'LeftArm', 'LeftForeArm', 'LeftForeArmRoll', 'LeftHand',
               'RightShoulder', 'RightArm', 'RightForeArm', 'RightForeArmRoll', 'RightHand',
               'LeftUpLeg', 'LeftLeg', 'LeftFoot', 'LeftToeBase',
               'RightUpLeg', 'RightLeg', 'RightFoot', 'RightToeBase']


def site_joints(name):
    """(side, proximal joint, distal joint) of an IMU site's limb segment: the site's reference point is
    site_point of the way between the two joints."""
    base, side = name.rsplit('_', 1)
    if base == 'Arm':
        return side, 'Arm', 'ForeArm'
    if base == 'Forearm':
        return side, 'ForeArm', 'Hand'
    if base.startswith('Thigh'):
        return side, 'UpLeg', 'Leg'
    if base.startswith('Leg'):
        return side, 'Leg', 'Foot'
    raise ValueError(f'unknown IMU site {name}')


def site_label(name):
    """'Arm_Left' -> 'L arm': the pair label of an IMU site."""
    base, side = name.rsplit('_', 1)
    return f'{side[0]} {base.lower()}'


PAIR_LABELS = {name: site_label(name) for name in ALL_IMU_SITES}
# The site colors, one per site and none of the feet's or 'Force''s (they keep the shared colors); a
# site's light version (released()) is its pair color mixed with white, as for the feet.
_SITE_COLORS = ['#AB63FA', '#FFA15A', '#19D3F3'] + [c for c in qualitative.Dark24
                                                    if c not in (figures.C0, figures.C1, figures.C2)]
PAIR_COLORS = {name: _SITE_COLORS[k] for k, name in enumerate(ALL_IMU_SITES)}
# The bands of the OMC time left out (the frames the skeleton lost), drawn in its light version.
PAIR_COLORS['OMC lost'] = figures.GRAY

# The Newton check's references, both OMC (the keys of methods.newton_refs): their short labels and
# what they are.
NEWTON_LABELS = {'com': 'de Leva CoM', 'hips': 'Hips joint'}
NEWTON_DESCRIPTIONS = {
    'com': "the whole-body centre of mass from the QTM skeleton joints (de Leva's 1996 segmental method "
           'with approximations; see the de Leva section of src/audit_humaps.py), differentiated like the '
           'OMC acc',
    'hips': 'the Hips joint (pelvis), a proxy for the centre of mass',
}


def apply_settings(settings):
    """Overwrite the tunable module constants, here and the shared code's (worker processes do not see
    main()'s values)."""
    globals().update(settings)
    configuration = P.configure(settings)
    figures.apply_style(pair_labels=PAIR_LABELS, pair_colors=PAIR_COLORS, newton_labels=NEWTON_LABELS)
    return configuration


# The settings, all from the config (load_config); main() and the worker processes set these module
# constants and the shared code's (audit_core.params) with apply_settings(). config section -> key ->
# (constant, type).
SETTINGS = {
    'constants': configspec.CONSTANTS,
    'omc': {
        'lowpass_hz': ('OMC_LP_HZ', float),
        'lowpass_order': ('OMC_LP_ORDER', int),
        'central_differences': ('OMC_CENTRAL_DIFFS', int),
        'grid_tolerance_s': ('GRID_TOL_S', float),
        'dropout_margin_s': ('OMC_DROPOUT_MARGIN_S', float),
        'glitch_threshold_m': ('OMC_GLITCH_M', float),
        'glitch_max_frames': ('OMC_GLITCH_FRAMES', int),
        'jump_threshold_m': ('OMC_JUMP_M', float),
        'glitch_sigmas': ('GLITCH_SIGMAS', float),
        'glitch_window_s': ('GLITCH_WINDOW_S', float),
    },
    'methods': {
        **configspec.INSOLE_ACC,
        'match_omc': ('MATCH_OMC', bool),
        'imu_sites': ('IMU_SITES', configspec.subset_of(*ALL_IMU_SITES)),
        'foot_channels': ('FOOT_CHANNELS', configspec.subset_of(*sigproc.FOOT_CHANNEL_NAMES)),
        'foot_sole_offset_m': ('FOOT_SOLE_M', float),
        'still_speed_mps': ('STILL_MPS', float),
        'still_height_m': ('STILL_HEIGHT_M', float),
        'site_point': ('SITE_POINT', float),
        'newton_refs': ('NEWTON_REFS', configspec.subset_of('com', 'hips')),
    },
    'signals': configspec.SIGNALS,
    'ncc_delta': configspec.NCC_DELTA,
    'reporting': configspec.REPORTING,
    'breakpoints': configspec.BREAKPOINTS,
    'correction': {**configspec.CORRECTION, **configspec.SITE_RATE},
    'quality': {**configspec.QUALITY, 'max_foot_pitch_dev_deg': ('QUALITY_MAX_PITCH_DEV_DEG', float)},
    'display': configspec.DISPLAY,
    'figure': {**configspec.FIGURE, 'site_group_height': ('SITE_GROUP_HEIGHT', float)},
}
RUN_SETTINGS = configspec.run_settings({'dir': 'path', 'subject': configspec.null_or(str),
                                        'take': configspec.null_or(str)})


# The settings the HUMAPS-4D modules read (S.NAME).
G: float
OMC_LP_HZ: float
OMC_CENTRAL_DIFFS: int
GRID_TOL_S: float
OMC_DROPOUT_MARGIN_S: float
OMC_GLITCH_M: float
OMC_GLITCH_FRAMES: int
OMC_JUMP_M: float
MATCH_OMC: bool
IMU_SITES: list
FOOT_SOLE_M: float
STILL_MPS: float
STILL_HEIGHT_M: float
SITE_POINT: float
NEWTON_REFS: list
IMU_LOWPASS_HZ: float
IMU_LOWPASS_ORDER: int
NCC_LP_HZ: float
CP_MAX_SHIFT_S: float
EDGE_S: float
CORR_RATES_PPM: tuple    # configspec.Grid
CORR_OFFSETS_MS: tuple   # configspec.Grid
SITE_RATES_PPM: tuple    # configspec.Grid
QUALITY_MIN_NCC: float
QUALITY_MIN_MARGIN: float
QUALITY_SHIFT_EDGE_S: float
QUALITY_MAX_PITCH_DEV_DEG: float
FOOT_GROUP_HEIGHT: float
SEARCH_ROW_HEIGHT: float
BREAKPOINT_GROUP_HEIGHT: float
SITE_GROUP_HEIGHT: float
# Not a config key: load_config() sets it to the IMU sites, for the shared plotting / index code.
XSENS_SITES: list


def load_config(path):
    """The run settings ({section: {key: value}} of RUN_SETTINGS) and the module settings ({constant: value}
    of SETTINGS) from the YAML config at ``path`` (configspec.load()). The settings also get XSENS_SITES (the
    IMU sites, for the shared plotting / index code)."""
    run, settings = configspec.load(path, SETTINGS, RUN_SETTINGS)
    if not 0 <= settings['SITE_POINT'] <= 1:
        raise SystemExit('config: methods.site_point must be within [0, 1]')
    if not -0.25 <= settings['FOOT_SOLE_M'] <= 0.1:
        raise SystemExit('config: methods.foot_sole_offset_m must be within the foot, [-0.25, 0.1] m')
    if settings['STILL_MPS'] <= 0 or settings['STILL_HEIGHT_M'] <= 0:
        raise SystemExit('config: methods.still_speed_mps and methods.still_height_m must be positive')
    if settings['OMC_DROPOUT_MARGIN_S'] < 0:
        raise SystemExit('config: omc.dropout_margin_s must not be negative')
    if settings['OMC_GLITCH_M'] <= 0 or settings['OMC_GLITCH_FRAMES'] < 1:
        raise SystemExit('config: omc.glitch_threshold_m must be positive and omc.glitch_max_frames at least 1')
    settings.update(XSENS_SITES=settings['IMU_SITES'])
    return run, settings
