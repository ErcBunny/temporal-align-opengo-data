"""The KEDL audit's configuration: its pairs and constants, the config sections (SETTINGS, RUN_SETTINGS) and the
settings read from them, which the other modules read as S.NAME (apply_settings() sets them here and in
audit_core.params, in main() and in every worker process)."""

import math

from audit_core import configspec, figures, sigproc
from audit_core import params as P

FEET = sigproc.FEET                       # L_Foot, R_Foot: the insole IMU vs the OMC foot, the pairs fitted
SIDE = {'L_Foot': 'L', 'R_Foot': 'R'}      # the markers' and the belts' prefix
# The insole files' side column (BioMechPro's procInsole(): leftID 0, rightID 1).
INSOLE_SIDE_ID = {'L': 0, 'R': 1}
OMC_FPS = 128.0
XSENS_FPS = 240.0
INSOLE_FPS = 100.0
# The Xsens suit against the OMC (IMC vs OMC): one correction for the suit, fitted on the |angular velocity| of every
# sensor whose segment the OMC tracks with a rigid marker set (label, MVNX sensor, markers; T8 has none) at once; each
# sensor also aligned on its own, its placement against the suit's being the suit's internal timeline misalignment.
XSENS = 'Xsens'
XSENS_SEGMENTS = [('L foot', 'LeftFoot', ['LCAL', 'L1MT', 'L5MT']),
                  ('R foot', 'RightFoot', ['RCAL', 'R1MT', 'R5MT']),
                  ('L shank', 'LeftLowerLeg', ['LS1', 'LS2', 'LS3']),
                  ('R shank', 'RightLowerLeg', ['RS1', 'RS2', 'RS3']),
                  ('L thigh', 'LeftUpperLeg', ['LT1', 'LT2', 'LT3']),
                  ('R thigh', 'RightUpperLeg', ['RT1', 'RT2', 'RT3']),
                  ('pelvis', 'Pelvis', ['RASI', 'LASI', 'SACR'])]
PAIR_LABELS = {XSENS: 'Xsens'}
PAIR_COLORS = {XSENS: figures.C4, 'OMC lost': figures.GRAY}
# The trials the authors synchronized (the paper's 13 movements), and those they did not (no DeltaT): MVC is placed
# by its subject's median DeltaT (Force, Motion) and a coarse lag search (main()'s second pass); static_pose is not
# audited.
TRIALS = ['walk_09', 'walk_18', 'walk_27', 'walk_36', 'walk_45', 'walk_54', 'run_63', 'run_81', 'run_99', 'jump',
          'squat', 'lunge', 'land']
NO_DELTA_TRIALS = ['MVC']
# The Newton check's references: the whole-body centre of mass by de Leva's segmental method on the OMC markers (the
# head and arms approximated: signals.deleva_centre_of_mass()), then the pelvis markers' centre, a proxy.
NEWTON_REFS = ['com', 'pelvis']
PELVIS_MARKERS = ['RASI', 'LASI', 'SACR']
DELEVA_MARKERS = ['RASI', 'LASI', 'SACR', 'CLAV', 'RACR', 'LACR'] + [
    f'{s}{m}' for s in 'LR' for m in ('CAL', '1MT', '5MT', 'LM', 'MM', 'LFE', 'MFE')]
NEWTON_LABELS = {'com': 'OMC de Leva CoM', 'pelvis': 'OMC pelvis'}
NEWTON_DESCRIPTIONS = {
    'com': "the whole-body centre of mass by de Leva's (1996) segmental method on the OMC markers, female / male "
           'parameters: feet (CAL to the toe tip, CAL + the shoe length), shanks (the malleoli midpoints), thighs (the '
           'femoral epicondyle midpoints; hip centres by Bell et al. 1990 from RASI, LASI, SACR), the trunk (the hip '
           "centres' midpoint to CLAV, de Leva's trunk proportions); no head or arm markers: the head on the trunk "
           "axis above CLAV (its top at the subject's height in upright frames), the arms hanging along the trunk axis "
           "from 17% of the bi-acromial width below each ACR, de Leva's mean segment lengths (no arm swing)",
    'pelvis': 'the centre of the OMC pelvis markers (RASI, LASI, SACR), a proxy for the centre of mass'}
# The treadmill check: each insole's force vs its belt's vertical force.
TREADMILL = 'Treadmill'
PAIR_COLORS[TREADMILL] = figures.C3
# The group backgrounds of the pages, by group.
# feet, breakpoints, newton, treadmill, xsens, xsens breakpoints, ncc delta
GROUPS = (0, 1, 2, 3, 0, 1, 5)

SETTINGS = {
    'constants': configspec.CONSTANTS,
    'omc': {
        **configspec.FOOT_GEOMETRY,
        'lowpass_hz': ('OMC_LP_HZ', float),
        'lowpass_order': ('OMC_LP_ORDER', int),
        'central_differences': ('OMC_CENTRAL_DIFFS', int),
        'glitch_sigmas': ('GLITCH_SIGMAS', float),
        'glitch_window_s': ('GLITCH_WINDOW_S', float),
        'dropout_margin_s': ('OMC_DROPOUT_MARGIN_S', float),
        'foot_offset_m': ('FOOT_OFFSET_M', configspec.list_of(float)),
    },
    'methods': {
        **configspec.INSOLE_ACC,
        'match_omc': ('MATCH_OMC', bool),
        'foot_channels': ('FOOT_CHANNELS', configspec.subset_of(*sigproc.FOOT_CHANNEL_NAMES)),
        'clip_margin_s': ('CLIP_MARGIN_S', float),
        'coarse_search_s': ('COARSE_SEARCH_S', float),
        'min_acc_motion_m_s2': ('MIN_ACC_MOTION', float),
        'min_gyro_motion_rad_s': ('MIN_GYRO_MOTION', float),
    },
    'xsens': {
        'dropout_margin_s': ('XSENS_DROPOUT_MARGIN_S', float),
        'min_coverage': ('XSENS_MIN_COVERAGE', float),
    },
    'signals': configspec.SIGNALS,
    'ncc_delta': configspec.NCC_DELTA,
    'reporting': configspec.REPORTING,
    'breakpoints': configspec.BREAKPOINTS,
    'correction': configspec.CORRECTION,
    'quality': configspec.QUALITY,
    'display': configspec.DISPLAY,
    'figure': {**configspec.FIGURE, 'newton_group_height': ('NEWTON_GROUP_HEIGHT', float),
               'treadmill_group_height': ('TREADMILL_GROUP_HEIGHT', float),
               'xsens_group_height': ('XSENS_GROUP_HEIGHT', float)},
}
RUN_SETTINGS = configspec.run_settings({'dir': 'path', 'subject': configspec.null_or(str),
                                        'trial': configspec.null_or(str)})

G: float
OMC_DROPOUT_MARGIN_S: float
FOOT_OFFSET_M: list
FOOT_MIN_TRIANGLE_SINE: float
FOOT_MAX_ANGULAR_SPEED: float
MATCH_OMC: bool
FOOT_CHANNELS: list
CLIP_MARGIN_S: float
COARSE_SEARCH_S: float
MIN_ACC_MOTION: float
MIN_GYRO_MOTION: float
XSENS_DROPOUT_MARGIN_S: float
XSENS_MIN_COVERAGE: float
CORR_OFFSETS_MS: tuple   # configspec.Grid
IMU_LOWPASS_HZ: float
IMU_LOWPASS_ORDER: int
NCC_LP_HZ: float
CP_MAX_SHIFT_S: float
CP_MIN_SPLIT_S: float
EDGE_S: float
MIN_MISFIT_REMOVED: float
OMC_LP_HZ: float
OMC_CENTRAL_DIFFS: int
FOOT_GROUP_HEIGHT: float
NEWTON_GROUP_HEIGHT: float
TREADMILL_GROUP_HEIGHT: float
XSENS_GROUP_HEIGHT: float
SEARCH_ROW_HEIGHT: float
BREAKPOINT_GROUP_HEIGHT: float


def apply_settings(settings):
    """Overwrite the tunable module constants, here and the shared code's (worker processes do not see main()'s
    values)."""
    globals().update(settings)
    configuration = P.configure(settings)
    figures.apply_style(pair_labels=PAIR_LABELS, pair_colors=PAIR_COLORS,
                        newton_labels=NEWTON_LABELS, groups=GROUPS)
    return configuration


def load_config(path):
    """The run settings and the module settings from the YAML config at ``path`` (configspec.load()); no Xsens sites
    for the shared code (the suit is fitted here, fit.fit_xsens()), the Newton check's references."""
    run, settings = configspec.load(path, SETTINGS, RUN_SETTINGS)
    configspec.validate_foot_offset(settings['FOOT_OFFSET_M'])
    configspec.validate_foot_geometry(settings)
    for key in ('MIN_ACC_MOTION', 'MIN_GYRO_MOTION'):
        if not math.isfinite(settings[key]) or settings[key] <= 0:
            raise ValueError('methods insole motion thresholds must be finite and positive')
    settings.update(XSENS_SITES=[], NEWTON_REFS=NEWTON_REFS)
    return run, settings
