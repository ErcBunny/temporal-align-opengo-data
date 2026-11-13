"""The Castellaz audit's configuration: its pairs, reference points and constants, the config sections
(SETTINGS, RUN_SETTINGS) and the settings read from them, which the other modules read as S.NAME
(apply_settings() sets them here and in audit_core.params, in main() and in every worker process)."""

import numpy as np

from audit_core import configspec, figures, sigproc
from audit_core import params as P

FEET = list(sigproc.FEET)
FORCESHOE_PAIRS = ['L_ForceShoe', 'R_ForceShoe']
PAIRS = FEET + FORCESHOE_PAIRS
SIDES = {'L_Foot': 'Left', 'R_Foot': 'Right'}

PAIR_LABELS = {'L_ForceShoe': 'L ForceShoe', 'R_ForceShoe': 'R ForceShoe'}
PAIR_COLORS = {'L_ForceShoe': figures.C3, 'R_ForceShoe': figures.C4}

NEWTON_LABELS = {'com': 'MVN CoM'}
NEWTON_DESCRIPTIONS = {
    'com': 'Author-synchronized MVN model centre-of-mass vertical acceleration, Z up; '
           'conditional waveform check',
}

SETTINGS = {
    'constants': configspec.CONSTANTS,
    'xsens': {
        'insole_foot_point': ('INSOLE_FOOT_POINT', float),
        'forceshoe_heel_extension_m': ('FORCESHOE_HEEL_EXTENSION_M', float),
    },
    'omc': {
        **configspec.VECTOR_HAMPEL,
        'lowpass_hz': ('OMC_LP_HZ', float),
        'lowpass_order': ('OMC_LP_ORDER', int),
        'central_differences': ('OMC_CENTRAL_DIFFS', int),
        'glitch_sigmas': ('GLITCH_SIGMAS', float),
        'glitch_window_s': ('GLITCH_WINDOW_S', float),
    },
    'methods': {
        **configspec.INSOLE_ACC,
        'match_omc': ('MATCH_OMC', bool),
        'foot_channels': ('FOOT_CHANNELS', configspec.subset_of(*sigproc.FOOT_CHANNEL_NAMES)),
    },
    'signals': configspec.SIGNALS,
    'ncc_delta': configspec.NCC_DELTA,
    'reporting': configspec.REPORTING,
    'breakpoints': configspec.BREAKPOINTS,
    'correction': configspec.CORRECTION,
    'quality': configspec.QUALITY,
    'display': {**configspec.DISPLAY, 'max_points': ('MAX_POINTS', int)},
    'figure': configspec.FIGURE,
}
RUN_SETTINGS = configspec.run_settings({'dir': 'path', 'subject': configspec.null_or(str),
                                        'take': configspec.null_or(str)})

G: float
INSOLE_FOOT_POINT: float
FORCESHOE_HEEL_EXTENSION_M: float
OMC_LP_HZ: float
OMC_LP_ORDER: int
OMC_CENTRAL_DIFFS: int
MATCH_OMC: bool
IMU_LOWPASS_HZ: float
NCC_LP_HZ: float
CP_MAX_SHIFT_S: float
EDGE_S: float
FOOT_GROUP_HEIGHT: float
SEARCH_ROW_HEIGHT: float
BREAKPOINT_GROUP_HEIGHT: float
MAX_POINTS: int


def apply_settings(settings):
    """Overwrite the tunable module constants, here and the shared code's (worker processes do not see
    main()'s values)."""
    globals().update(settings)
    configuration = P.configure(settings)
    figures.apply_style(pair_labels=PAIR_LABELS, pair_colors=PAIR_COLORS, newton_labels=NEWTON_LABELS)
    return configuration


def load_config(path):
    """The run settings ({section: {key: value}} of RUN_SETTINGS) and the module settings ({constant: value}
    of SETTINGS) from the YAML config at ``path`` (configspec.load()). The settings also get XSENS_SITES (none)
    and NEWTON_REFS, for the shared code."""
    run, settings = configspec.load(path, SETTINGS, RUN_SETTINGS)
    if not np.isfinite(settings['INSOLE_FOOT_POINT']) or not 0 <= settings['INSOLE_FOOT_POINT'] <= 1:
        raise SystemExit('config: xsens.insole_foot_point must be within [0, 1]')
    if not np.isfinite(settings['FORCESHOE_HEEL_EXTENSION_M']) or settings['FORCESHOE_HEEL_EXTENSION_M'] < 0:
        raise SystemExit('config: xsens.forceshoe_heel_extension_m must be finite and nonnegative')
    if settings['MAX_POINTS'] < 0:
        raise SystemExit('config: display.max_points must be nonnegative')
    if settings['OMC_CENTRAL_DIFFS'] != 2:
        raise ValueError('Require two acceleration derivatives')
    settings.update(XSENS_SITES=[], NEWTON_REFS=['com'])
    return run, settings
