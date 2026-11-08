"""The UnderPressure audit's configuration: its pairs and constants, the config sections (SETTINGS, RUN_SETTINGS) and
the settings read from them, which the other modules read as S.NAME (apply_settings() sets them here and in
audit_core.params, in main() and in every worker process)."""

from audit_core import configspec, figures, sigproc
from audit_core import params as P


FEET = ['L_Foot', 'R_Foot']
SIDES = {'L_Foot': ('left', 'Left', 'left_insole'), 'R_Foot': ('right', 'Right', 'right_insole')}
INSOLE_FRAMERATES = [10.0, 25.0, 50.0, 100.0]      # parsing.MoticonTXT._FRAMERATES
# The extrapolated parts are shaded in the light version of this (figures.released()).
OUTSIDE = 'Outside'
PAIR_COLORS = {OUTSIDE: figures.GRAY}
# The group backgrounds of the pages, by group (the NCC delta's is the sixth of the shared colours).
GROUPS = (0, 1, 2, 5)          # feet, feet breakpoints, newton, ncc delta
# The Newton check's references, both from Xsens (labels in figures.NEWTON_LABELS): the de Leva
# centre of mass first (the NCC delta's force sum is against it), then the pelvis origin, a proxy.
NEWTON_REFS = ['com', 'pelvis']
NEWTON_LABELS = {'com': 'de Leva CoM', 'pelvis': 'Pelvis origin'}
NEWTON_DESCRIPTIONS = {
    'com': "the whole-body centre of mass from the Xsens segments (de Leva's 1996 segmental method, female / male "
           'parameters per subjects.csv)',
    'pelvis': 'the Xsens pelvis origin (between the hip joints), a proxy for the centre of mass',
}


# The settings, all from the config (load_config); main() and the worker processes set these module
# constants and the shared code's (audit_core.params) with apply_settings(). config section -> key ->
# (constant, type).
SETTINGS = {
    'constants': configspec.CONSTANTS,
    'xsens': {
        'lowpass_hz': ('XSENS_LP_HZ', float),
        'lowpass_order': ('XSENS_LP_ORDER', int),
        'foot_point': ('FOOT_POINT', float),
    },
    'methods': {
        **configspec.INSOLE_ACC,
        'match_reference': ('MATCH_REFERENCE', bool),
        'foot_channels': ('FOOT_CHANNELS', configspec.subset_of(*sigproc.FOOT_CHANNEL_NAMES)),
    },
    'signals': configspec.SIGNALS,
    'ncc_delta': configspec.NCC_DELTA,
    'reporting': configspec.REPORTING,
    'breakpoints': configspec.BREAKPOINTS,
    'correction': configspec.CORRECTION,
    'quality': configspec.QUALITY,
    'display': configspec.DISPLAY,
    'figure': configspec.FIGURE,
}
RUN_SETTINGS = configspec.run_settings({'dir': 'path', 'subjects': 'path', 'subject': configspec.null_or(str),
                                        'take': configspec.null_or(str)})

G: float
XSENS_LP_HZ: float
XSENS_LP_ORDER: int
FOOT_POINT: float
MATCH_REFERENCE: bool
IMU_LOWPASS_HZ: float
IMU_LOWPASS_ORDER: int
NCC_LP_HZ: float
CP_MAX_SHIFT_S: float
EDGE_S: float
MIN_MISFIT_REMOVED: float
FOOT_GROUP_HEIGHT: float
SEARCH_ROW_HEIGHT: float
BREAKPOINT_GROUP_HEIGHT: float


def apply_settings(settings):
    """Overwrite the tunable module constants, here and the shared code's (worker processes do not see
    main()'s values)."""
    globals().update(settings)
    configuration = P.configure(settings)
    figures.apply_style(pair_colors=PAIR_COLORS, newton_labels=NEWTON_LABELS, groups=GROUPS)
    return configuration


def load_config(path):
    """The run settings ({section: {key: value}} of RUN_SETTINGS) and the module settings ({constant: value}
    of SETTINGS) from the YAML config at ``path`` (configspec.load()). The settings also get XSENS_SITES (none:
    the feet only) and NEWTON_REFS, for the shared code."""
    run, settings = configspec.load(path, SETTINGS, RUN_SETTINGS)
    settings.update(XSENS_SITES=[], NEWTON_REFS=NEWTON_REFS)
    return run, settings
