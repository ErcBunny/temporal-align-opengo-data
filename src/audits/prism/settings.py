"""The PRISM audit's configuration: its pairs and constants, the config sections (SETTINGS, RUN_SETTINGS) and the
settings read from them, which the other modules read as S.NAME (apply_settings() sets them here and in
audit_core.params, in main() and in every worker process)."""

from pathlib import Path

from audit_core import configspec, figures, sigproc
from audit_core import params as P

from .smpl import smpl_available


XSENS = ['Pelvis', 'L_Knee', 'R_Knee']       # the Xsens MTw sites PRISM releases
PAIR_LABELS = {'Pelvis': 'Pelvis', 'L_Knee': 'L knee', 'R_Knee': 'R knee'}
PAIR_COLORS = {'Pelvis': figures.C3, 'L_Knee': figures.C4, 'R_Knee': figures.C5}

# The settings, all from the config (load_config); main() and the worker processes set these module
# constants and the shared code's (audit_core.params) with apply_settings(). config section -> key ->
# (constant, type); 'grid' is a {min, max, coarse_step, fine_step} mapping read as a configspec.Grid.
SETTINGS = {
    'constants': configspec.CONSTANTS,
    'omc': {**configspec.VECTOR_HAMPEL,
        'lowpass_hz': ('OMC_LP_HZ', float),
        'lowpass_order': ('OMC_LP_ORDER', int),
        'central_differences': ('OMC_CENTRAL_DIFFS', int),
        'fps_tolerance': ('FPS_TOLERANCE', float),
        'glitch_sigmas': ('GLITCH_SIGMAS', float),
        'glitch_window_s': ('GLITCH_WINDOW_S', float),
    },
    'methods': {
        **configspec.INSOLE_ACC,
        'match_omc': ('MATCH_OMC', bool),
        'xsens_sites': ('XSENS_SITES', configspec.subset_of(*XSENS)),
        'foot_channels': ('FOOT_CHANNELS', configspec.subset_of(*sigproc.FOOT_CHANNEL_NAMES)),
    },
    'signals': configspec.SIGNALS,
    'ncc_delta': configspec.NCC_DELTA,
    'reporting': configspec.REPORTING,
    'breakpoints': configspec.BREAKPOINTS,
    'correction': {**configspec.CORRECTION, **configspec.SITE_RATE},
    'quality': configspec.QUALITY,
    'display': configspec.DISPLAY,
    'figure': {**configspec.FIGURE, 'xsens_group_height': ('XSENS_GROUP_HEIGHT', float)},
}
RUN_SETTINGS = configspec.run_settings({'dir': 'path', 'smpl_dir': 'path', 'subject': configspec.null_or(str),
                                        'take': configspec.null_or(str)})

# The settings the PRISM modules read (S.NAME).
G: float
OMC_LP_HZ: float
OMC_LP_ORDER: int
OMC_CENTRAL_DIFFS: int
FPS_TOLERANCE: float
MATCH_OMC: bool
XSENS_SITES: list
IMU_LOWPASS_HZ: float
IMU_LOWPASS_ORDER: int
NCC_LP_HZ: float
CP_MAX_SHIFT_S: float
EDGE_S: float
CORR_RATES_PPM: tuple    # configspec.Grid
SITE_RATES_PPM: tuple    # configspec.Grid
FOOT_GROUP_HEIGHT: float
XSENS_GROUP_HEIGHT: float
SEARCH_ROW_HEIGHT: float
BREAKPOINT_GROUP_HEIGHT: float
# Not config keys: load_config() derives them from data.smpl_dir (read here by missing_com_note()).
SMPL_DIR: Path = None
NEWTON_REFS: list = []


def apply_settings(settings):
    """Overwrite the tunable module constants, here and the shared code's (worker processes do not see
    main()'s values)."""
    globals().update(settings)
    configuration = P.configure(settings)
    figures.apply_style(pair_labels=PAIR_LABELS, pair_colors=PAIR_COLORS, newton_labels=NEWTON_LABELS)
    return configuration


# The Newton check's references (NEWTON_REFS: com only with the SMPL model in data.smpl_dir), both OMC:
# their short labels and what they are.
NEWTON_LABELS = {'com': 'de Leva CoM', 'omc_pelvis': 'Pelvis vertex'}
NEWTON_DESCRIPTIONS = {
    'com': "the whole-body centre of mass from smpl_params (de Leva's 1996 segmental method on the SMPL joints, "
           'female / male parameters), differentiated like the OMC acc',
    'omc_pelvis': 'the OMC/SMPL pelvis vertex (imu_gt.Pelvis), a proxy for the centre of mass',
}


def missing_com_note():
    """Why the de Leva CoM is not among NEWTON_REFS (shown in the terminal and the index notes); '' if it is."""
    if 'com' in NEWTON_REFS:
        return ''
    where = SMPL_DIR.relative_to(configspec.REPO_ROOT) if SMPL_DIR.is_relative_to(configspec.REPO_ROOT) else SMPL_DIR
    return f'{figures.NEWTON_LABELS["com"]} left out: no SMPL model in {where} (data.smpl_dir)'


def load_config(path):
    """The run settings ({section: {key: value}} of RUN_SETTINGS) and the module settings ({constant: value}
    of SETTINGS) from the YAML config at ``path`` (configspec.load()). The settings also get SMPL_DIR
    (data.smpl_dir) and NEWTON_REFS: com and omc_pelvis with the SMPL model files there, else omc_pelvis."""
    run, settings = configspec.load(path, SETTINGS, RUN_SETTINGS)
    smpl_dir = run['data']['smpl_dir']
    settings.update(SMPL_DIR=smpl_dir,
                    NEWTON_REFS=(['com'] if smpl_available(smpl_dir) else []) + ['omc_pelvis'])
    return run, settings
