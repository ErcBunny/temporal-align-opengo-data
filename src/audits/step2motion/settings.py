"""STEP2MOTION configuration on the existing shared audit sections."""

from audit_core import configspec, figures, params as P

NEWTON_DESCRIPTIONS = {'hips': 'BVH Hips joint (pelvis), a centre-of-mass proxy; waveform validation only'}
SETTINGS = {
    'constants': configspec.CONSTANTS,
    'reporting': configspec.REPORTING,
    'omc': {'lowpass_hz': ('OMC_LP_HZ', float), 'lowpass_order': ('OMC_LP_ORDER', int),
            'central_differences': ('OMC_CENTRAL_DIFFS', int), 'glitch_sigmas': ('GLITCH_SIGMAS', float),
            'glitch_window_s': ('GLITCH_WINDOW_S', float), 'foot_fraction': ('FOOT_FRACTION', float)},
    'methods': {**configspec.INSOLE_ACC, 'match_omc': ('MATCH_OMC', bool)},
    'signals': configspec.SIGNALS,
    'ncc_delta': configspec.NCC_DELTA,
    'breakpoints': configspec.BREAKPOINTS, 'correction': configspec.CORRECTION,
    'quality': configspec.QUALITY, 'display': configspec.DISPLAY, 'figure': configspec.FIGURE,
}
RUN_SETTINGS = configspec.run_settings({'dir': 'path', 'subject': configspec.null_or(str),
                                        'take': configspec.null_or(str)})


def load_config(path):
    run, settings = configspec.load(path, SETTINGS, RUN_SETTINGS)
    if not 0 <= settings['FOOT_FRACTION'] <= 1:
        raise ValueError('omc.foot_fraction must be between zero and one')
    if settings['OMC_CENTRAL_DIFFS'] != 2:
        raise ValueError('STEP2MOTION acceleration requires omc.central_differences: 2')
    settings.update(FOOT_CHANNELS=['acc', 'angvel'], XSENS_SITES=[], NEWTON_REFS=['hips'])
    return run, settings


def apply_settings(settings):
    globals().update(settings)
    configuration = P.configure(settings)
    figures.apply_style(newton_labels={'hips': 'Hips joint'})
    return configuration
