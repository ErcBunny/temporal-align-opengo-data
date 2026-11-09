"""WHIP configuration using the shared reference-audit sections."""

import numpy as np

from audit_core import configspec, figures, params as P

NEWTON_DESCRIPTIONS = {'hips': 'Published Hips joint (pelvis), a centre-of-mass proxy; waveform validation only'}

SETTINGS = {
    'constants': configspec.CONSTANTS,
    'omc': {'lowpass_hz': ('OMC_LP_HZ', float), 'lowpass_order': ('OMC_LP_ORDER', int),
            'central_differences': ('OMC_CENTRAL_DIFFS', int), 'glitch_sigmas': ('GLITCH_SIGMAS', float),
            'glitch_window_s': ('GLITCH_WINDOW_S', float),
            'foot_offset_m': ('FOOT_OFFSET_M', configspec.list_of(float)),
            'dropout_margin_s': ('DROPOUT_MARGIN_S', float)},
    'methods': {**configspec.INSOLE_ACC, 'match_omc': ('MATCH_OMC', bool)},
    'signals': configspec.SIGNALS, 'ncc_delta': configspec.NCC_DELTA,
    'reporting': configspec.REPORTING,
    'breakpoints': configspec.BREAKPOINTS, 'correction': configspec.CORRECTION,
    'quality': configspec.QUALITY, 'display': configspec.DISPLAY, 'figure': configspec.FIGURE,
}
RUN_SETTINGS = configspec.run_settings({'dir': 'path', 'subject': configspec.null_or(str),
                                        'take': configspec.null_or(str)})


def load_config(path):
    run, settings = configspec.load(path, SETTINGS, RUN_SETTINGS)
    if len(settings['FOOT_OFFSET_M']) != 3 or not np.isfinite(settings['FOOT_OFFSET_M']).all():
        raise ValueError('omc.foot_offset_m must contain three finite metre coordinates')
    if settings['OMC_CENTRAL_DIFFS'] != 2:
        raise ValueError('WHIP acceleration requires omc.central_differences: 2')
    if not np.isfinite(settings['DROPOUT_MARGIN_S']) or settings['DROPOUT_MARGIN_S'] < 0:
        raise ValueError('omc.dropout_margin_s must be finite and nonnegative')
    settings.update(FOOT_CHANNELS=['acc', 'angvel'], XSENS_SITES=[], NEWTON_REFS=['hips'])
    return run, settings


def apply_settings(settings):
    globals().update(settings)
    configuration = P.configure(settings)
    figures.apply_style(newton_labels={'hips': 'Hips joint'})
    return configuration
