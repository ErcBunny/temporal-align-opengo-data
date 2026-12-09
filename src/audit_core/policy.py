"""Common numerical defaults and construction-dependent preprocessing.

Dataset configuration remains explicit and configurable. Release metadata records
effective values, including custom overrides; default-config tests guard drift.
"""

import numpy as np

POSITION_DERIVATIVE_ORDER = 2
NATIVE_REFERENCE_FPS = dict(hgom=100., humaps=120., kedl=128., prism=100.,
    underpressure=240., wgpd=100., step2motion=25., whip=30.,
    # the author-synchronized ForceShoe grid: the native 120 Hz MVN is resampled to 100 Hz
    castellaz=100.)
REFERENCE_AUDITS = ('hgom', 'humaps', 'kedl', 'prism', 'underpressure', 'wgpd', 'step2motion', 'whip',
                    'castellaz')
LOW_RATE_MAX_FPS = 30.
FILTER_ORDER = 4
EDGE_S = .2
HAMPEL_HALF_WINDOW_S = .04
HAMPEL_SIGMAS = 4.
POSE_MARGIN_S = .3
MAX_SHIFT_S = .5
LOCAL_SUPPORT_FRACTION = .75
MEDIAN_WINDOW_S = .25
RATE_GRID = dict(min=-10000, max=10000, coarse_step=100, fine_step=5)
OFFSET_GRID = dict(min=-50, max=50, coarse_step=4, fine_step=.5)

# Exceptions describe physical/source roles, not permission to grandfather values.
EXCEPTIONS = {
    'hgom': [dict(parameter='omc.foot_min_triangle_sine', value=.05,
        reason='HEE/AJC/TOE marker frame; different conditioning from the KEDL LM/1MT/5MT frame.')],
    'kedl': [dict(parameter='omc.foot_min_triangle_sine', value=.15,
        reason='LM/1MT/5MT marker frame; different conditioning from the HGOM HEE/AJC/TOE frame.'),
        dict(parameter='xsens.dropout_margin_s', value=.05,
        reason='Sensor quaternion dropouts; distinct from position-derived optical pose protection.')],
    'wgpd': [dict(parameter='breakpoints.max_shift_s', value=2.,
        reason='Some released takes contain shifts beyond the common range.'),
        dict(parameter='walkway_xsens.max_shift_s', value=.4,
        reason='TTL/stride-limited walkway validation; separate from the foot correction search.'),
        dict(parameter='walkway_xsens.rate_ppm', value=dict(min=-2000, max=2000, coarse_step=200, fine_step=20),
        reason='TTL/stride-limited walkway validation has its own clock and search grid; it does not select the foot map.')],
    'castellaz': [
        dict(parameter='omc.lowpass_hz', value=5.,
        reason='The reference is the author-synchronized MVN inertial model, not optical marker kinematics; '
               'the residual timing comparison keeps the same 5 Hz band as the force validation.'),
        dict(parameter='omc.glitch_window_s', value=.08,
        reason='MVN model position steps at the author-synchronized 100 Hz grid; a wider Hampel window removes '
               'model tracking jumps while staying short against gait dynamics.'),
        dict(parameter='signals.ncc_lowpass_hz', value=5.,
        reason='Force checks compare against an inertial-model CoM and shoe-local Fz; the diagnostic avoids '
               'claiming force harmonics above the 5 Hz band shared with the reference derivatives.'),
        dict(parameter='correction.rate_ppm', value=dict(min=-2000, max=2000, coarse_step=100, fine_step=5),
        reason='The author synchronization already removes the inter-system drift; the residual map searches '
               'only sub-frame clock error, so the ±10000 ppm common grid could admit spurious peaks.'),
    ],
}


def analysis_cutoff_hz(native_reference_fps):
    """5 Hz at <=30 Hz native reference rates; 7 Hz otherwise."""
    if not np.isfinite(native_reference_fps) or native_reference_fps <= 10:
        raise ValueError('Native reference rate must exceed twice the analysis cutoff')
    return 5. if native_reference_fps <= LOW_RATE_MAX_FPS else 7.


def filter_signal(x, fps, *, cutoff_hz, order=FILTER_ORDER, passes=1, reference_fps=None, kernel=False):
    """Vector filtering before norms; optional empirical derivative matching.

    Each pass is one zero-phase Butterworth filtfilt. The three-point kernel is
    an empirical smoothing approximation, not an exact derivative transfer.
    Its spacing follows the native reference grid, even on a different sensor grid.
    """
    from .sigproc import lowpass, interp
    y = x
    for _ in range(passes):
        y = lowpass(y, fps, cutoff_hz, order)
    if kernel:
        rfps = fps if reference_fps is None else reference_fps
        for _ in range(passes):
            if rfps == fps:
                y = np.concatenate([y[:1], (y[:-2] + 4*y[1:-1] + y[2:])/6, y[-1:]])
            else:
                t = np.arange(len(y))/fps
                y = (interp(t-1/rfps, t, y) + 4*y + interp(t+1/rfps, t, y))/6
    return y


def pose_support(valid, fps, margin_s=POSE_MARGIN_S):
    """Dilate missing native poses; never extrapolate recording endpoints."""
    from scipy.ndimage import maximum_filter1d
    if not valid.any():
        return np.zeros(len(valid), bool)
    margin = int(np.ceil(margin_s*fps))
    supported = ~maximum_filter1d(~valid, size=2*margin+1, mode='constant', cval=0)
    first, last = np.flatnonzero(valid)[[0, -1]]
    return supported & (np.arange(len(valid)) >= first) & (np.arange(len(valid)) <= last)


def describe(settings):
    """Portable stage roles and effective settings for a generated release."""
    from .lr_refine import refinement_spec
    name = settings.get('audit')
    sections = ('methods', 'smoothing', 'omc', 'xsens', 'physilog', 'signals', 'newton', 'ncc_delta',
                'breakpoints', 'correction', 'reporting')
    effective = {k: settings[k] for k in sections if k in settings}
    method = settings.get('methods', {})
    section = method if name == 'wgpd' else settings.get('xsens', {}) if name == 'underpressure' else (
        settings.get('smoothing', {}) if name == 'hgom' else settings.get('omc', {}))
    cutoff = section.get('fit_lowpass_hz' if name == 'wgpd' else 'lowpass_hz')
    order = section.get('fit_lowpass_order' if name == 'wgpd' else 'lowpass_order')
    enabled = cutoff is not None and cutoff > 0 and method.get('match_omc', method.get('match_reference', True))
    differences = section.get('central_differences', 2)
    def stage(label, role, derived):
        counts = dict(acc=differences if derived else 1, angvel=1)
        return dict(stage=label, reference=role, analysis_cutoff_hz=cutoff, order=order,
            sensor_passes=counts if enabled else dict(acc=0, angvel=0),
            reference_passes=counts if derived or enabled else dict(acc=0, angvel=0),
            sensor_kernel=bool(derived and enabled))
    roles = ([stage('insole_to_physilog', 'measured_inertial', False),
              dict(stage='master_to_qtm', reference='position_derived_optical_and_rod_impacts',
                  estimator='HGOM anchor-specific Physilog/master/QTM affine estimate',
                  analysis_cutoff_hz=cutoff, order=order, position_derivatives=differences,
                  filter_scope="Foot-cluster IMU comparisons; rod-impact anchors retain their own processing.",
                  reference_passes=dict(acc=differences, angvel=1),
                  sensor_passes=dict(acc=differences, angvel=1) if enabled else dict(acc=0, angvel=0), sensor_kernel=bool(enabled))] if name == 'hgom' else
             [stage('foot_alignment', 'measured_inertial' if name == 'wgpd' else
                   'position_derived_inertial' if name in ('underpressure', 'castellaz') else
                   'position_derived_optical_or_bvh',
                   name != 'wgpd')] if name in REFERENCE_AUDITS else [])
    if name in ('humaps', 'prism'):
        roles.append(stage('site_alignment', 'position_derived_optical', True))
    if name == 'wgpd':
        roles.append(dict(stage='walkway_validation', reference='insole_force', purpose='validation',
            analysis_cutoff_hz=settings['signals']['ncc_lowpass_hz'],
            order=settings['signals']['ncc_lowpass_order'], sensor_passes=1, reference_passes=1,
            sensor_kernel=False, search=settings['walkway_xsens']))
    if name == 'kedl':
        roles.append(dict(stage='xsens_suit', reference='optical_marker_cluster_orientation',
            estimator='site angular-speed diagnostics and shared suit clock aggregation',
            channels=['angvel'], analysis_cutoff_hz=cutoff, order=order))
    native_fps = NATIVE_REFERENCE_FPS.get(name)
    optical = settings.get('omc', {})
    half = max(2, round(optical.get('glitch_window_s', HAMPEL_HALF_WINDOW_S)*native_fps)) if native_fps else None
    diagnostic = settings.get('newton', {}) if name == 'hgom' else settings.get('signals', {})
    diagnostic_cutoff = diagnostic.get('lowpass_hz' if name == 'hgom' else 'ncc_lowpass_hz')
    extra = []
    if name == 'prism':
        extra.append(dict(stage='site_alignment', reason='Published site acceleration is already in world coordinates; no second orientation rotation.'))
    if name == 'humaps':
        extra.append(dict(stage='source_quality', reason='Zero-coded QTM joint loss and gross position jumps are rejected before derivative Hampel. The loader uses a coordinate-median trajectory baseline with absolute metre thresholds; this is a source-quality mask, not the derivative filter.',
            settings={k: v for k, v in optical.items() if k.startswith('glitch') or k.startswith('jump')}))
    if name == 'underpressure':
        extra.append(dict(stage='position_derivative', reason='Inertial reconstruction has no optical marker swaps; no marker Hampel is applied. Position to acceleration uses exactly two derivatives.'))
    if name == 'castellaz':
        extra.append(dict(stage='force_shoe_timing', reason='The posterior ForceShoe IMU is fitted independently to MVN; the anterior sensor contributes only to the force sum.'))
    return dict(analysis_bandwidth='Default policy: 5 Hz if native reference fps <= 30; 7 Hz otherwise; order 4.',
        acceleration_frames='Raw body-frame measured IMU acceleration shares the selected world/body policy. '
            'Already-world and position-derived vectors retain their frames; angular speed uses body components.',
        effective_settings=effective, reference_roles=roles, exceptions=EXCEPTIONS.get(name, []),
        stage_differences=extra,
        derivative_order=POSITION_DERIVATIVE_ORDER if name in REFERENCE_AUDITS and name != 'wgpd' else None,
        hampel=dict(mode=optical.get('vector_hampel'), configured_half_window_s=optical.get('glitch_window_s'),
            minimum_half_window_frames=2, native_fps=native_fps, half_window_frames=half,
            effective_half_window_s=half/native_fps if half is not None else None) if optical else None,
        diagnostic_filter=dict(cutoff_hz=diagnostic_cutoff,
            order=diagnostic.get('lowpass_order' if name == 'hgom' else 'ncc_lowpass_order'),
            purpose='Force/Newton/treadmill/walkway waveform validation only; does not select the foot map.',
            default_policy='5 Hz at <=30 Hz native reference; 10 Hz otherwise. Higher force harmonics are retained independently of the IMU fitting bandwidth.'),
        ncc_delta=dict(status='available' if 'ncc_delta' in settings else 'not available',
            settings=settings.get('ncc_delta')),
        comparison_minimum='max(2, ceil(breakpoints.min_common_s * sensor_fps)) original sensor frames',
        custom_configuration='Effective settings above take precedence over common defaults.',
        learned_refinement={k: settings.get(name, {}).get(k) for k in refinement_spec()} if name not in REFERENCE_AUDITS else None,
        learned_short_sweep=settings.get(name, {}).get('short_sweep'))


def _expected(name, parameter, default):
    """The audit's declared value for a checked parameter (EXCEPTIONS), else the shared default."""
    for entry in EXCEPTIONS.get(name, []):
        if entry['parameter'] == parameter and 'value' in entry:
            return entry['value']
    return default


def validate_defaults(settings, native_reference_fps=None):
    """Check shipped defaults, without restricting intentionally custom configs."""
    name = settings['audit']
    for entry in EXCEPTIONS.get(name, []):
        if 'value' in entry:
            value = settings
            for key in entry['parameter'].split('.'):
                value = value[key]
            assert value == entry['value'], (name, entry['parameter'])
    if name not in REFERENCE_AUDITS:
        if name in ('imbalansense', 'gaitvibe', 'wipperman'):
            from .lr_refine import DEFAULTS
            assert {k: settings[name][k] for k in DEFAULTS} == DEFAULTS
            assert settings[name]['short_sweep'] == dict(enabled=True, span_ms=400)
        return
    diagnostic = settings['newton'] if name == 'hgom' else settings['signals']
    diagnostic_section = 'newton' if name == 'hgom' else 'signals'
    diagnostic_key = 'lowpass_hz' if name == 'hgom' else 'ncc_lowpass_hz'
    assert diagnostic[diagnostic_key] == _expected(
        name, f'{diagnostic_section}.{diagnostic_key}',
        5. if native_reference_fps <= 30 else 10.)
    assert diagnostic['lowpass_order' if name == 'hgom' else 'ncc_lowpass_order'] == FILTER_ORDER
    cut = analysis_cutoff_hz(native_reference_fps)
    section, key = ('methods', 'fit_lowpass_hz') if name == 'wgpd' else (
        ('xsens', 'lowpass_hz') if name == 'underpressure' else
        ('smoothing', 'lowpass_hz') if name == 'hgom' else ('omc', 'lowpass_hz'))
    assert settings[section][key] == _expected(name, f'{section}.{key}', cut), (name, section, key)
    order_key = 'fit_lowpass_order' if name == 'wgpd' else 'lowpass_order'
    assert settings[section][order_key] == FILTER_ORDER
    assert settings['reporting']['edge_guard_s'] == EDGE_S
    assert settings['breakpoints']['edge_s'] == EDGE_S
    assert settings['breakpoints']['max_shift_s'] == _expected(name, 'breakpoints.max_shift_s', MAX_SHIFT_S)
    assert settings['breakpoints']['local_support_fraction'] == _expected(
        name, 'breakpoints.local_support_fraction', LOCAL_SUPPORT_FRACTION)
    assert settings['breakpoints']['reaccept_window_s'] == 1.
    assert settings['breakpoints']['median_window_s'] == MEDIAN_WINDOW_S
    assert settings['correction']['rate_ppm'] == _expected(name, 'correction.rate_ppm', RATE_GRID)
    assert settings['correction'].get('site_rate_ppm', RATE_GRID) == RATE_GRID
    assert settings['correction']['offset_ms'] == OFFSET_GRID
    if name not in ('wgpd', 'underpressure'):
        omc = settings['omc']
        assert omc['glitch_window_s'] == _expected(name, 'omc.glitch_window_s', HAMPEL_HALF_WINDOW_S)
        assert omc['glitch_sigmas'] == HAMPEL_SIGMAS
        assert omc['vector_hampel'] == 'rotation_invariant'
        if 'dropout_margin_s' in omc:
            assert omc['dropout_margin_s'] == POSE_MARGIN_S
