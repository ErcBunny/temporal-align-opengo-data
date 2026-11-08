"""WearGait reports preserve walkway fitting, attribution and decision flags."""

import numpy as np
from audit_core import fitting, reporting as R, sigproc
from .settings import FEET, FPS, WALKWAY
from .signals import on_mat


def update_report(data, sig, res):
    for foot in FEET:
        s, r = sig[foot], res[foot]
        channels = {c: R.on_sensor_grid(sigproc.bridge_gaps(s[f'{c}_lp']),
            sigproc.bridge_gaps(s[f'x{c}_lp']), r['tau'], FPS,
            sensor_valid=s['data'] & np.isfinite(s[f'{c}_lp']),
            reference_support=R.guarded(np.isfinite(data['feet'][foot]['xacc' if c == 'acc' else 'xgyr']).all(axis=1), FPS) & s['xsens_ok'],
            ref_use=s['xsens_ok'], name=c, residual=False) for c in sigproc.FOOT_CHANNEL_NAMES}
        m = R.on_sensor_grid(s['fit'], s['fit_ref'], r['tau'], FPS,
            sensor_valid=s['data'], reference_support=R.guarded(
                np.isfinite(data['feet'][foot]['xacc']).all(axis=1)
                & np.isfinite(data['feet'][foot]['xgyr']).all(axis=1), FPS) & s['xsens_ok'], ref_use=s['xsens_ok'],
            after_reference=r['ref_at'], name=foot)
        res[foot] = R.with_reporting(r, m, channels)
    force, checks = res['force'], res['checks']
    bv, av = {}, {}
    task = {}
    for foot in FEET:
        f = force[foot]
        valid = R.guarded(data['feet'][foot]['data'] & np.isfinite(data['feet'][foot]['force']), FPS)
        bv[foot] = valid
        av[foot] = fitting.warp(valid.astype(float), FPS, res[foot]) > 1 - 1e-9
        key = WALKWAY[foot]
        check = checks[key]
        if check is None:
            continue
        raw = data['feet'][foot]['walkway']
        task[foot] = on_mat(np.nan_to_num(raw))
        m = R.validation(f['lp'], f['lp_corrected'], check['lp'], FPS, name=key,
            before_valid=bv[foot], after_valid=av[foot], window=task[foot],
            reference_valid=R.guarded(np.isfinite(raw), FPS), clock='Xsens')
        checks[key] = R.with_reporting(check, m)
    lower = checks['lowerback']
    if lower is not None:
        m = R.validation(force['total']['lp'], force['total']['lp_corrected'], lower['lp'], FPS,
            name='lowerback', before_valid=np.logical_and.reduce(list(bv.values())),
            after_valid=np.logical_and.reduce(list(av.values())),
            reference_valid=R.guarded(data['lowerback_observed'], FPS) & np.isfinite(data['lowerback']), clock='Xsens')
        checks['lowerback'] = R.with_reporting(lower, m)
    wx = checks['walkway_xsens']
    if wx:
        window = np.logical_and.reduce([task[f] for f in wx['feet']])
        for key in ('xsens', 'released'):
            r = wx[key]
            if r is None:
                continue
            refkey = 'lp_corrected' if key == 'xsens' else 'lp'
            rv = np.logical_and.reduce([av[f] if key == 'xsens' else bv[f] for f in wx['feet']])
            sv = np.logical_and.reduce([R.guarded(np.isfinite(data['feet'][f]['walkway']), FPS)
                                       for f in wx['feet']])
            # Reuse the exact normalized arrays and fit selected by walkway_fit().
            tau = fitting.corrected_times(len(r['sen']), FPS, r)
            m = R.on_sensor_grid(r['sen'], r['ref'], tau, FPS, sensor_support=sv,
                reference_support=rv, ref_use=np.isfinite(np.column_stack([force[f][refkey] for f in wx['feet']])).all(axis=1),
                window=window, window_kind='walkway passes', name='walkway on ' + key,
                before_kind='released walkway placement against ' + key + ' insole forces',
                residual_units='standardized units', role='validation')
            wx[key] = R.with_reporting(r, m)
