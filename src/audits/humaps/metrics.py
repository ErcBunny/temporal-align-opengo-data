"""HUMAPS report support, independent of duplicate ownership and fit selection."""

import numpy as np

from audit_core import fitting, reporting as R, sigproc, params as P
from . import settings as S
from .signals import sensor_fps, warp_to, reference_joints
from .settings import JOINT_NAMES


def update_report(data, sig, res):
    for name in fitting.pairs():
        fps = sensor_fps(data, name)
        r = res[name]
        observed = (R.imu_observations(data['insoles']['feet'][name]['acc'],
                    data['insoles']['feet'][name]['gyr'], sig[f'{name}_data'])
                    if name in sigproc.FEET else None)
        sensor_valid = (np.logical_and.reduce([observed[c] for c in P.FOOT_CHANNELS]) if observed is not None
                        else np.isfinite(data['imu']['acc'][name]).all(axis=1))
        raw = sig[f'{name}_fit_ref']
        ref = sigproc.bridge_gaps(raw)
        fps_o = sig['fps']['omc']
        native = sig[f'{name}_omc_valid'].copy()
        edge = int(round(S.EDGE_S * fps_o))
        native[:edge] = False
        native[len(native) - edge:] = False
        ref_use = np.isfinite(raw).all(axis=1) & sigproc.valid_on_grid(native, sig['t_omc'], np.arange(len(ref)) / fps)
        lost = data['skeleton']['lost'][:, [JOINT_NAMES.index(j) for j in reference_joints(name)]].any(axis=1)
        trusted = R.guarded(~lost, fps_o) & sig[f'{name}_omc_valid']
        rv = sigproc.valid_on_grid(trusted, sig['t_omc'], np.arange(len(ref)) / fps)
        metric = R.on_sensor_grid(sig[f'{name}_fit'], ref, r['tau'], fps,
            sensor_valid=sensor_valid, reference_support=rv, ref_use=ref_use,
            after_reference=r['ref_at'], name=name)
        channels = None
        if name in sigproc.FEET:
            channels = {}
            for c, key in [('acc', 'ref_at0'), ('angvel', 'angvel_ref_at0')]:
                a, b = sig[f'{name}_{c}_matched'], sig[f'{name}_{key}']
                channels[c] = R.on_sensor_grid(sigproc.bridge_gaps(a), sigproc.bridge_gaps(b), r['tau'], fps,
                    sensor_valid=observed[c], reference_support=np.isfinite(b) & rv,
                    ref_use=ref_use, name=c, residual=False,
                    after_reference=(sig[f'{name}_pair']['raw_references'][c].at(r['tau'])
                                     if f'{name}_pair' in sig else None))
        res[name] = R.with_reporting(r, metric, channels)
    nw = res['Newton']
    nw['decision_metrics'] = {'ncc': dict(nw['ncc'])}
    nw['reporting'] = {}
    grid, fps = sig['t_omc'], sig['fps']['omc']
    bv, av = np.ones((2, len(grid)), bool)
    for foot in sigproc.FEET:
        valid = R.guarded(np.isfinite(sig[f'{foot}_force']) & sig[f'{foot}_data'], data['fps']['insole'])
        bv &= sigproc.valid_on_grid(valid, sig[f'{foot}_t'], grid)
        av &= warp_to(valid.astype(float), data['fps']['insole'], res[foot], grid) > 1 - 1e-9
    for name, ref in sig['newton_refs'].items():
        rv = R.guarded(np.isfinite(ref), fps) & sig['newton_valid'][name]
        m = R.validation(nw['force_released'], nw['force_lp'], sigproc.lowpass(ref, fps), fps,
                         name=name, before_valid=bv, after_valid=av, reference_valid=rv)
        nw['reporting'][name] = m
        nw['ncc'][name] = R.values(m)
