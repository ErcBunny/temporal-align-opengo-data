"""PRISM reporting, using unchanged full processed arrays and fixed time maps."""

import numpy as np

from audit_core import fitting, reporting as R, sigproc, params as P
from .signals import pair_signals


def update_report(data, sig, res):
    fps = data['info']['data_info']['fps']
    for name in fitting.pairs():
        _, ins, ref = pair_signals(sig, name)
        r = res[name]
        raw = data['imu'][name]
        sv = np.isfinite(raw['acc_local_raw' if name in sigproc.FEET else 'acc_world_raw']).all(axis=1)
        if name in sigproc.FEET:
            observed = R.imu_observations(raw['acc_local_raw'], raw['gyr_local_raw'])
            sv = np.logical_and.reduce([observed[c] for c in P.FOOT_CHANNELS])
        metric = R.on_sensor_grid(ins, ref, r['tau'], fps, sensor_valid=sv, name=name, after_reference=r['ref_at'])
        channels = None
        if name in sigproc.FEET:
            channels = {}
            for c, key in [('acc', 'acc_local_raw'), ('angvel', 'gyr_local_raw')]:
                channels[c] = R.on_sensor_grid(sig[f'{name}_insole_{c}_matched'], sig[f'{name}_smpl_{c}'],
                    r['tau'], fps, sensor_valid=observed[c], name=c, residual=False,
                    after_reference=sig[f'{name}_pair']['raw_references'][c].at(r['tau'])
                        if f'{name}_pair' in sig else None)
        res[name] = R.with_reporting(r, metric, channels)
    nw = res['Newton']
    nw['decision_metrics'] = {'ncc': dict(nw['ncc'])}
    nw['reporting'] = {}
    # Filter values are unchanged; original force support follows each foot's map.
    before = nw['force_released_lp']
    bv, av = np.ones((2, len(before)), bool)
    for foot in sigproc.FEET:
        valid = R.guarded(np.isfinite(sig[f'{foot}_force']), fps)
        bv &= valid
        av &= fitting.warp(valid.astype(float), fps, res[foot]) > 1 - 1e-9
    for name, ref in sig['newton_refs'].items():
        metric = R.validation(before, nw['force_lp'], nw['refs_lp'][name], fps,
                              name=name, before_valid=bv, after_valid=av)
        nw['reporting'][name] = metric
        nw['ncc'][name] = R.values(metric)
