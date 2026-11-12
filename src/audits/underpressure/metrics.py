"""Official/corrected reporting without changing segmentation decision scores."""

import copy
import numpy as np
from audit_core import reporting as R, sigproc, params as P


def foot_report(out, s, tx, fps, f0, ins, omc, ins_c, omc_c, tau_u, ref_at):
    if f0 > 0:
        raise ValueError('The extended insole grid must include native frame zero')
    n, start = len(ins), -f0
    sv = np.zeros(n, bool)
    source_observed = dict(acc=s['imu_data'] if P.INSOLE_ACC_SIGNAL != 'body' else s['acc_data'],
                           angvel=s['gyr_data'])
    observed = np.logical_and.reduce([source_observed[c] for c in P.FOOT_CHANNELS])
    sv[start:start + len(observed)] = R.guarded(observed, fps)
    window = np.zeros(n, bool)
    window[start:start + len(observed)] = True
    dt = s['t'][1] - s['t'][0]
    times = s['t'][0] + (f0 + np.arange(n)) * dt
    fx = 1 / (tx[1] - tx[0])
    native = R.guarded(np.ones(len(tx), bool), fx)
    rv = sigproc.valid_on_grid(native, tx, times)
    m = R.on_sensor_grid(ins, omc, tau_u, fps, sensor_support=sv, reference_support=rv,
                         after_reference=ref_at, before_kind='officially_aligned', window=window,
                         origin_s=f0 / fps, clock='insole')
    m['baseline_time_origin_s'] = float(times[0])
    m['baseline_step_s'] = float(dt)
    channels = {}
    for c in sigproc.FOOT_CHANNEL_NAMES:
        original = source_observed[c]
        cv = np.zeros(n, bool)
        cv[start:start + len(observed)] = R.guarded(original, fps)
        channels[c] = R.on_sensor_grid(ins_c[c], omc_c[c], tau_u, fps,
            sensor_support=cv, reference_support=rv, name=c, before_kind='officially_aligned',
            residual=False, window=window, origin_s=f0 / fps, clock='insole',
            after_reference=out['raw_references'][c].at(tau_u) if 'raw_references' in out else None)
        channels[c].update(baseline_time_origin_s=float(times[0]), baseline_step_s=float(dt))
    if 'decision_metrics' not in out:
        out['decision_metrics'] = copy.deepcopy(dict(
            ncc=(out['ncc']['official'], out['ncc_corr']), ncc_candidates=out['ncc'],
            **{k: out[k] for k in ('rms', 'margin', 'ncc_channels')}))
        if 'selection_comparisons' in out:
            out['decision_metrics']['selection_comparisons'] = copy.deepcopy(out['selection_comparisons'])
    out['reporting'] = dict(pair=m, channels=channels)
    out['ncc']['official'], out['ncc_corr'] = R.values(m)
    out['rms'] = R.values(m, 'rms')
    out['ncc_channels'] = {c: R.values(v) for c, v in channels.items()}


def newton_report(sig, cor):
    from .signals import newton_nccs, on_frames
    from .settings import FEET, NEWTON_REFS
    grid, fps = sig['t_xsens'], sig['fps_xsens']
    bv, av = np.ones((2, len(grid)), bool)
    for foot in FEET:
        s = sig[foot]
        valid = R.guarded(s['data'] & ~s['filled'], sig['fps_insole'])
        bv &= sigproc.valid_on_grid(valid, s['t'], grid)
        sg = s['seg']
        av &= on_frames(grid, sg['tau'], valid.astype(float), sg['segs']) > 1 - 1e-9
    if 'decision_metrics' not in cor:
        baseline = newton_nccs(sig, sig['force_sum_lp'])
        cor['decision_metrics'] = dict(ncc={r: (baseline[r], cor['newton_ncc'][r]) for r in NEWTON_REFS})
    cor['reporting'] = {}
    for ref in NEWTON_REFS:
        m = R.validation(sig['force_sum_lp'], cor['force_sum_lp'], sig['newton_refs_lp'][ref], fps,
            name=ref, before_kind='officially_aligned', before_valid=bv, after_valid=av, clock='Xsens')
        cor['reporting'][ref] = m
        cor['newton_ncc'][ref] = R.values(m)[1]
