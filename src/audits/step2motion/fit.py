"""Existing shared per-foot breakpoint/correction pipeline and independent Newton check."""

import numpy as np

from audit_core import fitting, sigproc, reporting as R
from . import settings as S
from .signals import extract_signals, finite_filter


def fit_pair(s, fps):
    """Keep measured sensor values and interpolate the smooth reference at corrected times."""
    ins, ref = s['fitted'], s['fit_ref']
    n = len(ins)
    scored = np.zeros(n, bool)
    scored[sigproc.scored(n, fps)] = True
    scored &= s['valid']
    use0 = scored & s['ref_valid']

    def fit(breakpoints, shifts):
        corr = fitting.correct(ins, ref, breakpoints, shifts, fps, use=s['valid'], ref_use=s['ref_valid'])
        tau = fitting.corrected_times(n, fps, corr)
        ref_at = sigproc.at_times(ref, tau, fps, ref_use=s['ref_valid'])
        use = scored & np.isfinite(ref_at).all(axis=1)
        return corr, sigproc.ncc0(ins[use], ref_at[use]), tau, ref_at, use

    tests, breakpoints, shifts = fitting.find_breakpoints(ins, ref, fps, use=s['valid'], ref_use=s['ref_valid'])
    breakpoints, shifts, best = fitting.merge_drift(tests, breakpoints, shifts, fit)
    breakpoints, _, (corr, _, tau, ref_at, use), _ = fitting.misfit_check(tests, breakpoints, shifts, best, fit)
    result = dict(corr, tests=tests, breakpoints=breakpoints, tau=tau, ref_at=ref_at,
                ncc=(sigproc.ncc0(ins[use0], ref[use0]), sigproc.ncc0(ins[use], ref_at[use])),
                rms=(sigproc.rms(ins[use0], ref[use0]), sigproc.rms(ins[use], ref_at[use])),
                margin=fitting.peak_margin(ins, ref, corr, fps, use=scored, ref_use=s['ref_valid']),
                ncc_channels=sigproc.channel_nccs(s['aligned'], s['reference'], tau, fps, use0, use,
                                                 ref_use=s['ref_valid']),
                check=fitting.residual_breakpoints(ins, ref_at, use, fps,
                      lambda v: np.interp(v, np.arange(n) / fps, tau)))
    from .metrics import foot_report
    return foot_report(s, result, fps)


def newton_check(data, sig, res):
    """Both force sums scored on identical finite native BVH frames; no fitting.

    The single display scale takes nominal mean force to mean g+a_y. It is not
    measured body mass and is never used to select an IMU correction.
    """
    fps, rfps = data['fps'], data['reference_fps']
    grid = sig['t_reference']
    nominal = dict(segs=[(0, data['info']['n_frames'])], offsets=[0.], centres=[0.], rates=[0.])
    raw_before, raw_after, before, after = np.zeros((4, len(grid)))
    report_before, report_after = np.zeros((2, len(grid)))
    for foot in sigproc.FEET:
        force = sig[foot]['force']
        lp, report_lp = finite_filter(force, fps, return_values=True)
        raw_before += fitting.warp(force, fps, nominal, grid=grid)
        raw_after += fitting.warp(force, fps, res[foot], grid=grid)
        before += fitting.warp(lp, fps, nominal, grid=grid)
        after += fitting.warp(lp, fps, res[foot], grid=grid)
        report_before += fitting.warp(report_lp, fps, nominal, grid=grid)
        report_after += fitting.warp(report_lp, fps, res[foot], grid=grid)
    ref = sig['newton_reference_lp']
    keep = np.zeros(len(grid), bool)
    keep[sigproc.scored(len(grid), rfps)] = True
    keep &= np.isfinite(before) & np.isfinite(after) & np.isfinite(ref)
    decision_ncc = sigproc.ncc0(before[keep], ref[keep]), sigproc.ncc0(after[keep], ref[keep])
    bv, av = np.ones((2, len(grid)), bool)
    for foot in sigproc.FEET:
        valid = R.guarded(np.isfinite(sig[foot]['force']), fps).astype(float)
        bv &= fitting.warp(valid, fps, nominal, grid=grid) > 1 - 1e-9
        av &= fitting.warp(valid, fps, res[foot], grid=grid) > 1 - 1e-9
    metric = R.validation(report_before, report_after, sig['newton_reference_lp_report'],
                          rfps, name='hips', before_kind='nominal_sync',
                          before_valid=bv, after_valid=av, clock='native BVH', origin_s=float(grid[0]),
                          reference_valid=R.guarded(np.isfinite(sig['newton_reference']), rfps))
    ncc = R.values(metric)
    scale = float(np.mean(ref[keep]) / np.mean(before[keep])) if keep.any() and np.mean(before[keep]) > 0 else np.nan
    return dict(ncc={'hips': ncc}, raw_released=raw_before * scale, raw_corrected=raw_after * scale,
                force_released=before * scale, force_lp=after * scale,
                support_frames=metric['support_frames'], display_force_scale=scale,
                decision_metrics={'ncc': {'hips': decision_ncc}}, reporting={'hips': metric})


def audit(data):
    sig = extract_signals(data)
    res = {foot: fit_pair(sig[foot], data['fps']) for foot in sigproc.FEET}
    res['Newton'] = newton_check(data, sig, res)
    return sig, res
