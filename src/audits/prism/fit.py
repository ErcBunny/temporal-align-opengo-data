"""The audit of one PRISM take: each pair's breakpoint search and correction (audit_core.fitting), its metrics and
checks."""

import numpy as np

from audit_core import fitting, sigproc

from .data import check_fps
from .signals import extract_signals, pair_signals


def fit_pair(ins, omc, fps, rates, sl):
    """One pair's breakpoint search (tests, breakpoints, shifts) and its correction (corr) over ``rates``,
    the breakpoints that are a change of rate only merged (merge_drift(), the NCC over the scored frames
    ``sl``) and those left kept only if they remove enough of the misfit (misfit_check(): ``check``)."""
    def fit(breakpoints, shifts):
        corr = fitting.correct(ins, omc, breakpoints, shifts, fps, rates=rates)
        ref_at = sigproc.at_times(omc, fitting.corrected_times(len(ins), fps, corr), fps)[sl]
        use = np.isfinite(ref_at).all(axis=1)
        return corr, sigproc.ncc0(ins[sl][use], ref_at[use])

    tests, breakpoints, shifts = fitting.find_breakpoints(ins, omc, fps)
    breakpoints, shifts, best = fitting.merge_drift(tests, breakpoints, shifts, fit)
    breakpoints, shifts, (corr, _), check = fitting.misfit_check(tests, breakpoints, shifts, best, fit)
    return dict(tests=tests, breakpoints=breakpoints, shifts=shifts, corr=corr, check=check)


def audit(data):
    """The signals of one take and, per pair in fitting.pairs(), its breakpoint search and correction
    (fit_pair()), and the corrected series with the NCC and residual RMS as released /
    corrected; plus the Newton check's corrected force sum and, per reference, its NCC as released /
    corrected.

    No sensor series is resampled for the metrics: each sensor sample keeps its value and gets its
    corrected time (tau), and the smooth reference is interpolated there (ref_at); NCC and RMS compare
    legacy decisions compare the two over the scored frames. Public metrics below use metrics.update_report()
    and its common original-observation support. The forces of the two feet must share frames to be summed: each is
    low-passed (NCC_LP_HZ, the Newton NCC's own low-pass) on its own frames first, then interpolated
    onto the OMC frames (force_lp: for the NCC, and drawn). The NCC peak margin, too, keeps the
    sensor samples at their corrected times and interpolates the reference."""
    fps = data['info']['data_info']['fps']
    fps_check = check_fps(data)
    sig = extract_signals(data)
    sl = sigproc.scored(len(sig['force_sum']), fps)
    res = {}
    for name in fitting.pairs():
        _, ins, omc = pair_signals(sig, name)
        pair = fit_pair(ins, omc, fps, fitting.rates_of(name), sl)
        tests, breakpoints, corr = pair['tests'], pair['breakpoints'], pair['corr']
        tau = fitting.corrected_times(len(ins), fps, corr)
        ref_at = sigproc.at_times(omc, tau, fps)
        use = np.zeros(len(ins), bool)
        use[sl] = True
        use &= np.isfinite(ref_at).all(axis=1)
        res[name] = dict(corr, tests=tests, breakpoints=breakpoints, tau=tau, ref_at=ref_at,
                         ncc=(sigproc.ncc0(ins[sl], omc[sl]), sigproc.ncc0(ins[use], ref_at[use])),
                         rms=(sigproc.rms(ins[sl], omc[sl]), sigproc.rms(ins[use], ref_at[use])),
                         margin=fitting.peak_margin(ins, omc, corr, fps),
                         check=fitting.residual_breakpoints(ins, ref_at, use, fps,
                                                            lambda v: np.interp(v, np.arange(len(ins)) / fps, tau)))
        if name in sigproc.FEET:
            use0 = np.zeros(len(ins), bool)
            use0[sl] = True
            res[name]['ncc_channels'] = sigproc.channel_nccs(
                {c: sig[f'{name}_insole_{c}_matched'] for c in sigproc.FOOT_CHANNEL_NAMES},
                {c: sig[f'{name}_smpl_{c}'] for c in sigproc.FOOT_CHANNEL_NAMES}, tau, fps, use0, use)
    force_lp = sum(fitting.warp(sigproc.lowpass(sig[f'{foot}_force'], fps), fps, res[foot]) for foot in sigproc.FEET)
    force_sum_lp = sigproc.lowpass(sig['force_sum'], fps)
    ncc, refs_lp = {}, {}
    for name, y in sig['newton_refs'].items():
        ref = refs_lp[name] = sigproc.lowpass(y, fps)
        ncc[name] = (sigproc.ncc0(force_sum_lp[sl], ref[sl]), sigproc.ncc0(force_lp[sl], ref[sl]))
    raw_corrected = sum(fitting.warp(sig[f'{foot}_force'], fps, res[foot]) for foot in sigproc.FEET)
    res['Newton'] = dict(force_lp=force_lp, raw_corrected=raw_corrected, ncc=ncc,
                         force_released_lp=force_sum_lp, refs_lp=refs_lp)
    res['fps_check'] = fps_check
    from .metrics import update_report
    update_report(data, sig, res)
    return sig, res
