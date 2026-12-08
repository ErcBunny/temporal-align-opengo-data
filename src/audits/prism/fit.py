"""The audit of one PRISM take: each pair's breakpoint search and correction (audit_core.fitting), its metrics and
checks."""

import numpy as np

from audit_core import fitting, pipeline, sigproc, params as P

from .data import check_fps
from .signals import extract_signals, pair_signals


def fit_pair(ins, omc, fps, rates, sl, *, prepared=None):
    """One pair's breakpoint search (tests, breakpoints, shifts) and its correction (corr) over ``rates``.
    Boundaries next to an unidentified segment and those splitting only a rate drift are dropped
    (identifiability_gate(), merge_drift(); the latter uses the NCC over both candidates' common valid
    frames within ``sl``); those left are kept only if they remove enough of the misfit
    (misfit_check(): ``check``). Cross-foot re-acceptance runs after both feet are selected (audit())."""
    decision_use = np.zeros(len(ins), bool)
    decision_use[sl] = True
    options = {} if prepared is None else dict(use=prepared['valid'], ref_use=prepared['ref_valid'])
    return pipeline.fit_pair(ins, omc, fps, decision_use, rates=rates,
        prepared_reference=None if prepared is None else prepared['prepared_reference'],
        motion=None if prepared is None else prepared['motion'], **options)


def audit(data):
    """The signals of one take and, per pair in fitting.pairs(), its breakpoint search and correction
    (fit_pair()), and the corrected series with the NCC and residual RMS as released /
    corrected; plus the Newton check's corrected force sum and, per reference, its NCC as released /
    corrected.

    No sensor series is resampled for the metrics: each sensor sample keeps its value and gets its
    corrected time (tau), and the smooth reference is interpolated there (ref_at); decision NCC and RMS
    compare the two over the filter-edge-protected scored frames. Public metrics below use metrics.update_report()
    and its common original-observation support. The forces of the two feet must share frames to be summed: each is
    low-passed (NCC_LP_HZ, the Newton NCC's own low-pass) on its own frames first, then interpolated
    onto the OMC frames (force_lp: for the NCC, and drawn). The NCC peak margin, too, keeps the
    sensor samples at their corrected times and interpolates the reference. After both feet are selected,
    a rejected candidate beside the other foot's unpaired confirmed breakpoint is re-accepted
    (pipeline.reaccept_groups()); the correction and every metric are then recomputed."""
    fps = data['info']['data_info']['fps']
    fps_check = check_fps(data)
    sig = extract_signals(data)
    sl = sigproc.scored(len(sig['force_sum']), fps)
    res = {}
    context, selections = {}, {}
    for name in fitting.pairs():
        _, ins, omc = pair_signals(sig, name)
        prepared = sig.get(f'{name}_pair')
        selections[name] = fit_pair(ins, omc, fps, fitting.rates_of(name), sl, prepared=prepared)
        use0 = np.zeros(len(ins), bool)
        use0[sl] = True
        context[name] = dict(ins=ins, omc=omc, prepared=prepared, use0=use0)
    selections = pipeline.reaccept_groups(selections, groups=[tuple(sigproc.FEET)],
                                          window_s=P.REACCEPT_WINDOW_S)
    for name in fitting.pairs():
        selected, ctx = selections[name], context[name]
        ins, omc, prepared, use0 = ctx['ins'], ctx['omc'], ctx['prepared'], ctx['use0']
        _, _, tau, _, use = selected.best
        res[name] = pipeline.pair_result(selected, ins, omc, fps, use0,
            prepared_reference=None if prepared is None else prepared['prepared_reference'],
            normalization=None if prepared is None else prepared['normalization'])
        if name in sigproc.FEET:
            if prepared is None:
                res[name]['ncc_channels'] = sigproc.channel_nccs(
                    {c: sig[f'{name}_insole_{c}_matched'] for c in sigproc.FOOT_CHANNEL_NAMES},
                    {c: sig[f'{name}_smpl_{c}'] for c in sigproc.FOOT_CHANNEL_NAMES}, tau, fps, use0, use)
            else:
                res[name]['ncc_channels'] = sigproc.channel_nccs(
                    {c: sig[f'{name}_insole_{c}_matched'] for c in prepared['raw_references']},
                    prepared['raw_references'], tau, fps, use0, use)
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
