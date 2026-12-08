"""The audit of one HUMAPS-4D take: each pair's breakpoint search and correction (audit_core.fitting), its metrics and
checks."""

import numpy as np

from audit_core import fitting, pipeline, sigproc, params as P

from . import settings as S
from .settings import FEET
from .signals import extract_signals, sensor_fps, warp_to


def audit(data):
    """The signals of one take and, per pair in fitting.pairs(), its breakpoint search and correction, and the
    corrected series with the NCC and residual RMS as released / corrected; plus the Newton check's
    force sums and, per reference, its NCC as released / corrected.

    No sensor series is resampled for the metrics: each sensor sample keeps its value and gets its
    corrected time (tau), and the smooth OMC reference is interpolated there (ref_at). A sample counts
    as released (``use0``) where the OMC is trusted at its own time (omc_valid(): within the recording,
    away from lost reference joints or unusable three-point foot poses; the insole sometimes
    runs past the skeleton) and as corrected (``use``) where it is at its corrected time; the reference
    is end-held and interpolated elsewhere only for the filters' sake. The Newton check compares the
    force sums as released and corrected over the same OMC frames: scored, trusted for the reference,
    and reached by both.
    ``feet_difference_ms``: the left minus the right insole's d(t), median over the frames both feet score.
    After both feet are selected, a rejected candidate beside the other foot's unpaired confirmed breakpoint
    is re-accepted (pipeline.reaccept_groups()); the result and every dependent check are then rebuilt."""
    sig = extract_signals(data)
    fps_o = sig['fps']['omc']
    res = {}
    context, selections = {}, {}
    for name in fitting.pairs():
        fps = sensor_fps(data, name)
        ins = sig[f'{name}_fit']
        ref_raw = sig[f'{name}_fit_ref']
        n = len(ins)
        prepared = sig.get(f'{name}_pair')
        sensor_valid = sig[f'{name}_data'] if prepared is None else prepared['valid']
        scored = np.zeros(n, bool)
        scored[sigproc.scored(n, fps)] = True
        scored &= sensor_valid
        use0 = scored & np.isfinite(ref_raw).all(axis=1) & sig[f'{name}_omc_ok']
        ref = sigproc.bridge_gaps(ref_raw)
        # Apply filter margins on the OMC recording's own clock, before reading
        # that independent reference-validity mask on this sensor's frame grid.
        ref_valid = sig[f'{name}_omc_valid'].copy()
        edge = int(round(S.EDGE_S * fps_o))
        ref_valid[:edge] = False
        ref_valid[len(ref_valid) - edge:] = False
        native_t = np.arange(len(ref_valid)) / fps_o
        ref_use = np.isfinite(ref_raw).all(axis=1) & sigproc.valid_on_grid(ref_valid, native_t, np.arange(n) / fps)
        use0 &= ref_use

        selections[name] = pipeline.fit_pair(ins, ref, fps, scored, rates=fitting.rates_of(name),
            use=sensor_valid, ref_use=ref_use,
            prepared_reference=None if prepared is None else prepared['prepared_reference'],
            motion=None if prepared is None else prepared['motion'],
            decision_valid=lambda tau, mask=ref_valid, times=native_t: sigproc.valid_on_grid(mask, times, tau))
        context[name] = dict(fps=fps, ins=ins, ref=ref, use0=use0, scored=scored,
                             ref_use=ref_use, prepared=prepared)
    selections = pipeline.reaccept_groups(selections, groups=[tuple(FEET)],
                                          window_s=P.REACCEPT_WINDOW_S)
    for name in fitting.pairs():
        selected, ctx = selections[name], context[name]
        fps, ins, ref = ctx['fps'], ctx['ins'], ctx['ref']
        use0, scored, ref_use, prepared = ctx['use0'], ctx['scored'], ctx['ref_use'], ctx['prepared']
        _, _, tau, _, use = selected.best
        res[name] = pipeline.pair_result(selected, ins, ref, fps, use0, margin_use=scored, ref_use=ref_use,
            prepared_reference=None if prepared is None else prepared['prepared_reference'],
            normalization=None if prepared is None else prepared['normalization'])
        res[name]['scored'] = scored
        if name in FEET:
            ball_at = sigproc.at_times(sigproc.bridge_gaps(sig[f'{name}_ball_at0']), tau, fps, ref_use=ref_use)
            res[name]['ball_ncc'] = sigproc.ncc0(sigproc.bridge_gaps(sig[f'{name}_acc_matched'])[use], ball_at[use])
            res[name]['ncc_channels'] = sigproc.channel_nccs(
                {c: sig[f'{name}_{c}_matched'] for c in prepared['raw_references']},
                prepared['raw_references'], tau, fps, use0, use)
    fps_i = data['fps']['insole']
    t_o = sig['t_omc']
    force_released, force_corrected, raw_released, raw_corrected = np.zeros((4, len(t_o)))
    for foot in FEET:
        raw = sigproc.bridge_gaps(sig[f'{foot}_force'])
        force = sigproc.lowpass(raw, fps_i)
        force_released += np.interp(t_o, sig[f'{foot}_t'], force, left=np.nan, right=np.nan)
        force_corrected += warp_to(force, fps_i, res[foot], t_o)
        raw_released += np.interp(t_o, sig[f'{foot}_t'], raw, left=np.nan, right=np.nan)
        raw_corrected += warp_to(raw, fps_i, res[foot], t_o)
    force_released, force_corrected, raw_released, raw_corrected = (
        x / sig['weight_kg'] for x in (force_released, force_corrected, raw_released, raw_corrected))
    keep = np.zeros(len(t_o), bool)
    keep[sigproc.scored(len(t_o), fps_o)] = True
    keep &= np.isfinite(force_released) & np.isfinite(force_corrected)
    ncc = {}
    for ref, y in sig['newton_refs'].items():
        yl, k = sigproc.lowpass(y, fps_o), keep & sig['newton_valid'][ref]
        ncc[ref] = (sigproc.ncc0(force_released[k], yl[k]), sigproc.ncc0(force_corrected[k], yl[k]))
    res['Newton'] = dict(force_lp=force_corrected, force_released=force_released, raw_released=raw_released,
                         raw_corrected=raw_corrected, ncc=ncc)
    both = res[FEET[0]]['scored'] & res[FEET[1]]['scored']
    res['feet_difference_ms'] = float(np.median(res[FEET[1]]['tau'][both] - res[FEET[0]]['tau'][both]) * 1000)
    res['fps_check'] = dict(data['fps'])
    from .metrics import update_report
    update_report(data, sig, res)
    return sig, res
