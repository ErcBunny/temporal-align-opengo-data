"""The audit of one HUMAPS-4D take: each pair's breakpoint search and correction (audit_core.fitting), its metrics and
checks."""

import numpy as np

from audit_core import fitting, sigproc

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
    away from the frames where the skeleton lost a joint of the pair's reference; the insole sometimes
    runs past the skeleton) and as corrected (``use``) where it is at its corrected time; the reference
    is end-held and interpolated elsewhere only for the filters' sake. The Newton check compares the
    force sums as released and corrected over the same OMC frames: scored, trusted for the reference,
    and reached by both.
    ``feet_difference_ms``: the left minus the right insole's d(t), median over the frames both feet score."""
    sig = extract_signals(data)
    fps_o = sig['fps']['omc']
    res = {}
    for name in fitting.pairs():
        fps = sensor_fps(data, name)
        ins = sig[f'{name}_fit']
        ref_raw = sig[f'{name}_fit_ref']
        n = len(ins)
        scored = np.zeros(n, bool)
        scored[sigproc.scored(n, fps)] = True
        scored &= sig[f'{name}_data']
        use0 = scored & np.isfinite(ref_raw).all(axis=1) & sig[f'{name}_omc_ok']
        ref = sigproc.bridge_gaps(ref_raw)
        # Apply filter margins on the OMC recording's own clock, before reading
        # that independent reference-validity mask on this sensor's frame grid.
        ref_valid = sig[f'{name}_omc_valid'].copy()
        edge = int(round(S.EDGE_S * fps_o))
        ref_valid[:edge] = False
        ref_valid[len(ref_valid) - edge:] = False
        ref_use = np.isfinite(ref_raw).all(axis=1) & sigproc.valid_at(ref_valid, np.arange(n) / fps, fps_o)

        def fit(breakpoints, shifts):
            corr = fitting.correct(ins, ref, breakpoints, shifts, fps, rates=fitting.rates_of(name),
                                   use=sig[f'{name}_data'],
                                   ref_use=ref_use)
            tau = fitting.corrected_times(n, fps, corr)
            ref_at = sigproc.at_times(ref, tau, fps, ref_use=ref_use)
            use = scored & np.isfinite(ref_at).all(axis=1) & sigproc.valid_at(sig[f'{name}_omc_valid'], tau, fps_o)
            return corr, sigproc.ncc0(ins[use], ref_at[use]), tau, ref_at, use

        tests, breakpoints, shifts = fitting.find_breakpoints(
            ins, ref, fps, use=sig[f'{name}_data'],
            ref_use=ref_use)
        breakpoints, shifts, best = fitting.merge_drift(tests, breakpoints, shifts, fit)
        breakpoints, shifts, (corr, _, tau, ref_at, use), _ = fitting.misfit_check(tests, breakpoints, shifts, best,
                                                                                 fit)
        res[name] = dict(corr, tests=tests, breakpoints=breakpoints, tau=tau, ref_at=ref_at, scored=scored,
                         ncc=(sigproc.ncc0(ins[use0], ref[use0]), sigproc.ncc0(ins[use], ref_at[use])),
                         rms=(sigproc.rms(ins[use0], ref[use0]), sigproc.rms(ins[use], ref_at[use])),
                         margin=fitting.peak_margin(ins, ref, corr, fps, use=use0, ref_use=ref_use),
                         check=fitting.residual_breakpoints(ins, ref_at, use, fps,
                                                            lambda v: np.interp(v, np.arange(n) / fps, tau)))
        if name in FEET:
            ball_at = sigproc.at_times(sigproc.bridge_gaps(sig[f'{name}_ball_at0']), tau, fps)
            res[name]['ball_ncc'] = sigproc.ncc0(sigproc.bridge_gaps(sig[f'{name}_acc_matched'])[use], ball_at[use])
            res[name]['ncc_channels'] = sigproc.channel_nccs(
                {c: sigproc.bridge_gaps(sig[f'{name}_{c}_matched']) for c in sigproc.FOOT_CHANNEL_NAMES},
                {c: sigproc.bridge_gaps(sig[f'{name}_{k}'])
                 for c, k in (('acc', 'ref_at0'), ('angvel', 'angvel_ref_at0'))},
                tau, fps, use0, use, ref_use=ref_use)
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


