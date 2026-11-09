"""The audit of one UnderPressure take: each pair's breakpoint search and correction (audit_core.fitting), its metrics
and checks."""

import numpy as np

from audit_core import fitting, pipeline, sigproc

from . import settings as S
from .settings import FEET
from .signals import at_times, newton_nccs, on_frames
from .metrics import foot_report, newton_report


def foot_pair(s, tx, fps):
    """One foot as the breakpoint search and the correction take a pair, on the insole's frame grid
    extended to wherever Xsens has data: the insole channels matched() (held beyond the insole file, where
    they are never scored) and the Xsens ones at each frame's mapped time (held beyond the Xsens recording,
    where they are never read for a scored frame), stacked by sigproc.foot_channels() to (n, channels), on the
    frame time (frame - f0) / fps, f0 the insole frame of the first (f0 <= 0). The official map is linear in
    the frame, so a shift or rate there is one of Xsens time, scaled by 1 + its rate (< 0.3%). Returns f0,
    the two series, the scored frames (per end, the inner of the insole's end less EDGE_S (its filter edge)
    and the Xsens recording's end less EDGE_S), which frames are rows of the file (data; those beyond the file
    count, never being scored), and per channel in sigproc.FOOT_CHANNEL_NAMES the two sides unstacked (1-D).
    The returned scored slice is for decisions; segmentation() constructs
    the filter-edge-only estimation window and independent reference mask."""
    n_ins, dt = len(s['t']), s['t'][1] - s['t'][0]
    fx0, fx1 = (tx[0] - s['t'][0]) / dt, (tx[-1] - s['t'][0]) / dt          # the Xsens ends, in insole frames
    f0, f1 = min(0, int(np.floor(fx0))), max(n_ins, int(np.ceil(fx1)) + 1)
    frames = np.arange(f0, f1)
    clip, at = np.clip(frames, 0, n_ins - 1), s['t'][0] + frames * dt
    ins_c = {c: s[f'{c}_matched'][clip] for c in sigproc.FOOT_CHANNEL_NAMES}
    omc_c = {c: np.interp(at, tx, s[f'xsens_{c}']) for c in sigproc.FOOT_CHANNEL_NAMES}
    _, ins, omc = sigproc.foot_channels(ins_c, ins_c, omc_c)
    edge = int(round(S.EDGE_S * fps))
    lo = max(edge, int(np.ceil(fx0)) + edge) - f0
    hi = min(n_ins - edge, int(np.floor(fx1)) + 1 - edge) - f0
    data = np.where((frames >= 0) & (frames < n_ins), s['data'][np.clip(frames, 0, n_ins - 1)], True)
    return f0, ins, omc, slice(lo, hi), data, ins_c, omc_c


def best_constant_shift(ins, omc, fps, sl, data, ref_use=None):
    """Whole-take coarse lag by NCC; candidate sides use NCC lags with SSE-based split gains."""
    return fitting.best_constant_shift(ins, omc, fps, sl=sl, use=data, ref_use=ref_use)


def aligned_ncc(ins, omc, corr, fps, sl, data, ref_use=None):
    """Zero-lag NCC over the scored frames ``sl`` that are rows of the file (``data``) of each insole
    sample at its corrected time against the Xsens acc interpolated there."""
    tau = fitting.corrected_times(len(ins), fps, corr)
    ref_at = sigproc.at_times(omc, tau, fps)
    use = np.zeros(len(ins), bool)
    use[sl] = True
    use &= np.isfinite(ref_at).all(axis=1) & data
    valid = sigproc.decision_reference_support(omc, fps, ref_use)
    use &= sigproc.valid_on_grid(valid, np.arange(len(omc)) / fps, tau)
    return sigproc.ncc0(ins[use], ref_at[use])


def segmentation(s, tx, fps):
    """Breakpoints and correction of one foot (``s``: sig[foot]), the breakpoints decided by the alignment
    they lead to.

    Candidates come from fitting.find_breakpoints() on foot_pair(): binary segmentation with real-pair
    NCC lag proposals and common-sample SSE checks, over the sync window and extrapolated parts. Candidates splitting only a
    drift are merged (fitting.merge_drift()), and those left are kept only if they remove enough of the misfit
    of the foot as one segment (fitting.misfit_check(); per segment an offset at its centre and a clock rate,
    maximizing its NCC). Each segment's offset is refined around the search shift of the stretch it
    lies in; an inactive segment, which cannot be fitted, continues the nearest active one's line. The
    rate is the correction of the official map's. The frames the repaired time axis put back are left out
    of every fit and metric.

    Returns the candidates (Xsens time s, step of the search shifts ms), the Xsens times of those merged,
    the split tests (on Xsens time), the NCC as officially aligned / aligned without the candidates / with
    those left (None without) over the scored rows, the misfit these remove (None without), whether
    they are kept, the breakpoints (Xsens time s, step of the correction ms), and the correction used
    (corr) with the pair's first row r0 and per insole frame its corrected Xsens time tau and the Xsens
    acc there (ref_at, NaN beyond the recording); its NCC (ncc_corr), residual RMS as officially aligned /
    corrected and NCC peak margin; its segments in insole frames (segs, those
    reaching into the file) with the index of each in corr (seg_index) and its corrected Xsens time as
    intercept + slope * frame (maps); its segment centres and bounds in Xsens time; the stretch each
    breakpoint's step leaves without (or with doubled) data; and the breakpoint search once more on the foot
    as corrected (check: fitting.residual_breakpoints(), at corrected Xsens times)."""
    f0, ins, omc, sl, data, ins_c, omc_c = foot_pair(s, tx, fps)
    n_ins, dt = len(s['t']), s['t'][1] - s['t'][0]   # the official map is linear in the frame
    xs = lambda u: s['t'][0] + (f0 + np.asarray(u) * fps) * dt                          # frame time -> Xsens time
    edge = int(round(S.EDGE_S * fps))
    frames = f0 + np.arange(len(ins))
    fx0, fx1 = (tx[0] - s['t'][0]) / dt, (tx[-1] - s['t'][0]) / dt
    search_sl = slice(edge - f0, n_ins - edge - f0)
    search_data = data & (frames >= edge) & (frames < n_ins - edge)
    search_reference = (frames >= fx0 + edge) & (frames <= fx1 - edge)
    tests, candidates, shifts = fitting.find_breakpoints(
        ins, omc, fps, sl=search_sl, use=search_data, ref_use=search_reference)

    def align(cuts, search_shifts):
        starts = [search_sl.start] + cuts
        bps = [(c / fps,) for c in cuts]
        d0 = [search_shifts[int(np.searchsorted(cuts, a, 'right'))] for a in starts]
        corr = fitting.correct(ins, omc, bps, d0, fps, sl=search_sl, use=search_data, ref_use=search_reference)
        active = np.flatnonzero(corr['active'])
        if len(active) == 0 or active.size == len(starts):
            return corr
        # An inactive segment holds the nearest active segment's line at its own centre.
        # Active segments are fitted on the same objective during this second call.
        c, d, rates = corr['centres'], corr['offsets'], corr['rates']
        for k in set(range(len(starts))) - set(active):
            j = active[np.argmin(np.abs(active - k))]
            d0[k] = d[j] + rates[j] * 1e-3 * (c[k] - c[j])
        return fitting.correct(ins, omc, bps, d0, fps, sl=search_sl, use=search_data, ref_use=search_reference)

    def fit(bps, search_shifts):
        seg = align([int(round(ts * fps)) for ts, *_ in bps], search_shifts)
        tau = fitting.corrected_times(len(ins), fps, seg)
        ref_at = sigproc.at_times(omc, tau, fps)
        use = np.zeros(len(ins), bool)
        use[sl] = True
        use &= data & np.isfinite(ref_at).all(axis=1)
        use &= sigproc.valid_on_grid(search_reference, np.arange(len(omc)) / fps, tau)
        return pipeline.PairEvaluation(seg, sigproc.ncc0(ins[use], ref_at[use]), tau, ref_at, use)

    unmerged, left, check, comparisons = [], [], None, []
    if candidates:
        selected = pipeline.select_candidates(tests, list(candidates), list(shifts), fit,
                                               sensor=ins, fps=fps, native_frame_origin=f0)
        unmerged, left, check = selected.merged_breakpoints, selected.breakpoints, selected.check
        seg = selected.best.correction
        comparisons = seg.get('selection_comparisons', [])
    corr = align([], [best_constant_shift(ins, omc, fps, search_sl, search_data, search_reference)])
    out = dict(candidates=[(float(xs(ts)), d2 - d1) for ts, d1, d2, _ in candidates],
               merged=[float(xs(c[0])) for c in candidates if c not in unmerged],
               tests=[[depth, xs(tk), gain, float(xs(tb)), gb, ok] for depth, tk, gain, tb, gb, ok in tests],
               ncc=dict(official=sigproc.ncc0(ins[sl][data[sl]], omc[sl][data[sl]]),
                        single=aligned_ncc(ins, omc, corr, fps, sl, data, search_reference), segmented=None),
               misfit_removed=None, keep=False)
    if comparisons:
        out['selection_comparisons'] = comparisons
    cuts = []
    if check:
        out['ncc'].update(single=check['single'], segmented=check['segmented'])
        out['misfit_removed'], out['keep'] = check['removed'], check['kept']
        corr, cuts = seg, [int(round(ts * fps)) for ts, *_ in left]
    out['breakpoints'] = [(float(xs(c / fps)), step) for c, step in zip(cuts, fitting.breakpoint_steps(corr))]
    tau_u = fitting.corrected_times(len(ins), fps, corr)
    ref_at = sigproc.at_times(omc, tau_u, fps)
    use0 = np.zeros(len(ins), bool)
    use0[sl] = True
    use0 &= data
    use = use0 & np.isfinite(ref_at).all(axis=1)
    use &= sigproc.valid_on_grid(search_reference, np.arange(len(omc)) / fps, tau_u)
    # per insole frame (r0 = 0: all of them): its corrected Xsens time and Xsens there (NaN beyond the recording)
    tau = xs(tau_u)[-f0:-f0 + n_ins]
    seg_index = [k for k, (a, b) in enumerate(corr['segs']) if b + f0 > 0 and a + f0 < n_ins]
    # Every cut lies in the sensor estimation window ``search_sl``, inside the insole file, so each segment reaches it:
    # report.write_alignment() pairs the breakpoints with the file's segments on that.
    if seg_index != list(range(len(corr['segs']))):
        raise ValueError(f'Every correction segment must overlap the insole file: '
                         f'{seg_index=}, segments={corr["segs"]}, {f0=}, {n_ins=}')
    segs = [(max(corr['segs'][k][0] + f0, 0), min(corr['segs'][k][1] + f0, n_ins)) for k in seg_index]
    maps = []
    for a, b in segs:
        slope = (tau[b - 1] - tau[a]) / (b - 1 - a) if b - 1 > a else dt
        maps.append((float(tau[a] - slope * a), float(slope)))
    out.update(corr=corr, r0=0, tau=tau, ref_at=at_times(s['xsens_acc'], tx, tau), segs=segs, seg_index=seg_index,
               maps=maps, midpoints=[(a + b - 1 - 2 * f0) / (2 * fps) for a, b in segs],
               ncc_corr=sigproc.ncc0(ins[use], ref_at[use]),
               rms=(sigproc.rms(ins[sl][data[sl]], omc[sl][data[sl]]), sigproc.rms(ins[use], ref_at[use])),
               margin=fitting.peak_margin(ins, omc, corr, fps, sl=sl, use=data, ref_use=search_reference),
               ncc_channels=sigproc.channel_nccs(ins_c, omc_c, tau_u, fps, use0, use),
               centres_x=[float(xs(c)) for c in corr['centres']],
               segs_x=[(float(xs(a / fps)), float(xs(b / fps))) for a, b in corr['segs']],
               gaps=[tuple(sorted((float(tau[a - 1]), float(tau[a])))) for a, _ in segs[1:]],
               check=fitting.residual_breakpoints(ins, ref_at, use, fps,
                                                  lambda v: xs(np.interp(v, np.arange(len(ins)) / fps, tau_u))))
    foot_report(out, s, tx, fps, f0, ins, omc, ins_c, omc_c, tau_u, ref_at)
    return out


def correction(sig):
    """The Newton check corrected, from each foot's correction (sig[foot]['seg']): the force sum on the
    Xsens frames (each foot's force low-passed on its own rows, then placed at its corrected times; NaN next to a
    frame the repaired axis put back) and per reference its NCC (newton_nccs(), over the same frames as officially
    aligned). Nothing is fitted here: an independent check of the foot corrections."""
    tx, fi = sig['t_xsens'], sig['fps_insole']
    forces, raw, diagnostic = [], [], []
    for foot in FEET:
        sg = sig[foot]['seg']
        rows = slice(sg['r0'], sg['r0'] + len(sg['tau']))
        on_rows = on_frames(tx, sg['tau'], sig[foot]['data'][rows].astype(float), sg['segs']) > 1 - 1e-9
        lp = on_frames(tx, sg['tau'], sigproc.lowpass(sig[foot]['force'], fi)[rows], sg['segs'])
        forces.append(np.where(on_rows, lp, np.nan))
        raw.append(on_frames(tx, sg['tau'], sig[foot]['force'][rows], sg['segs']))
        valid = ~sig[foot]['filled'][rows]
        supported = on_frames(tx, sg['tau'], valid.astype(float), sg['segs']) > 1 - 1e-9
        diagnostic.append(np.where(supported, raw[-1], np.nan))
    force_sum = forces[0] + forces[1]
    out = dict(force_sum_lp=force_sum, force_sum_raw=raw[0] + raw[1],
                force_sum_diagnostic=diagnostic[0] + diagnostic[1], newton_ncc=newton_nccs(sig, force_sum))
    newton_report(sig, out)
    return out
