"""The audit of one UnderPressure take: each pair's breakpoint search and correction (audit_core.fitting), its metrics
and checks."""

import numpy as np

from audit_core import fitting, pipeline, sigproc, pair, params as P

from . import settings as S
from .settings import FEET
from .signals import at_times, newton_nccs, on_frames
from .metrics import foot_report, newton_report


def segment_midpoints(segs, fps, f0):
    """Each segment's real sample bounds (file frames) as a midpoint on the fitting clock, the clock of
    the correction's centres: the fit runs on the frame grid extended to the Xsens recording, which starts
    ``f0`` frames before the file when f0 < 0."""
    return [(a + b - 1 - 2 * f0) / (2 * fps) for a, b in segs]


def foot_pair(s, tx, fps, *, return_prepared=False):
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
    clip = np.clip(frames, 0, n_ins - 1)
    channels = sigproc.FOOT_CHANNEL_NAMES
    sensor = {c: s[f'{c}_matched'] for c in channels}
    observed = dict(acc=s.get('imu_data', s['data']) if P.INSOLE_ACC_SIGNAL != 'body'
                        else s.get('acc_data', s['data']),
                    angvel=s.get('gyr_data', s['data']))
    scale = dt*fps
    prepared = pair.prepare(sensor, sensor, {c: s[f'xsens_{c}'] for c in channels},
        fps, (1/(tx[1]-tx[0]))*scale, sensor_observed=observed,
        reference_origin_s=-s['t'][0]/scale, reference_native_fps=1/(tx[1]-tx[0]),
        reference_edge_s=P.EDGE_S/scale)
    shift = -f0/fps
    prepared['prepared_reference'] = prepared['prepared_reference'].retime(origin_s=shift)
    prepared['normalization']['source_grids']['reference_origin_s'] += shift
    prepared['normalization']['source_grids']['sensor_frame_origin'] = int(f0)
    prepared['raw_references'] = {c: r.retime(origin_s=shift) for c, r in prepared['raw_references'].items()}
    prepared['motion'].reference_activity = prepared['motion'].reference_activity.retime(origin_s=shift)
    prepared['motion'].sensor_moves = ((frames >= 0) & (frames < n_ins)
                                      & prepared['motion'].sensor_moves[clip])
    ins = prepared['fitted'][clip].copy()
    data = (frames >= 0) & (frames < n_ins) & prepared['valid'][clip]
    ins[~data] = np.nan
    omc = prepared['prepared_reference'].at(np.arange(len(frames))/fps)
    prepared.update(fitted=ins, fit_ref=omc, valid=data,
                    ref_valid=prepared['prepared_reference'].query_valid(np.arange(len(frames))/fps))
    ins_c = {c: sensor[c][clip] for c in channels}
    omc_c = {c: r.at(np.arange(len(frames))/fps) for c, r in prepared['raw_references'].items()}
    edge = int(round(S.EDGE_S*fps))
    lo, hi = edge-f0, n_ins-edge-f0
    result = (f0, ins, omc, slice(lo, hi), data, ins_c, omc_c)
    return (*result, prepared) if return_prepared else result


def segmentation(s, tx, fps, *, selection_only=False):
    """Breakpoints and correction of one foot (``s``: sig[foot]), the breakpoints decided by the alignment
    they lead to.

    Candidates come from fitting.find_breakpoints() on foot_pair(): binary segmentation with real-pair
    NCC lag proposals and common-sample SSE checks, over the sync window and extrapolated parts. Candidates
    splitting only a drift are merged (fitting.merge_drift()); boundaries next to an unidentified segment
    are dropped (fitting.identifiability_gate()); those left are kept only if they remove enough of the
    misfit of the foot as one segment (fitting.misfit_check(); per segment an offset at its centre and a
    clock rate, maximizing its NCC). Each segment's offset is refined around the entering shift of the stretch
    it lies in (re-searched across a merged interval); an uncomputable segment retains its own entering
    coarse shift. The
    rate is the correction of the official map's. The frames the repaired time axis put back are left out
    of every fit and metric.

    Returns the candidates (Xsens time s, step of the search shifts ms), the Xsens times of those merged as a drift,
    the split tests (on Xsens time), the NCC as officially aligned / aligned without the candidates / with
    those left (None without) over the scored rows, the misfit these remove (None without), whether
    they are kept, the breakpoints (Xsens time s, step of the correction ms), and the correction used
    (corr) with the pair's first row r0 and per insole frame its corrected Xsens time tau and the Xsens
    acc there (ref_at, NaN beyond the recording); its NCC (ncc_corr), residual RMS as officially aligned /
    corrected and NCC peak margin; its segments in insole frames (segs, those
    reaching into the file) with the index of each in corr (seg_index) and its corrected Xsens time as
    intercept + slope * frame (maps); its segment centres and bounds in Xsens time; the stretch each
    breakpoint's step leaves without (or with doubled) data; and the breakpoint search once more on the foot
    as corrected (check: fitting.residual_breakpoints(), at corrected Xsens times).
    With ``selection_only``, returns ``(selection, build)``: the other foot's confirmed breakpoint may
    re-accept one of this foot's rejected candidates before the result is built."""
    f0, ins, omc, sl, data, ins_c, omc_c, prepared = foot_pair(s, tx, fps, return_prepared=True)
    n_ins, dt = len(s['t']), s['t'][1] - s['t'][0]   # the official map is linear in the frame
    xs = lambda u: s['t'][0] + (f0 + np.asarray(u) * fps) * dt                          # frame time -> Xsens time
    edge = int(round(S.EDGE_S * fps))
    frames = f0 + np.arange(len(ins))
    fx0, fx1 = (tx[0] - s['t'][0]) / dt, (tx[-1] - s['t'][0]) / dt
    search_sl = slice(edge - f0, n_ins - edge - f0)
    search_data = data & (frames >= edge) & (frames < n_ins - edge)
    search_reference = (frames >= fx0 + edge) & (frames <= fx1 - edge)
    search_reference &= prepared['ref_valid']
    details = []
    tests, candidates, shifts = fitting.find_breakpoints(
        ins, omc, fps, sl=search_sl, use=search_data, ref_use=search_reference, details=details)
    scored = np.zeros(len(ins), bool)
    scored[search_sl] = True
    scored &= search_data
    selected = pipeline.fit_pair(ins, omc, fps, scored, use=search_data,
        ref_use=search_reference, fit_sl=search_sl,
        prepared_reference=prepared['prepared_reference'], motion=prepared['motion'],
        proposals=(tests, list(candidates), list(shifts), details), native_frame_origin=f0,
        clock=lambda value: xs(value))

    def build(selected):
        corr = selected.best.correction
        check, left = selected.check, selected.breakpoints
        out = dict(candidates=[(float(xs(ts)), d2-d1) for ts, d1, d2, _ in candidates],
            merged=[float(xs(c[0])) for c in candidates if c not in selected.merged_breakpoints],
            tests=[[depth, xs(tk), gain, float(xs(tb)), gb, ok] for depth, tk, gain, tb, gb, ok in selected.tests],
            ncc=dict(official=sigproc.ncc0(ins[sl][data[sl]], omc[sl][data[sl]]),
                     single=selected.best.ncc if check is None else check['single'],
                     segmented=None if check is None else check['segmented']),
            misfit_removed=None if check is None else check['removed'],
            keep=False if check is None else check['kept'],
            normalization=prepared['normalization'], raw_references=prepared['raw_references'])
        if 'selection_comparisons' in corr:
            out['selection_comparisons'] = corr['selection_comparisons']
        cuts = [int(round(ts*fps)) for ts, *_ in left]
        out['breakpoints'] = [(float(xs(c / fps)), step) for c, step in zip(cuts, fitting.breakpoint_steps(corr))]
        tau_u = fitting.corrected_times(len(ins), fps, corr)
        ref_at = prepared['prepared_reference'].at(tau_u)
        use0 = np.zeros(len(ins), bool)
        use0[sl] = True
        use0 &= data
        use = use0 & np.isfinite(ref_at).all(axis=1)
        use &= prepared['prepared_reference'].query_valid(tau_u)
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
                   breakpoint_locations=[dict(p, frame_origin=int(f0)) for p in corr.get('breakpoint_locations', [])],
                   maps=maps, midpoints=segment_midpoints(segs, fps, f0),
                   ncc_corr=sigproc.ncc0(ins[use], ref_at[use]),
                   rms=(sigproc.rms(ins[sl][data[sl]], omc[sl][data[sl]]), sigproc.rms(ins[use], ref_at[use])),
                   margin=fitting.peak_margin(ins, omc, corr, fps, sl=sl, use=data, reference=prepared['prepared_reference']),
                   ncc_channels={c: (sigproc.ncc0(ins_c[c][use0], r.at(np.arange(len(ins))/fps)[use0]),
                       sigproc.ncc0(ins_c[c][use], r.at(tau_u)[use]))
                       for c, r in prepared['raw_references'].items()},
                   centres_x=[float(xs(c)) for c in corr['centres']],
                   segs_x=[(float(xs(a / fps)), float(xs(b / fps))) for a, b in corr['segs']],
                   gaps=[tuple(sorted((float(tau[a - 1]), float(tau[a])))) for a, _ in segs[1:]],
                   check=fitting.residual_breakpoints(ins, ref_at, use, fps,
                                                      lambda v: xs(np.interp(v, np.arange(len(ins)) / fps, tau_u))))
        foot_report(out, s, tx, fps, f0, ins, omc, ins_c, omc_c, tau_u, ref_at)
        return out

    return (selected, build) if selection_only else build(selected)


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
