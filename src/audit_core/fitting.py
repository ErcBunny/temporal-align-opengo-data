"""The breakpoint search and the per-segment correction of a pair (sensor vs reference): see the
Breakpoints and Correction sections of the package docstring."""

from dataclasses import dataclass

import numpy as np

from . import accel, resampling, sigproc
from . import legacy_costs as _legacy_costs
from . import params as P
from .sigproc import FEET, bridge_gaps, scored

# Compatibility exports for callers using the original fitting-module names.
CumulativeCosts = _legacy_costs.CumulativeCosts
coarse_ncc_costs = _legacy_costs.coarse_ncc_costs

SELECTION_POLICY = (
    'Merge/misfit compares each candidate pair on the intersection of its original decision masks, '
    'excluding non-finite sensor/reference values. Both NCCs use the same sensor frames, with '
    'channel demeaning on that common set. It needs at least max(2, ceil(breakpoints.min_common_s * fps)) '
    'frames. Insufficient support or undefined NCC leaves the current model unchanged. Candidate fits '
    'retain their estimation samples; reporting guards are not used for selection. '
    'decision_metrics records selection_comparisons: both scores, own-support scores, frame counts, '
    'half-open support_runs on the sensor evaluation grid, native_frame_origin for padded grids, '
    'and the accept/retain decision.')


def breakpoint_costs(ins, omc, fps, sl=None, use=None, ref_use=None):
    """Real-pair lag proposals and common-sample split checks; fine correction freezes its own real-pair support."""
    sl = sigproc.breakpoint_scored(len(ins), fps) if sl is None else sl
    valid = np.isfinite(omc).all(axis=1)
    edge = sigproc.breakpoint_scored(len(omc), fps)
    valid[:edge.start] = False
    valid[edge.stop:] = False
    if ref_use is not None:
        valid &= ref_use
    x, y = (np.ascontiguousarray(v.T) for v in (ins[sl], omc))
    return accel.breakpoint_costs(x, y, sl.start, None if use is None else use[sl], valid,
                                 max(2, int(np.ceil(P.CP_MIN_COMMON_S * fps))))


def find_breakpoints(ins, omc, fps, sl=None, use=None, ref_use=None):
    """NCC lag proposals on real pairs, accepted by common-sample SSE gain.

    Search samples omit filter edges only; sensor and reference masks are
    independent. Reference queries may cross a sensor-side boundary. Each split
    freezes the pairs valid for its NCC-nominated whole and piecewise models,
    then refits the SSE null only among lags covering that entire sample set.
    The side-NCC checks use the same common samples. Correction freezes support in each fine box;
    metrics use their separately documented reporting windows.
    """
    sl = sigproc.breakpoint_scored(len(ins), fps) if sl is None else sl
    lo, hi = sl.start, sl.stop
    if hi - lo < P.MIN_SEARCH_S * fps:
        return [], [], [0.0]
    costs = breakpoint_costs(ins, omc, fps, sl, use, ref_use)
    return binary_segmentation(costs, costs.side_ncc, hi - lo,
                               (lo + np.arange(hi - lo + 1)) / fps, fps)


def best_constant_shift(ins, omc, fps, sl=None, use=None, ref_use=None):
    """Whole-frame NCC lag on real pairs, with the breakpoint search's minimum overlap."""
    sl = sigproc.breakpoint_scored(len(ins), fps) if sl is None else sl
    return breakpoint_costs(ins, omc, fps, sl, use, ref_use).best(
        0, int(round(P.CP_MAX_SHIFT_S * fps)), 0, sl.stop - sl.start) * 1000 / fps


def binary_segmentation(costs, side_ncc, L, t, fps):
    """Any number of breakpoints; ``costs`` supplies common-sample split gains and final lags (BreakpointCosts)
    over the L frames (at times ``t``, L + 1 values),
    ``side_ncc(a, b, s)`` the selected side NCC on its common evaluation samples.

    In a segment, each candidate side selects its NCC-maximizing shift. The split k with the largest
    common-sample SSE drop is a breakpoint when it removes >= CP_MIN_GAIN of the
    minimum constant-lag SSE on that same frozen sample set, the shift jumps by >=
    CP_MIN_SHIFT_MS, both sides are >= CP_MIN_SPLIT_S long and both reach an NCC >= CP_MIN_SIDE_NCC at
    their best shift (a smaller residual alone can also be a waveform the shift does not explain); then
    both sides are searched again.
    Shifts are searched within +/- CP_MAX_SHIFT_S of the segment's own center: 0 for the whole take,
    then the best shift its side had in the parent's split, so breakpoints can add up beyond that range.
    Finally every segment is refitted around its shift and breakpoints whose neighbouring shifts differ
    by < CP_MIN_SHIFT_MS are dropped (a merged segment is refitted around its longer part's shift).
    Returns the tests (depth, times, removed fraction over the segment, best time, its removed
    fraction, accepted), the breakpoints (time s, shift before ms, shift after ms, removed fraction) and
    the best shift (ms) of each final segment, also when there is no breakpoint."""
    m = int(round(P.CP_MAX_SHIFT_S * fps))
    seg = int(round(P.CP_MIN_SPLIT_S * fps))
    ms = lambda s: s * 1000 / fps

    tests, gains, center_at, todo = [], {}, {0: 0}, [(0, L, 0, 1)]
    while todo:
        a, b, center, depth = todo.pop(0)
        if b - a < 2 * seg:
            continue
        k = np.arange(a + seg, b - seg + 1)
        gain, s1, s2, j = costs.split(center, m, a, b, k)
        cut = int(k[j])
        ok = gain[j] >= P.CP_MIN_GAIN and abs(ms(s2 - s1)) >= P.CP_MIN_SHIFT_MS \
            and min(side_ncc(a, cut, s1), side_ncc(cut, b, s2)) >= P.CP_MIN_SIDE_NCC
        tests.append([depth, t[k], gain, t[k[j]], float(gain[j]), ok])
        if ok:
            gains[cut] = float(gain[j])
            center_at[a], center_at[cut] = s1, s2
            todo += [(a, cut, s1, depth + 1), (cut, b, s2, depth + 1)]
    cuts = sorted(gains)
    while True:
        edges = [0] + cuts + [L]
        best = []
        for e0, e1 in zip(edges, edges[1:]):
            center_at[e0] = costs.best(center_at[e0], m, e0, e1)
            best.append(center_at[e0])
        jumps = [ms(d) for d in np.diff(best)]
        small = [i for i, d in enumerate(jumps) if abs(d) < P.CP_MIN_SHIFT_MS]
        if not small:
            break
        i = min(small, key=lambda i: abs(jumps[i]))
        longer = best[i] if edges[i + 1] - edges[i] >= edges[i + 2] - edges[i + 1] else best[i + 1]
        center_at[edges[i]] = longer
        cuts.pop(i)
    kept = {t[c] for c in cuts}
    for test in tests:
        test[5] = test[5] and test[3] in kept
    return tests, [(t[c], ms(best[i]), ms(best[i + 1]), gains[c]) for i, c in enumerate(cuts)], [ms(b) for b in best]


def parabolic_step(v, i):
    """Sub-grid position of the peak of v at index i, in grid steps (in [-0.5, 0.5]), from the parabola
    through i and its neighbours; 0 at the ends of the grid or where v is not peaked."""
    if i == 0 or i == len(v) - 1:
        return 0.0
    curv = v[i - 1] - 2 * v[i] + v[i + 1]
    # At an edge of a nearly tied top this need not be a local maximum;
    # tiny negative curvature otherwise permits an unbounded extrapolation.
    return float(np.clip(0.5 * (v[i - 1] - v[i + 1]) / curv, -0.5, 0.5)) if curv < 0 else 0.0


def peak_position(v):
    """Grid position (fractional index) of the peak of v. The grid points tied with the maximum (within
    PEAK_TIE_TOL, contiguous with it) form its top; each end of the top is refined by a parabola
    through it and its neighbours. A single point gives the parabola's vertex; a top still flat after
    that is taken at its middle."""
    v = np.asarray(v)
    i = int(np.argmax(v))
    tied = v >= v[i] - P.PEAK_TIE_TOL
    a, b = i, i
    while a > 0 and tied[a - 1]:
        a -= 1
    while b < len(v) - 1 and tied[b + 1]:
        b += 1
    return (a + parabolic_step(v, a) + b + parabolic_step(v, b)) / 2


def plateau_span(v, x):
    """The plateau of v (on the even grid x) between the grid points, as reported: (lowest, highest x where v
    is RATE_PLATEAU_TOL below its peak, whether it reaches an end of the grid). The peak is refined by the
    parabola through the grid maximum and its neighbours; each end is interpolated linearly between the grid
    points around that level, or, when even the grid maximum is below it, taken on that parabola."""
    i = int(np.nanargmax(v))
    peak, top_x, curv = v[i], x[i], None
    if 0 < i < len(v) - 1 and v[i - 1] - 2 * v[i] + v[i + 1] < 0:
        h = x[1] - x[0]
        curv = (v[i - 1] - 2 * v[i] + v[i + 1]) / h ** 2
        step = 0.5 * (v[i - 1] - v[i + 1]) / (v[i - 1] - 2 * v[i] + v[i + 1])
        top_x, peak = x[i] + step * h, v[i] - 0.25 * (v[i - 1] - v[i + 1]) * step
    level = peak - P.RATE_PLATEAU_TOL
    if v[i] < level:
        half = np.sqrt(2 * P.RATE_PLATEAU_TOL / -curv)
        return float(top_x - half), float(top_x + half), False
    lo, hi = i, i
    while lo > 0 and v[lo - 1] >= level:
        lo -= 1
    while hi < len(v) - 1 and v[hi + 1] >= level:
        hi += 1
    cross = lambda a, b: x[a] + (x[b] - x[a]) * (v[a] - level) / (v[a] - v[b])
    return (float(x[0] if lo == 0 else cross(lo, lo - 1)), float(x[-1] if hi == len(v) - 1 else cross(hi, hi + 1)),
            bool(lo == 0 or hi == len(v) - 1))


def excitation(omc, fps):
    """Per frame, how much a shift by CP_MIN_SHIFT_MS changes the reference: the RMS, over a centred
    ACTIVITY_WINDOW_S window, of the change of ``omc`` (n, channels) over CP_MIN_SHIFT_MS. Where it is
    small nothing moves, and no shift can be told from another."""
    lag = max(1, int(round(P.CP_MIN_SHIFT_MS * fps / 1000)))
    e = np.zeros(len(omc))
    if len(omc) <= lag:
        return e
    e[lag // 2:lag // 2 + len(omc) - lag] = ((omc[lag:] - omc[:-lag]) ** 2).sum(axis=1)
    c = np.concatenate([[0], np.cumsum(e)])
    half = int(round(P.ACTIVITY_WINDOW_S * fps / 2))
    i = np.arange(len(omc))
    a, b = np.clip(i - half, 0, len(omc)), np.clip(i + half + 1, 0, len(omc))
    return np.sqrt((c[b] - c[a]) / (b - a))


def reference_motion(omc, fps, valid):
    """Derivative-squared weights and excitation within each valid reference run.

    No difference or activity window crosses an invalid frame. A singleton has
    no measured change; invalid frames and singletons carry zero weight/activity.
    """
    weights, activity = np.zeros(len(omc)), np.zeros(len(omc))
    for a, count in sigproc.runs(valid):
        if count < 2:
            continue
        stop = a + count
        values = omc[a:stop]
        weights[a:stop] = ((np.gradient(values, axis=0) * fps) ** 2).sum(axis=1)
        activity[a:stop] = excitation(values, fps)
    return weights, activity


def refine_rate_grid(rr, oo, fg, score):
    """Resolve a narrow selected rate plateau on the original frozen fine support.

    Keep the bounding interval of ALL near-top rate proposals, with one existing
    rate row beyond either end, and halve its spacing. Reuse the existing rows
    and score only new midpoints. Endpoints outside the near-top set remain
    outside it as the maximum rises; the retained near-top basins cannot run
    into an artificial interior boundary. Earlier levels remain in the plot.
    This refines nominated basins, not a guarantee against unsampled peaks.
    ``score(rates)`` must use the original fixed samples and every offset in oo.
    Undefined midpoint scores retain the last finite grid and record a failure;
    they never invalidate a segment whose frozen-support grid was already valid.
    """
    options = P.RATE_REFINEMENT
    initial = float(rr[1] - rr[0])
    levels, failures = [], []
    while True:
        profile = fg.max(axis=1)
        i = int(np.argmax(profile))
        near = profile >= profile[i] - P.RATE_PLATEAU_TOL
        a, b = i, i
        while a > 0 and near[a - 1]:
            a -= 1
        while b + 1 < len(rr) and near[b + 1]:
            b += 1
        points = b - a + 1
        step = float(rr[1] - rr[0])
        if not options['enabled']:
            status = 'disabled'
        elif points >= options['min_points']:
            status = 'resolved'
        elif step / 2 < options['min_step_ppm']:
            status = 'minimum step reached'
        else:
            threshold = max(P.RATE_PLATEAU_TOL, P.ELLIPSE_FIT_DROP)
            top = np.flatnonzero(profile >= profile[i] - threshold)
            lo, hi = max(int(top[0]) - 1, 0), min(int(top[-1]) + 1, len(rr) - 1)
            rows = rr[lo:hi + 1]
            mid = (rows[:-1] + rows[1:]) / 2
            try:
                added = score(mid)
            except FloatingPointError:
                added = None
            undefined = None if added is None else int(np.count_nonzero(~np.isfinite(added)))
            if added is None or undefined:
                failures.append(dict(stage='midpoint', attempted_step_ppm=step / 2, undefined_cells=undefined,
                                     reason='floating-point error' if added is None else 'nonfinite NCC'))
                status = 'undefined midpoint NCC'
                break
            levels.append(dict(rates=rr, offsets=oo, grid=fg))
            rr = np.empty(2 * len(rows) - 1)
            rr[::2], rr[1::2] = rows, mid
            refined = np.empty((len(rr), len(oo)))
            refined[::2], refined[1::2] = fg[lo:hi + 1], np.clip(added, -1, 1)
            fg = refined
            continue
        break
    return rr, fg, levels, dict(initial_step_ppm=initial, final_step_ppm=step,
                               refinements=len(levels), plateau_points=points, status=status, failures=failures)


def correct(ins, omc, breakpoints, shifts, fps, sl=None, rates=None, use=None, ref_use=None):
    """Per-segment offset/rate NCC, with a single objective throughout each fine box.

    Coarse cells nominate a box using their own real pairs. ALL near-top coarse
    cells (including separate peaks) contribute to its bounds. Fine cells are
    recomputed on sensor samples whose complete query interval stays within one
    valid reference run for every point in that box. A wider box gets a new
    common support and a complete recomputation, never cached coarse scores or
    scores from a different support. Final refinement stays inside this box;
    the parameters, plateaus and ellipse use this same support.
    Narrow rate plateaus are locally refined by refine_rate_grid() without
    changing that support. rate_search records the actual step and stopping reason.

    Sensor samples use filter edges only by default; ``sl`` overrides that
    window, ``use`` marks real sensor samples, and ``ref_use`` independently
    marks real reference samples. A sensor segment does not bound reference
    queries. The reference is cubic within each valid run, never through a gap.
    Coarse cells and fine common samples require CP_MIN_COMMON_S seconds of samples.
    Reference derivatives and activity are computed within valid runs only.
    Activity is checked first on sensor samples and again on the common samples.
    Unidentifiable segments keep their search shift and have no fitted rate or
    uncertainty. ``fit_status`` explains why; search.support records box sizes
    and sample counts. Returns the existing correction fields and search grids
    (rates x absolute offsets in ms), plus these diagnostics.
    """
    n = len(omc)
    cuts = [0] + [int(round(ts * fps)) for ts, *_ in breakpoints] + [n]
    segs = list(zip(cuts, cuts[1:]))
    fit_segment, grid = _segment_fitter(ins, omc, fps, sl, rates, use, ref_use)
    fitted = [fit_segment(a, b, shift) for (a, b), shift in zip(segs, shifts)]
    search = dict(coarse_steps=(grid.coarse_step, P.CORR_OFFSETS_MS.coarse_step),
                  coarse=[s.coarse for s in fitted], fine=[s.fine for s in fitted],
                  offset_windows=[s.offset_window for s in fitted], support=[s.support for s in fitted],
                  rate_levels=[s.rate_levels for s in fitted])
    return dict(segs=segs, cut_times=[a / fps for a, _ in segs[1:]], offsets=[s.offset for s in fitted],
                rates=[s.rate for s in fitted], centres=[s.centre for s in fitted],
                active=[s.active for s in fitted], fit_status=[s.status for s in fitted],
                rate_search=[s.rate_search for s in fitted],
                fine_samples=[s.support[-1]['samples'] if s.support else None for s in fitted],
                rate_spans=[s.rate_span for s in fitted],
                rate_widths=[s.rate_span[1] - s.rate_span[0] if s.rate_span else float('inf') for s in fitted],
                offset_spans=[s.offset_span for s in fitted], ellipses=[s.ellipse for s in fitted], search=search)


@dataclass
class _SegmentFit:
    offset: float
    rate: float
    centre: float
    active: bool
    status: str
    rate_search: dict
    rate_span: tuple | None
    offset_span: tuple | None
    ellipse: dict | None
    coarse: dict
    fine: dict | None
    offset_window: tuple | None
    support: list
    rate_levels: list


def _segment_fitter(ins, omc, fps, sl, rates, use, ref_use):
    """Prepare immutable pair inputs, then fit one segment at a time.

    Each segment owns its support history and diagnostics. Local grid refinement
    remains inside that segment's original frozen box.
    """
    n = len(omc)
    t = np.arange(n) / fps
    sl = sigproc.breakpoint_scored(n, fps) if sl is None else sl
    sensor = np.isfinite(ins).all(axis=1)
    if use is not None:
        sensor &= use
    valid = np.isfinite(omc).all(axis=1)
    if ref_use is not None:
        valid &= ref_use
    edge = sigproc.breakpoint_scored(n, fps)
    valid[:edge.start], valid[edge.stop:] = False, False
    grid = P.CORR_RATES_PPM if rates is None else rates
    rates, offsets_ms = grid.values, P.CORR_OFFSETS_MS.values
    w, activity = reference_motion(omc, fps, valid)
    moving = activity > P.MIN_EXCITATION
    ref = accel.reference(np.ascontiguousarray(sigproc.supported_reference(omc, fps, valid).T))
    per_s = fps * P.REFERENCE_UPSAMPLE
    step_r, step_o = grid.fine_step, P.CORR_OFFSETS_MS.fine_step
    stride = int(round(grid.coarse_step / step_r))
    o_stride = int(round(P.CORR_OFFSETS_MS.coarse_step / step_o))
    coarse_rows = np.array(sorted(set(range(0, len(rates), stride)) | {len(rates) - 1}), np.intp)
    coarse_cols = np.array(sorted(set(range(0, len(offsets_ms), o_stride)) | {len(offsets_ms) - 1}), np.intp)
    threshold = max(P.RATE_PLATEAU_TOL, P.ELLIPSE_FIT_DROP)
    min_samples = max(2, int(np.ceil(P.CP_MIN_COMMON_S * fps)))

    def box(indices, profile, length, step):
        top = indices[profile >= profile.max() - threshold]
        return max(int(top[0]) - step, 0), min(int(top[-1]) + step, length - 1)

    def widen(window, profile, length, step):
        lo, hi = window
        top = np.flatnonzero(profile >= profile.max() - threshold)
        return (max(lo - step, 0) if top[0] == 0 else lo,
                min(hi + step, length - 1) if top[-1] == hi - lo else hi)

    def fit_segment(a, b, d0):
        fr = np.arange(max(a, sl.start, 0), min(b, sl.stop, n))
        fr = fr[sensor[fr]]
        ts = np.ascontiguousarray(t[fr])
        ws = w[fr]
        tc = float(np.dot(ws, ts) / ws.sum()) if ws.sum() else (a + b - 1) / (2 * fps)
        # tc stays fixed while the fine support changes.
        cr, co = np.meshgrid(coarse_rows, coarse_cols, indexing='ij')
        cg = accel.intersection_nccs(ref, ts, np.ascontiguousarray(ins[fr].T),
            rates[cr.ravel()], d0 + offsets_ms[co.ravel()], tc, per_s, valid, fps, min_samples).reshape(cr.shape)
        coarse = dict(rates=rates[coarse_rows], offsets=d0 + offsets_ms[coarse_cols], grid=cg)
        history, fine, rate_span, off_span, ellipse = [], None, None, None, None
        levels = []
        rate_search = dict(initial_step_ppm=step_r, final_step_ppm=None, refinements=0,
                           plateau_points=None, status='not fitted', failures=[])
        status = 'fitted'
        if not np.isfinite(cg).any():
            status = 'undefined coarse NCC'
        elif moving[fr].sum() < P.MIN_ACTIVE_S * fps:
            status = 'too little motion'
        else:
            rw = box(coarse_rows, cg.max(axis=1), len(rates), stride)
            ow = box(coarse_cols, cg.max(axis=0), len(offsets_ms), o_stride)
            while True:
                rr, oo = rates[rw[0]:rw[1] + 1], d0 + offsets_ms[ow[0]:ow[1] + 1]
                common = sigproc.common_reference_support(ts, tc, rr, oo, valid, fps)
                fixed_frames = fr[common]
                history.append(dict(rates=(float(rr[0]), float(rr[-1])),
                                    offsets=(float(oo[0]), float(oo[-1])),
                                    samples=int(common.sum()), sensor_samples=int(len(fr))))
                if common.sum() < min_samples:
                    status = 'insufficient common samples'
                    break
                if moving[fixed_frames].sum() < P.MIN_ACTIVE_S * fps:
                    status = 'too little common motion'
                    break
                ft = np.ascontiguousarray(ts[common])
                x = ins[fixed_frames] - ins[fixed_frames[0]]
                x = np.ascontiguousarray((x - x.mean(axis=0)).T)
                xx = np.vdot(x, x)
                r, o = np.meshgrid(rr, oo, indexing='ij')
                fg = accel.cell_nccs(ref, ft, x, xx, r.ravel(), o.ravel(), tc, per_s).reshape(r.shape)
                if not np.isfinite(fg).all():
                    status = 'undefined common NCC'
                    break
                fg = np.clip(fg, -1, 1)
                prof = fg.max(axis=1)
                wider_r = widen(rw, prof, len(rates), stride)
                wider_o = widen(ow, fg.max(axis=0), len(offsets_ms), o_stride)
                if wider_r == rw and wider_o == ow:
                    def score_rates(new_rates):
                        r, o = np.meshgrid(new_rates, oo, indexing='ij')
                        return accel.cell_nccs(ref, ft, x, xx, r.ravel(), o.ravel(), tc, per_s).reshape(r.shape)

                    support_rates = (float(rr[0]), float(rr[-1]))
                    support_offsets = (float(oo[0]), float(oo[-1]))
                    rr, fg, levels, rate_search = refine_rate_grid(rr, oo, fg, score_rates)
                    rate_search.update(support_rates_ppm=support_rates, support_offsets_ms=support_offsets)
                    prof = fg.max(axis=1)
                    rate = float(np.clip(rr[0] + peak_position(prof) * rate_search['final_step_ppm'], rr[0], rr[-1]))
                    # This entire slice is inside the support-defining box.
                    try:
                        at_rate = accel.cell_nccs(ref, ft, x, xx, np.full(len(oo), rate), oo, tc, per_s)
                    except FloatingPointError:
                        at_rate = None
                    undefined = None if at_rate is None else int(np.count_nonzero(~np.isfinite(at_rate)))
                    if at_rate is None or undefined:
                        rate_search['failures'].append(dict(stage='subgrid', attempted_step_ppm=None,
                            undefined_cells=undefined,
                            reason='floating-point error' if at_rate is None else 'nonfinite NCC'))
                        rate_search['status'] = 'undefined subgrid NCC'
                        # This joint grid point has a defined score on the same frozen samples.
                        i, j = np.unravel_index(np.argmax(fg), fg.shape)
                        rate, offset = float(rr[i]), float(oo[j])
                    else:
                        offset = float(np.clip(oo[0] + peak_position(np.clip(at_rate, -1, 1)) * step_o, oo[0], oo[-1]))
                    fine = dict(rates=rr, offsets=oo, grid=fg)
                    rate_span = plateau_span(prof, rr)
                    off_span = plateau_span(fg.max(axis=0), oo)
                    ellipse = (None if rate_search['status'] == 'minimum step reached' or rate_search['failures']
                               else peak_ellipse(fg, oo, rr))
                    break
                rw, ow = wider_r, wider_o  # rebuild support AND every cell next round
        active = status == 'fitted'
        if not active:
            rate_search['status'] = 'not fitted'
        window = (float(fine['offsets'][0]), float(fine['offsets'][-1])) if active else None
        return _SegmentFit(offset if active else float(d0), rate if active else float('nan'),
                           tc, active, status, rate_search, rate_span, off_span, ellipse,
                           coarse, fine, window, history, levels if active else [])
    return fit_segment, grid


def peak_ellipse(g, offsets, rates):
    """The peak of a segment's NCC on an even grid (``rates`` x ``offsets``) as an ellipse: the quadratic
    a x^2 + b y^2 + c x y + ... (x offset in ms, y rate in ppm) fitted to the connected cells within
    max(ELLIPSE_FIT_DROP, RATE_PLATEAU_TOL) of
    the maximum, and its contour RATE_PLATEAU_TOL below its top: its area (ms x ppm) and tilt (the
    correlation of offset and rate, c / (2 sqrt(a b)): how much a change of the rate moves the best offset),
    and the contour itself (x, y: offsets and rates, closed). None with disjoint near-optimal basins, fewer than 10 cells or no peak."""
    # A single ellipse cannot represent disjoint near-optimal basins. Preserve
    # the landscape and report no ellipse rather than fitting across modes.
    from scipy.ndimage import label
    if not np.isfinite(g).any():
        return None
    z = g - np.max(g[np.isfinite(g)])
    use = np.isfinite(g) & (z >= -max(P.ELLIPSE_FIT_DROP, P.RATE_PLATEAU_TOL))
    if label(use, np.ones((3, 3)))[1] != 1:
        return None
    i, k = np.unravel_index(np.argmax(g), g.shape)
    X, Y = np.meshgrid(offsets - offsets[k], rates - rates[i])
    if use.sum() < 10:
        return None
    x, y = X[use], Y[use]
    a, b, c, d, e, _ = np.linalg.lstsq(np.column_stack([x * x, y * y, x * y, x, y, np.ones_like(x)]), z[use],
                                       rcond=None)[0]
    det = a * b - c * c / 4
    if a >= 0 or b >= 0 or det <= 0:
        return None
    hess = -np.array([[a, c / 2], [c / 2, b]])
    centre = np.linalg.solve(hess, [d / 2, e / 2])
    lam, vec = np.linalg.eigh(hess)
    theta = np.linspace(0, 2 * np.pi, 121)
    u = vec @ (np.sqrt(P.RATE_PLATEAU_TOL / lam)[:, None] * np.array([np.cos(theta), np.sin(theta)])) + centre[:, None]
    return dict(area=float(np.pi * P.RATE_PLATEAU_TOL / np.sqrt(det)), tilt=float(c / (2 * np.sqrt(a * b))),
                x=u[0] + offsets[k], y=u[1] + rates[i])


def peak_margin(ins, omc, corr, fps, sl=None, use=None, ref_use=None):
    """The smallest NCC peak margin over the segments of a correction: per segment, its sensor samples
    (``ins``, matched()) at their corrected times vs ``omc`` at those times
    shifted by every whole-frame lag within +/- MARGIN_RANGE_S, and the margin of the NCC peak over the
    highest NCC at least MARGIN_EXCLUDE_MS from the peak's lag. A small margin means another lag, e.g.
    a gait cycle off, explains the segment almost as well. Only the samples whose corrected time lies
    in the scored frames (``sl``, default scored()), with room for every lag, and that are data
    (``use``, bool per frame; default all) count. Reference validity (``ref_use``)
    is independent; every lag uses the same finite sensor samples whose entire
    query interval stays in one valid reference run. NaN if no segment has more
    than 2 * MARGIN_RANGE_S of them or a defined peak and competing NCC."""
    n, R = len(omc), int(round(P.MARGIN_RANGE_S * fps))
    excl = int(round(P.MARGIN_EXCLUDE_MS * fps / 1000))
    sl = scored(n, fps) if sl is None else sl
    tau = corrected_times(len(ins), fps, corr) * fps                 # in OMC frames
    lags = np.arange(-R, R + 1)
    U = P.REFERENCE_UPSAMPLE
    valid = np.isfinite(omc.reshape(n, -1)).all(axis=1)
    if ref_use is not None:
        valid &= ref_use
    dense = sigproc.supported_reference(omc, fps, valid)
    dense_ch = np.ascontiguousarray(dense.reshape(len(dense), -1).T)
    gpu = accel.device() == 'cuda'
    ref = accel.reference(dense_ch) if gpu else None
    margins = []
    for a, b in corr['segs']:
        q = tau[a:b]
        keep = (q >= max(sl.start, R)) & (q < min(sl.stop, n - R) - 1)
        keep &= np.isfinite(ins[a:b]).all(axis=1)
        keep &= sigproc.common_reference_support(q / fps, 0., [0., 0.],
                                                 lags[[0, -1]] * 1000 / fps, valid, fps)
        if use is not None:
            keep &= use[a:b]
        if keep.sum() <= 2 * R:
            continue
        x = ins[a:b][keep]
        x = np.ascontiguousarray((x - x.mean(axis=0)).T)          # channel-major, as in correct()
        xx, m = np.vdot(x, x), x.shape[1]
        if xx == 0:
            continue
        if gpu:
            # each lag a cell of the correction search: rate 0, offset the lag
            r = accel.cell_nccs(ref, q[keep] / fps, x, xx, np.zeros(len(lags)), lags * 1000 / fps, 0.0, fps * U)
        else:
            # A whole-frame lag keeps each sample's interpolation fraction: omc at q - lag lies between
            # the dense grid's points k - lag * U and k + 1 - lag * U.
            k = np.floor(q[keep] * U).astype(np.intp)
            f = q[keep] * U - k
            y = np.empty_like(x)
            r = np.empty(len(lags))
            for j, lag in enumerate(lags):
                for c in range(len(y)):
                    lo = dense_ch[c, k - lag * U]
                    y[c] = lo + f * (dense_ch[c, k + 1 - lag * U] - lo)
                ys = y.sum(axis=1)
                r[j] = np.vdot(x, y) / np.sqrt(xx * (np.vdot(y, y) - np.vdot(ys, ys) / m))
        defined = np.isfinite(r)
        if not defined.any():
            continue
        p = int(np.argmax(np.where(defined, r, -np.inf)))
        far = defined & (np.abs(lags - lags[p]) >= excl)
        if far.any():
            margins.append(float(r[p] - r[far].max()))
    return min(margins) if margins else float('nan')


def warp(x, fps, corr, grid=None):
    """A sensor series (1-D or (n, channels)) on the OMC time base. Each segment's samples (sensor time
    t) belong at OMC time t - d(t), d(t) = the segment's offset + rate * (t - the segment's centre). OMC
    frames no segment maps to stay NaN: after a data loss the sensor has no samples for the lost time
    (none are made up); where segments overlap, the later one wins.

    Linear interpolation between the samples low-passes: it flattens impact peaks narrower than a
    frame, so only for series low-passed well below that already (the Newton check's forces; unfiltered
    only for display). ``grid`` optionally supplies a different reference grid in
    the same time origin, e.g. native mocap frames for a Newton check."""
    grid = np.arange(len(x)) / fps if grid is None else np.asarray(grid)
    return resampling.on_grid(x, corrected_times(len(x), fps, corr), corr['segs'], grid)


def segment_rates(corr):
    """Per segment of a correction (correct()) the rate (ppm) its d(t) runs at: its own, 0 for an inactive
    one (no rate: its offset holds)."""
    return [r if np.isfinite(r) else 0.0 for r in corr['rates']]


def corrected_times(n, fps, corr):
    """Per sensor frame, the OMC time (s) its sample belongs at: t - d(t), d(t) = the segment's offset +
    its rate * (t - the segment's centre)."""
    t = np.arange(n) / fps
    tau = np.empty(n)
    for (a, b), d0, tc, rate in zip(corr['segs'], corr['offsets'], corr['centres'], segment_rates(corr)):
        tau[a:b] = t[a:b] - d0 / 1000 - rate * 1e-6 * (t[a:b] - tc)
    return tau


def line_at(corr, j, c):
    """The offset (ms) segment j of a correction's line (its offset at its centre and its rate) has at time c (s)."""
    return corr['offsets'][j] + segment_rates(corr)[j] * 1e-3 * (c - corr['centres'][j])


def merged_centre(corr, segs):
    """Where the segments ``segs`` (indices) of a correction hold their offset once merged: their centres
    weighted by their lengths."""
    lens = [corr['segs'][k][1] - corr['segs'][k][0] for k in segs]
    return sum(corr['centres'][k] * n for k, n in zip(segs, lens)) / sum(lens)


def merge_drift(tests, breakpoints, shifts, fit, *, compare=None, comparisons=None):
    """The breakpoints that are a change of rate only, merged. The breakpoint search gives each segment a
    constant shift, so over a long take a steady clock drift alone can pass its tests (each half its own
    shift); the correction then fits each segment's rate and the two lines meet. A breakpoint whose step
    (breakpoint_steps()) is below MERGE_MAX_STEP_MS, and without which the corrected NCC drops by no more
    than MERGE_MAX_NCC_LOSS, is dropped; smallest step first, until none qualifies. The merged segment is
    searched around its longer part's line at the merged segment's centre (merged_centre()): with a drift, its
    offset there is off the longer part's own by the rate times the distance of the centres, which can lie
    beyond the offsets searched. ``fit(breakpoints, shifts)`` is the pair's correction as a tuple (corr
    (correct()), its corrected NCC, ...). The tests (find_breakpoints()) of the dropped breakpoints are
    marked as not accepted. ``compare(first, second)`` supplies common-support NCCs and a status;
    incomparable candidates cannot replace the current model. ``comparisons`` collects decision records.
    Omitting compare retains the scalar-score callback interface for compatibility.
    Returns the breakpoints, shifts and fit kept."""
    best = fit(breakpoints, shifts)
    while breakpoints:
        corr = best[0]
        steps = breakpoint_steps(corr)
        for k in sorted(range(len(steps)), key=lambda k: abs(steps[k])):
            if abs(steps[k]) >= P.MERGE_MAX_STEP_MS:
                return breakpoints, shifts, best
            (a0, b0), (a1, b1) = corr['segs'][k], corr['segs'][k + 1]
            longer = k if b0 - a0 >= b1 - a1 else k + 1
            merged = (breakpoints[:k] + breakpoints[k + 1:],
                      shifts[:k] + [line_at(corr, longer, merged_centre(corr, (k, k + 1)))] + shifts[k + 2:])
            trial = fit(*merged)
            comparison = (compare(best, trial) if compare is not None else
                          dict(status='ok', ncc=[best[1], trial[1]]))
            accepted = bool(comparison['status'] == 'ok'
                            and comparison['ncc'][0] - comparison['ncc'][1] <= P.MERGE_MAX_NCC_LOSS)
            if comparisons is not None:
                comparisons.append(dict(comparison, stage='merge', order=['current', 'merged'],
                                        breakpoint_s=float(breakpoints[k][0]),
                                        max_ncc_loss=float(P.MERGE_MAX_NCC_LOSS), accepted=accepted))
            if accepted:
                for test in tests:
                    if test[3] == breakpoints[k][0]:
                        test[5] = False
                (breakpoints, shifts), best = merged, trial
                break
        else:
            break
    return breakpoints, shifts, best


def misfit_check(tests, breakpoints, shifts, best, fit, *, compare=None, comparisons=None):
    """The breakpoints left after merge_drift() (``best``: their fit) against none: the pair as one segment,
    searched around the longest segment's line at the take's centre. They are kept when they remove at least
    MIN_MISFIT_REMOVED of the misfit 1 - NCC of the one segment (a drift is taken up by the rate in either, a step
    only by the segments); otherwise the one segment is used and their tests are marked as not accepted.
    A perfect one-segment fit has no misfit to remove and rejects the breakpoints.
    ``fit`` as in merge_drift(). Returns the breakpoints, shifts and fit used, and the check: the NCC of the one
    segment and of the segments on common support, the misfit removed and whether they are kept
    (None without breakpoints). An insufficient/undefined common comparison keeps the current segmented model.
    Omitting compare retains the scalar-score callback interface for compatibility."""
    if not breakpoints:
        return breakpoints, shifts, best, None
    corr = best[0]
    longest = max(range(len(corr['segs'])), key=lambda k: corr['segs'][k][1] - corr['segs'][k][0])
    one_shift = [line_at(corr, longest, merged_centre(corr, range(len(corr['segs']))))]
    one = fit([], one_shift)
    comparison = (compare(one, best) if compare is not None else
                  dict(status='ok', ncc=[one[1], best[1]]))
    single, segmented = comparison['ncc']
    if comparison['status'] == 'ok':
        removed = 0.0 if single >= 1 else 1 - (1 - segmented) / (1 - single)
        check = dict(single=float(single), segmented=float(segmented), removed=float(removed),
                     kept=bool(single < 1 and removed >= P.MIN_MISFIT_REMOVED))
    else:
        check = dict(single=float(single), segmented=float(segmented), removed=float('nan'),
                     kept=True, status=comparison['status'])
    if comparisons is not None:
        comparisons.append(dict(comparison, stage='misfit', order=['single', 'segmented'],
                                min_misfit_removed=float(P.MIN_MISFIT_REMOVED),
                                removed=check['removed'], kept=check['kept']))
    if check['kept']:
        return breakpoints, shifts, best, check
    for test in tests:
        test[5] = False
    return [], one_shift, one, check


def residual_breakpoints(ins, ref_at, use, fps, to_time):
    """The breakpoint search (find_breakpoints()) once more, on a pair as corrected: the sensor samples
    ``ins`` against the reference at their corrected times (``ref_at``, NaN beyond the recording), over the
    frames ``use``; what it still finds, the correction did not take up (e.g. a step below the first
    search's thresholds). Returns its tests and breakpoints (time, step of the search shifts ms), their
    times by ``to_time`` (sensor time s -> the time axis they are drawn on)."""
    tests, breakpoints, _ = find_breakpoints(ins, bridge_gaps(ref_at), fps, use=use,
                                           ref_use=np.isfinite(ref_at).all(axis=1))
    return dict(tests=[[depth, to_time(tk), gain, float(to_time(tb)), gb, ok] for depth, tk, gain, tb, gb, ok in tests],
                breakpoints=[(float(to_time(ts)), d2 - d1) for ts, d1, d2, _ in breakpoints])


def breakpoint_steps(r):
    """The step (ms) at each breakpoint of a pair's correction: the jump of d(t) at its time tb, each side's
    line taken there from its offset d at its centre c and its rate: d[k+1] + rate[k+1] * (tb - c[k+1]) -
    (d[k] + rate[k] * (tb - c[k]))."""
    d, c, rate = r['offsets'], r['centres'], segment_rates(r)
    line = lambda k, tb: d[k] + rate[k] * 1e-3 * (tb - c[k])
    return [line(k + 1, tb) - line(k, tb) for k, tb in enumerate(r['cut_times'])]


def breakpoint_gaps(r):
    """Per breakpoint of a pair's correction, (start, end) in s between the corrected times of the last
    sample before it and the first after it: the stretch the step left without data (a gap for a
    negative step), or with the two segments overlapping (a positive one). The corrected curve is drawn
    at these times, so the band meets its ends."""
    tau = r['tau']
    return [tuple(sorted((tau[a - 1], tau[a]))) for a, _ in r['segs'][1:]]


def pairs():
    """The pairs with breakpoints and a correction: per foot, then per site of the audit (P.XSENS_SITES)."""
    return FEET + P.XSENS_SITES


def rates_of(name):
    """The rate grid a pair is searched over (ppm): CORR_RATES_PPM for a foot, SITE_RATES_PPM for a site."""
    return P.SITE_RATES_PPM if name in P.XSENS_SITES else P.CORR_RATES_PPM


def quality_flags(r):
    """The quality flags of a pair's correction ``r`` (correct() with 'ncc' and 'margin'), by the config's quality
    section: the corrected NCC or the NCC peak margin low, an active segment's rate plateau reaching an end of
    its grid, an offset plateau reaching the correction offset grid's end, or a segment's offset
    within quality.shift_edge_s of the breakpoint search's range."""
    flags = []
    from .reporting import decision
    if not decision(r)[1] >= P.QUALITY_MIN_NCC:
        flags.append('low NCC')
    if not r['margin'] >= P.QUALITY_MIN_MARGIN:
        flags.append('small margin')
    if any(s is not None and s[2] for s in r['rate_spans']):
        flags.append('rate at grid end')
    if any(s['status'] == 'minimum step reached' for s in r.get('rate_search', ())):
        flags.append('rate grid unresolved')
    if any(s.get('failures') for s in r.get('rate_search', ())):
        flags.append('rate refinement undefined')
    if any(s is not None and s[2] for s in r.get('offset_spans', ())):
        flags.append('offset at grid end')
    if any(abs(d) > (P.CP_MAX_SHIFT_S - P.QUALITY_SHIFT_EDGE_S) * 1000 for d in r['offsets']):
        flags.append('offset near search edge')
    return flags
