"""The breakpoint search and the per-segment correction of a pair (sensor vs reference): see the
Breakpoints and Correction sections of the package docstring."""

from dataclasses import dataclass

import numpy as np

from . import accel, resampling, sigproc
from . import legacy_costs as _legacy_costs
from . import params as P
from .sigproc import FEET, bridge_gaps, scored

# Objective aliases used by tests and direct callers.
CumulativeCosts = _legacy_costs.CumulativeCosts
coarse_ncc_costs = _legacy_costs.coarse_ncc_costs

SELECTION_POLICY = (
    'Merge/misfit compares each candidate pair on the intersection of its original decision masks, '
    'excluding non-finite sensor/reference values. Both NCCs use the same sensor frames, with '
    'channel demeaning on that common set. It needs at least max(2, ceil(breakpoints.min_common_s * fps)) '
    'frames. Insufficient support or undefined NCC leaves the current model unchanged. Candidate fits '
    'retain their estimation samples; reporting guards are not used for selection. When a merge or the '
    'one-segment misfit model is refitted, its entering shift is re-searched as that interval\'s constant '
    'integer lag by NCC, not extrapolated from an adjacent segment\'s fitted line. A boundary is '
    'dropped when either adjacent fitted segment is inactive, has weak motion, or, if active, has a '
    'rate plateau at a search-grid end; a higher corrected NCC cannot make an unidentified fit evidence '
    'of a timing change. After both members of a complementary pair are selected, a confirmed boundary '
    'without a partner within breakpoints.reaccept_window_s on the other member re-accepts that member\'s '
    'strongest rejected candidate in the same window; the confirmed boundary is the evidence, so the gates '
    'are not re-run and the misfit verdict is recorded without removing it. '
    'decision_metrics records selection_comparisons: both scores, own-support scores, frame counts, '
    'half-open support_runs on the sensor evaluation grid, native_frame_origin for padded grids, '
    'and the accept/retain decision.')


def breakpoint_costs(ins, omc, fps, sl=None, use=None, ref_use=None):
    """Real-pair lag proposals and common-sample split checks; fine correction freezes its own real-pair support.
    A candidate cut is nominated only with enough common support adjacent to it on each side
    (breakpoints.local_support_fraction of min_common_s)."""
    sl = sigproc.breakpoint_scored(len(ins), fps) if sl is None else sl
    valid = np.isfinite(omc).all(axis=1)
    edge = sigproc.breakpoint_scored(len(omc), fps)
    valid[:edge.start] = False
    valid[edge.stop:] = False
    if ref_use is not None:
        valid &= ref_use
    x, y = (np.ascontiguousarray(v.T) for v in (ins[sl], omc))
    return accel.breakpoint_costs(x, y, sl.start, None if use is None else use[sl], valid,
                                 max(2, int(np.ceil(P.CP_MIN_COMMON_S * fps))),
                                 P.CP_LOCAL_SUPPORT_FRACTION)


def find_breakpoints(ins, omc, fps, sl=None, use=None, ref_use=None, details=None):
    """NCC lag proposals on real pairs, accepted by common-sample SSE gain.

    Search samples omit filter edges only; sensor and reference masks are
    independent. Reference queries may cross a sensor-side boundary. Each split
    freezes the pairs valid for its NCC-nominated whole and piecewise models,
    then refits the SSE null only among lags covering that entire sample set.
    A cut is nominated only where both side lags have enough common support in
    the window adjacent to it (breakpoints.local_support_fraction of min_common_s),
    so the location is not placed inside a sampling gap.
    The side-NCC checks use the same common samples. Correction freezes support in each fine box;
    metrics use their separately documented reporting windows.
    ``details`` (an optional list) receives, for every test in order, the two side lags its best
    cut nominated: they materialise a rejected candidate after selection.
    """
    sl = sigproc.breakpoint_scored(len(ins), fps) if sl is None else sl
    lo, hi = sl.start, sl.stop
    sensor_valid = np.isfinite(ins).all(axis=1)
    if use is not None:
        sensor_valid &= use
    if hi-lo < P.MIN_SEARCH_S*fps or sensor_valid[sl].sum() < max(2, int(np.ceil(P.CP_MIN_COMMON_S*fps))):
        return [], [], [0.0]
    costs = breakpoint_costs(ins, omc, fps, sl, use, ref_use)
    return binary_segmentation(costs, costs.side_ncc, hi - lo,
                               (lo + np.arange(hi - lo + 1)) / fps, fps, details=details)


def best_constant_shift(ins, omc, fps, sl=None, use=None, ref_use=None):
    """Whole-frame NCC lag on real pairs, with the breakpoint search's minimum overlap."""
    sl = sigproc.breakpoint_scored(len(ins), fps) if sl is None else sl
    return breakpoint_costs(ins, omc, fps, sl, use, ref_use).best(
        0, int(round(P.CP_MAX_SHIFT_S * fps)), 0, sl.stop - sl.start) * 1000 / fps


def binary_segmentation(costs, side_ncc, L, t, fps, details=None):
    """Any number of breakpoints; ``costs`` supplies common-sample split gains and final lags (BreakpointCosts)
    over the L frames (at times ``t``, L + 1 values),
    ``side_ncc(a, b, s)`` the selected side NCC on its common evaluation samples.

    In a segment, each candidate side selects its NCC-maximizing shift. A cut is eligible only when each
    side's nominated shift has at least CP_LOCAL_SUPPORT_FRACTION of its min_common_s-long window adjacent
    to the cut as common samples, so a cut inside a sampling gap is not nominated. The gain curve is
    median-filtered with a centre-anchored window of CP_MEDIAN_WINDOW_S, and the selected cut is the
    midpoint of the first plateau of exactly equal filtered maxima. That cut is a breakpoint when its
    unfiltered gain removes >= CP_MIN_GAIN of the minimum constant-lag SSE on the same frozen sample set,
    the shift jumps by >= CP_MIN_SHIFT_MS, both sides are >= CP_MIN_SPLIT_S long and both reach an
    NCC >= CP_MIN_SIDE_NCC at their best shift (a smaller residual alone can also be a waveform the shift
    does not explain); then both sides are searched again.
    Shifts are searched within +/- CP_MAX_SHIFT_S of the segment's own center: 0 for the whole take,
    then the best shift its side had in the parent's split, so breakpoints can add up beyond that range.
    Finally every segment is refitted around its shift and breakpoints whose neighbouring shifts differ
    by < CP_MIN_SHIFT_MS are dropped (a merged segment's constant lag is re-searched around its longer
    part's shift).
    Returns the tests (depth, times, removed fraction over the segment, best time, its removed
    fraction, accepted), the breakpoints (time s, shift before ms, shift after ms, removed fraction) and
    the best shift (ms) of each final segment, also when there is no breakpoint. ``details`` receives,
    parallel to ``tests``, each test's nominated side lags (before, after)."""
    m = int(round(P.CP_MAX_SHIFT_S * fps))
    seg = int(round(P.CP_MIN_SPLIT_S * fps))
    # Odd frame window nearest the configured duration; 0 leaves the raw curve.
    median_half = max(0, int(P.CP_MEDIAN_WINDOW_S * fps / 2 + 0.5))
    ms = lambda s: s * 1000 / fps

    tests, gains, center_at, todo = [], {}, {0: 0}, [(0, L, 0, 1)]
    while todo:
        a, b, center, depth = todo.pop(0)
        if b - a < 2 * seg:
            continue
        k = np.arange(a + seg, b - seg + 1)
        gain, s1, s2, j = costs.split(center, m, a, b, k, median_half)
        if details is not None:
            details.append((int(s1), int(s2)))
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


def correct(ins, omc, breakpoints, shifts, fps, sl=None, rates=None, use=None, ref_use=None, *,
            sensor_motion=None, reference=None, motion=None, locations=True):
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
    marks real reference samples when the reference is built here. A prepared
    ``reference`` already carries its construction and query masks; ``ref_use``
    then only affects diagnostics outside this function. A sensor segment does
    not bound reference queries. The reference is cubic within each valid run,
    never through a gap.
    Coarse cells and fine common samples require CP_MIN_COMMON_S seconds of samples.
    Reference derivatives and activity are computed within valid runs only.
    Physical motion does not discard a finite segment, but the later selection
    drops breakpoints adjacent to weak motion (identifiability_gate()).
    Optional sensor_motion supplies physical evidence without gating a fit.
    ``locations=False`` skips the per-breakpoint location profile for
    exploratory candidate fits; the selected map should profile it once.
    Uncomputable segments keep their entering search shift and have no fitted rate or
    uncertainty. ``fit_status`` explains why; search.support records box sizes
    and sample counts. Returns the existing correction fields and search grids
    (rates x absolute offsets in ms), plus these diagnostics.
    """
    n = len(ins)
    cuts = [0] + [int(round(ts * fps)) for ts, *_ in breakpoints] + [n]
    segs = list(zip(cuts, cuts[1:]))
    if len(shifts) != len(segs):
        raise ValueError('correct() needs one entering shift per segment')
    fit_segment, grid = _segment_fitter(ins, omc, fps, sl, rates, use, ref_use,
        sensor_motion=sensor_motion, reference=reference, motion=motion)
    fitted = [fit_segment(a, b, shift) for (a, b), shift in zip(segs, shifts)]
    search = dict(coarse_steps=(grid.coarse_step, P.CORR_OFFSETS_MS.coarse_step),
                  coarse=[s.coarse for s in fitted], fine=[s.fine for s in fitted],
                  offset_windows=[s.offset_window for s in fitted], support=[s.support for s in fitted],
                  rate_levels=[s.rate_levels for s in fitted])
    result = dict(segs=segs, cut_times=[a / fps for a, _ in segs[1:]], offsets=[s.offset for s in fitted],
                entering_offsets=list(shifts),
                centre_weight_sums=[s.weight_sum for s in fitted],
                centre_weighted_time_sums=[s.weighted_time_sum for s in fitted],
                rates=[s.rate for s in fitted], centres=[s.centre for s in fitted],
                active=[s.active for s in fitted], fit_status=[s.status for s in fitted],
                motion_evidence=[s.motion_evidence for s in fitted],
                rate_search=[s.rate_search for s in fitted],
                fine_samples=[s.support[-1]['samples'] if s.support else None for s in fitted],
                rate_spans=[s.rate_span for s in fitted],
                rate_widths=[s.rate_span[1] - s.rate_span[0] if s.rate_span else float('inf') for s in fitted],
                offset_spans=[s.offset_span for s in fitted], ellipses=[s.ellipse for s in fitted], search=search)
    result['breakpoint_locations'] = (breakpoint_locations(ins, omc, fps, result, sl=sl,
        use=use, ref_use=ref_use, reference=reference) if locations else [])
    return result


def breakpoint_locations(sensor, reference_values, fps, correction, *, sl=None, use=None,
                         ref_use=None, reference=None):
    """Profile each retained cut with the two fitted lines held fixed.

    Every candidate uses the SAME original observations, valid under both line
    queries. Prefix moments compute multichannel NCC for all frame-boundary cuts.
    This diagnostic does not refit, move or veto a map. Its NCC plateau is a
    sensitivity measure, not a statistical confidence interval.
    """
    if len(correction['segs']) < 2:
        return []
    n = len(sensor)
    sensor = np.asarray(sensor).reshape(n, -1)
    valid_sensor = np.isfinite(sensor).all(axis=1)
    if use is not None:
        valid_sensor &= use
    allowed = np.zeros(n, bool)
    allowed[sigproc.scored(n, fps) if sl is None else sl] = True
    valid_sensor &= allowed
    prepared = (sigproc.CubicReference.from_samples(reference_values, fps, ref_use).guard(edge_s=P.EDGE_S)
                if reference is None else reference)
    minimum = max(2, int(np.ceil(P.CP_MIN_COMMON_S*fps)))
    side = int(np.ceil(P.CP_MIN_SPLIT_S*fps))
    out = []
    for k, ((a, cut), (_, b)) in enumerate(zip(correction['segs'], correction['segs'][1:])):
        item = dict(frame=int(cut), frame_origin=0, fps=float(fps),
            basis='fixed adjacent lines; identical original observations under both queries',
            ncc_tolerance=float(P.RATE_PLATEAU_TOL), status='insufficient common support',
            plateau_frames=None, width_s=None, support_frames=0)
        frames = np.arange(a, b)
        times = frames/fps
        ys = [prepared.at(times-line_at(correction, j, times)/1000).reshape(len(frames), -1)
              for j in (k, k+1)]
        common = valid_sensor[frames] & np.isfinite(ys[0]).all(axis=1) & np.isfinite(ys[1]).all(axis=1)
        item['support_frames'] = int(common.sum())
        cuts = np.arange(a+side, b-side+1)
        if not len(cuts) or common.sum() < 2*minimum:
            out.append(item); continue
        x = np.where(common[:, None], sensor[frames], 0.)
        y0, y1 = [np.where(common[:, None], y, 0.) for y in ys]
        prefix = lambda v: np.concatenate([np.zeros((1, v.shape[1])), np.cumsum(v, axis=0)])
        count = np.r_[0, np.cumsum(common)]
        indices = cuts-a
        eligible = (count[indices] >= minimum) & (count[-1]-count[indices] >= minimum)
        # Samples and x moments never depend on a cut; only y and xy switch lines.
        sums = lambda v0, v1: prefix(v0)[indices] + prefix(v1)[-1] - prefix(v1)[indices]
        sy, syy, sxy = sums(y0, y1), sums(y0*y0, y1*y1), sums(x*y0, x*y1)
        total = count[-1]
        sx = x.sum(axis=0)
        vx = np.sum(x*x)-np.sum(sx*sx)/total
        vy = syy.sum(axis=1)-np.sum(sy*sy, axis=1)/total
        covariance = sxy.sum(axis=1)-np.sum(sy*sx, axis=1)/total
        with np.errstate(invalid='ignore', divide='ignore'):
            scores = covariance/np.sqrt(vx*vy)
        scores[~eligible] = np.nan
        if not np.isfinite(scores).any():
            item['status'] = 'undefined common NCC'; out.append(item); continue
        peak = float(np.nanmax(scores))
        near = np.isfinite(scores) & (scores >= peak-P.RATE_PLATEAU_TOL)
        # Keep disconnected alternatives visible, rather than bridging a valley.
        runs = [[int(cuts[i]), int(cuts[i+length-1])] for i, length in sigproc.runs(near)]
        chosen = np.flatnonzero(cuts == cut)
        selected = float(scores[chosen[0]]) if len(chosen) else float('nan')
        width = (runs[-1][1]-runs[0][0])/fps
        resolved = len(runs) == 1 and runs[0][0] <= cut <= runs[0][1] and runs[0][1]-runs[0][0] <= 1
        item.update(status='frame resolved' if resolved else 'uncertain', plateau_frames=runs,
            width_s=float(width), selected_ncc=selected, peak_ncc=peak)
        out.append(item)
    return out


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
    motion_evidence: dict
    weight_sum: float
    weighted_time_sum: float


def _segment_fitter(ins, omc, fps, sl, rates, use, ref_use, *, sensor_motion=None, reference=None, motion=None):
    """Prepare immutable pair inputs, then fit one segment at a time.

    Each segment owns its support history and diagnostics. Local grid refinement
    remains inside that segment's original frozen box.
    """
    n = len(ins)
    t = np.arange(n) / fps
    sl = sigproc.breakpoint_scored(n, fps) if sl is None else sl
    sensor = np.isfinite(ins).all(axis=1)
    if use is not None:
        sensor &= use
    prepared = (sigproc.CubicReference.from_samples(omc, fps, ref_use).guard(edge_s=P.EDGE_S)
                if reference is None else reference)
    valid = prepared.valid
    grid = P.CORR_RATES_PPM if rates is None else rates
    rates, offsets_ms = grid.values, P.CORR_OFFSETS_MS.values
    nominal_valid = prepared.query_valid(t)
    w, activity = reference_motion(omc, fps, nominal_valid)
    moving = activity > P.MIN_EXCITATION
    if sensor_motion is not None:
        sensor_motion = np.asarray(sensor_motion, bool)
        if sensor_motion.shape != (n,):
            raise ValueError('sensor_motion must have one value per sensor frame')
        moving &= sensor_motion
    # Supplied ref_use defines knots; fitting-internal query guards only restrict queries.
    ref = accel.reference(prepared)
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
            rates[cr.ravel()], d0 + offsets_ms[co.ravel()], tc, valid, min_samples).reshape(cr.shape)
        coarse = dict(rates=rates[coarse_rows], offsets=d0 + offsets_ms[coarse_cols], grid=cg)
        history, fine, rate_span, off_span, ellipse = [], None, None, None, None
        levels = []
        rate_search = dict(initial_step_ppm=step_r, final_step_ppm=None, refinements=0,
                           plateau_points=None, status='not fitted', failures=[])
        status = 'fitted'
        motion_evidence = dict(status='ok', active_s=float(moving[fr].sum()/fps),
                               minimum_s=float(P.MIN_ACTIVE_S), basis='reference activity')
        if motion is not None:
            motion_evidence.update(motion.describe(fr, fps))
        if motion_evidence['active_s'] < P.MIN_ACTIVE_S:
            motion_evidence['status'] = 'weak motion'
        if not np.isfinite(cg).any():
            status = 'cannot_normalize' if not sensor.any() or not prepared.valid.any() else 'undefined coarse NCC'
        else:
            rw = box(coarse_rows, cg.max(axis=1), len(rates), stride)
            ow = box(coarse_cols, cg.max(axis=0), len(offsets_ms), o_stride)
            while True:
                rr, oo = rates[rw[0]:rw[1] + 1], d0 + offsets_ms[ow[0]:ow[1] + 1]
                common = prepared.common_support(ts, tc, rr, oo)
                fixed_frames = fr[common]
                history.append(dict(rates=(float(rr[0]), float(rr[-1])),
                                    offsets=(float(oo[0]), float(oo[-1])),
                                    samples=int(common.sum()), sensor_samples=int(len(fr))))
                if common.sum() < min_samples:
                    status = 'insufficient common samples'
                    break
                motion_evidence['common_active_s'] = float(moving[fixed_frames].sum()/fps)
                if motion is not None:
                    motion_evidence['common_active_s'] = motion.describe(fixed_frames, fps)['active_s']
                if motion_evidence['common_active_s'] < P.MIN_ACTIVE_S:
                    motion_evidence['status'] = 'weak motion'
                ft = np.ascontiguousarray(ts[common])
                x = ins[fixed_frames] - ins[fixed_frames[0]]
                x = np.ascontiguousarray((x - x.mean(axis=0)).T)
                xx = np.vdot(x, x)
                r, o = np.meshgrid(rr, oo, indexing='ij')
                fg = accel.cell_nccs(ref, ft, x, xx, r.ravel(), o.ravel(), tc).reshape(r.shape)
                if not np.isfinite(fg).all():
                    if np.isfinite(fg).any():
                        i, j = np.unravel_index(np.argmax(np.where(np.isfinite(fg), fg, -np.inf)), fg.shape)
                        rate, offset = float(rr[i]), float(oo[j])
                        fine = dict(rates=rr, offsets=oo, grid=fg)
                        rate_search.update(status='undefined common cells',
                            failures=[dict(stage='common', undefined_cells=int((~np.isfinite(fg)).sum()),
                                           attempted_step_ppm=None, reason='nonfinite NCC')])
                    else:
                        status = 'undefined common NCC'
                    break
                fg = np.clip(fg, -1, 1)
                prof = fg.max(axis=1)
                wider_r = widen(rw, prof, len(rates), stride)
                wider_o = widen(ow, fg.max(axis=0), len(offsets_ms), o_stride)
                if wider_r == rw and wider_o == ow:
                    def score_rates(new_rates):
                        r, o = np.meshgrid(new_rates, oo, indexing='ij')
                        return accel.cell_nccs(ref, ft, x, xx, r.ravel(), o.ravel(), tc).reshape(r.shape)

                    support_rates = (float(rr[0]), float(rr[-1]))
                    support_offsets = (float(oo[0]), float(oo[-1]))
                    rr, fg, levels, rate_search = refine_rate_grid(rr, oo, fg, score_rates)
                    rate_search.update(support_rates_ppm=support_rates, support_offsets_ms=support_offsets)
                    prof = fg.max(axis=1)
                    rate = float(np.clip(rr[0] + peak_position(prof) * rate_search['final_step_ppm'], rr[0], rr[-1]))
                    # This entire slice is inside the support-defining box.
                    try:
                        at_rate = accel.cell_nccs(ref, ft, x, xx, np.full(len(oo), rate), oo, tc)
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
        if active and motion is not None:
            query = t[fr]-offset/1000-rate*1e-6*(t[fr]-tc)
            motion_evidence.update(motion.describe(fr, fps, query))
            if history:
                common_frames = fr[prepared.common_support(ts, tc, history[-1]['rates'], history[-1]['offsets'])]
                query = t[common_frames]-offset/1000-rate*1e-6*(t[common_frames]-tc)
                motion_evidence['common_active_s'] = motion.describe(common_frames, fps, query)['active_s']
            motion_evidence['status'] = ('weak motion' if min(motion_evidence['active_s'],
                motion_evidence.get('common_active_s', motion_evidence['active_s'])) < P.MIN_ACTIVE_S else 'ok')
        if not active:
            rate_search['status'] = 'not fitted'
        window = (float(fine['offsets'][0]), float(fine['offsets'][-1])) if active else None
        return _SegmentFit(offset if active else float(d0), rate if active else float('nan'),
                           tc, active, status, rate_search, rate_span, off_span, ellipse,
                           coarse, fine, window, history, levels if active else [], motion_evidence,
                           float(ws.sum()), float(np.dot(ws, ts)))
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


def peak_margin(ins, omc, corr, fps, sl=None, use=None, ref_use=None, *, reference=None):
    """The smallest NCC peak margin over the segments of a correction: per segment, its sensor samples
    (``ins``, matched()) at their corrected times vs ``omc`` at those times
    shifted by every whole-frame lag within +/- MARGIN_RANGE_S, and the margin of the NCC peak over the
    highest NCC at least MARGIN_EXCLUDE_MS from the peak's lag. A small margin means another lag, e.g.
    a gait cycle off, explains the segment almost as well. Only the samples whose corrected time lies
    in the scored frames (``sl``, default scored()), with room for every lag, and that are data
    (``use``, bool per frame; default all) count. Reference validity (``ref_use``)
    is independent; every lag uses the same finite sensor samples whose entire
    query interval stays in one valid reference run. NaN without min_common_s
    of samples or a defined peak and competing NCC. ``ref_use`` constructs the
    reference only when ``reference`` is None; a prepared reference already
    carries its masks."""
    if not corr['segs']:
        return float('nan')
    n, R = len(omc), int(round(P.MARGIN_RANGE_S * fps))
    excl = int(round(P.MARGIN_EXCLUDE_MS * fps / 1000))
    sl = scored(n, fps) if sl is None else sl
    tau = corrected_times(len(ins), fps, corr) * fps                 # in OMC frames
    lags = np.arange(-R, R + 1)
    prepared = (sigproc.CubicReference.from_samples(omc, fps, ref_use).guard(edge_s=P.EDGE_S)
                if reference is None else reference)
    ref = accel.reference(prepared)
    margins = []
    for a, b in corr['segs']:
        q = tau[a:b]
        keep = (np.arange(a, b) >= sl.start) & (np.arange(a, b) < sl.stop)
        keep &= np.isfinite(ins[a:b]).all(axis=1)
        keep &= prepared.common_support(q/fps, 0., [0., 0.], lags[[0, -1]]*1000/fps)
        if use is not None:
            keep &= use[a:b]
        if keep.sum() < max(2, int(np.ceil(P.CP_MIN_COMMON_S*fps))):
            continue
        x = ins[a:b][keep]
        x = np.ascontiguousarray((x - x.mean(axis=0)).T)          # channel-major, as in correct()
        xx = np.vdot(x, x)
        if xx == 0:
            continue
        # Each lag is a cell of the same exact cubic correction objective.
        r = accel.cell_nccs(ref, q[keep] / fps, x, xx, np.zeros(len(lags)),
                            lags * 1000 / fps, 0.0)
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
    """Use the exact derivative moments that anchor a combined fit on the same inputs."""
    segs = list(segs)
    if 'centre_weight_sums' in corr:
        weight = sum(corr['centre_weight_sums'][k] for k in segs)
        if weight > 0:
            return sum(corr['centre_weighted_time_sums'][k] for k in segs)/weight
    lens = [corr['segs'][k][1] - corr['segs'][k][0] for k in segs]
    return sum(corr['centres'][k] * n for k, n in zip(segs, lens)) / sum(lens)


def fallback_shift(corr, segs, whole_shift=None):
    """The entering offset (ms) of a merged or one-segment model.

    With ``whole_shift``, re-search the merged interval's constant integer lag
    by real-pair NCC (best_constant_shift()) between the first segment's start
    and the last segment's end. Otherwise retain the historical anchor: the
    longer part's fitted line at the merged centre, which can lie beyond the
    offsets searched when the rate is large.
    """
    segs = list(segs)
    if whole_shift is not None:
        a, b = int(corr['segs'][segs[0]][0]), int(corr['segs'][segs[-1]][1])
        value = whole_shift(a, b)
        if value is not None and np.isfinite(value):
            return float(value)
    longest = max(segs, key=lambda k: corr['segs'][k][1] - corr['segs'][k][0])
    return line_at(corr, longest, merged_centre(corr, segs))


def merge_drift(tests, breakpoints, shifts, fit, *, compare=None, comparisons=None, whole_shift=None):
    """The breakpoints that are a change of rate only, merged. The breakpoint search gives each segment a
    constant shift, so over a long take a steady clock drift alone can pass its tests (each half its own
    shift); the correction then fits each segment's rate and the two lines meet. A breakpoint whose step
    (breakpoint_steps()) is below MERGE_MAX_STEP_MS, and without which the corrected NCC drops by no more
    than MERGE_MAX_NCC_LOSS, is dropped; smallest step first, until none qualifies. The merged segment's
    entering shift is re-searched as its interval's constant integer lag by NCC (fallback_shift()) when
    ``whole_shift`` is supplied; otherwise the longer part's fitted line at the merged centre
    (merged_centre()) is retained. The re-search avoids anchoring the merged fit on an extrapolation that
    can lie beyond the offsets searched. ``fit(breakpoints, shifts)`` is the pair's correction as a tuple
    (corr (correct()), its corrected NCC, ...). The tests (find_breakpoints()) of the dropped breakpoints
    are marked as not accepted. ``compare(first, second)`` supplies common-support NCCs and a status;
    incomparable candidates cannot replace the current model. ``comparisons`` collects decision records.
    Omitting compare retains the scalar-score callback interface.
    Returns the breakpoints, shifts and fit kept."""
    best = fit(breakpoints, shifts)
    while breakpoints:
        corr = best[0]
        steps = breakpoint_steps(corr)
        for k in sorted(range(len(steps)), key=lambda k: abs(steps[k])):
            if abs(steps[k]) >= P.MERGE_MAX_STEP_MS:
                return breakpoints, shifts, best
            merged = (breakpoints[:k] + breakpoints[k + 1:],
                      shifts[:k] + [fallback_shift(corr, (k, k + 1), whole_shift)] + shifts[k + 2:])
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


def identifiability_reasons(corr):
    """Why each fitted segment cannot support a separate timing map.

    An inactive segment has no fitted map; weak physical motion cannot distinguish
    nearby offsets; and a rate plateau touching its search grid's end has not
    located the rate. These are validity conditions, not reporting quality flags.
    """
    segments = corr.get('segs', ())
    active = corr.get('active')
    evidence = corr.get('motion_evidence') or ()
    spans = corr.get('rate_spans') or ()
    out = []
    for k in range(len(segments)):
        reasons = []
        if active is not None and k < len(active) and not active[k]:
            reasons.append('inactive segment')
        if k < len(evidence) and evidence[k].get('status') == 'weak motion':
            reasons.append('weak motion')
        if k < len(spans) and spans[k] is not None and spans[k][2]:
            reasons.append('rate plateau at grid end')
        out.append(reasons)
    return out


def identifiability_gate(tests, breakpoints, shifts, best, fit, *, compare=None, comparisons=None,
                         whole_shift=None):
    """Drop every boundary adjacent to a segment whose offset/rate is not identified.

    This is a validity veto, not a performance trade-off: a higher corrected NCC
    cannot make an unidentified fit evidence of a timing change. The smallest
    corrected step among failing boundaries is merged first, with its entering
    shift re-searched across the merged interval (fallback_shift()) when
    ``whole_shift`` is supplied; otherwise the longer part's line at the merged
    centre, as in merge_drift(). ``fit`` has the same signature as there. The
    tests of dropped boundaries are marked as not accepted. ``compare`` supplies
    common-support NCCs for the record; it cannot keep a failing boundary.
    Returns the breakpoints, shifts and fit kept.
    """
    while breakpoints:
        corr = best[0]
        causes = identifiability_reasons(corr)
        failed = [k for k in range(len(breakpoints))
                  if (k < len(causes) and causes[k])
                  or (k + 1 < len(causes) and causes[k + 1])]
        if not failed:
            return breakpoints, shifts, best
        steps = breakpoint_steps(corr)
        k = min(failed, key=lambda i: abs(steps[i]))
        merged = (breakpoints[:k] + breakpoints[k + 1:],
                  shifts[:k] + [fallback_shift(corr, (k, k + 1), whole_shift)]
                  + shifts[k + 2:])
        trial = fit(*merged)
        comparison = (compare(best, trial) if compare is not None else
                      dict(status='not compared', ncc=[best[1], trial[1]]))
        if comparisons is not None:
            comparisons.append(dict(comparison, stage='identifiability',
                                    order=['current', 'merged'],
                                    breakpoint_s=float(breakpoints[k][0]),
                                    reasons={'left': list(causes[k]) if k < len(causes) else [],
                                             'right': list(causes[k + 1]) if k + 1 < len(causes) else []},
                                    accepted=True))
        for test in tests:
            if test[3] == breakpoints[k][0]:
                test[5] = False
        (breakpoints, shifts), best = merged, trial
    return breakpoints, shifts, best


def misfit_check(tests, breakpoints, shifts, best, fit, *, compare=None, comparisons=None, force=False,
                 whole_shift=None):
    """The breakpoints left after merge_drift() and identifiability_gate() (``best``: their fit) against none:
    the pair as one segment, with its entering shift re-searched across the correction span
    (fallback_shift()) when ``whole_shift`` is supplied; otherwise the longest segment's line at the
    take's centre. They are kept when they remove at least
    MIN_MISFIT_REMOVED of the misfit 1 - NCC of the one segment (a drift is taken up by the rate in either, a step
    only by the segments); otherwise the one segment is used and their tests are marked as not accepted.
    A perfect one-segment fit has no misfit to remove and rejects the breakpoints.
    ``force`` keeps the segmented model even when this rule rejects it (a re-accepted candidate); the check
    records the rule's own verdict as ``rule_kept`` and marks the applied model.
    ``fit`` as in merge_drift(). Returns the breakpoints, shifts and fit used, and the check: the NCC of the one
    segment and of the segments on common support, the misfit removed and whether they are kept
    (None without breakpoints). An insufficient/undefined common comparison keeps the current segmented model.
    Omitting compare retains the scalar-score callback interface."""
    if not breakpoints:
        return breakpoints, shifts, best, None
    corr = best[0]
    one_shift = [fallback_shift(corr, range(len(corr['segs'])), whole_shift)]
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
                                removed=check['removed'], kept=check['kept'], forced=bool(force)))
    if check['kept']:
        return breakpoints, shifts, best, check
    if force:
        check['rule_kept'], check['kept'], check['forced'] = False, True, True
        if comparisons is not None:
            comparisons[-1].update(kept=True, rule_kept=False)
        return breakpoints, shifts, best, check
    for test in tests:
        test[5] = False
    return [], one_shift, one, check


def reaccept(tests, breakpoints, shifts, candidate_shifts, forced, fit, fps, *, compare=None,
             comparisons=None, whole_shift=None):
    """Insert rejected search candidates into the selected model and refit it.

    A pair search nominates side lags for every test, but selection only keeps some cuts. ``forced``
    names other tests to apply: their cut times, from the candidate's own chosen split, are inserted with
    the nominated side lags as the two entering shifts, and the correction is fitted again. The three
    selection gates are deliberately not re-run: the confirmed breakpoint of the companion pair is the
    evidence. The misfit rule is still evaluated and recorded, but its rejection cannot remove the cut.
    ``candidate_shifts`` is parallel to ``tests`` (find_breakpoints(..., details=...)). Duplicate frame
    cuts and tests already accepted are skipped. Returns the tests, breakpoints, shifts, fit and check.
    """
    if candidate_shifts is None or len(candidate_shifts) != len(tests):
        raise ValueError('reaccept needs one candidate shift pair per test')
    bps, sh = list(breakpoints), list(shifts)
    records = list(comparisons) if comparisons is not None else []
    added = False
    for item in sorted(forced, key=lambda c: float(tests[int(c['test'])][3])):
        i = int(item['test'])
        if not 0 <= i < len(tests) or tests[i][5]:
            continue
        tb = float(tests[i][3])
        cut = int(round(tb * fps))
        if any(int(round(float(b[0]) * fps)) == cut for b in bps):
            continue
        s1, s2 = candidate_shifts[i]
        d1, d2 = float(s1) * 1000 / fps, float(s2) * 1000 / fps
        k = sum(float(b[0]) < tb for b in bps)
        bps.insert(k, (tb, d1, d2, float(tests[i][4])))
        sh = sh[:k] + [d1, d2] + sh[k + 1:]
        tests[i][5] = True
        added = True
        records.append(dict(stage='reaccept', accepted=True, candidate_time_s=tb,
                            companion_time_s=None if item.get('companion_time_s') is None
                            else float(item['companion_time_s']),
                            companion=item.get('companion'), residual_removed=float(tests[i][4]),
                            shifts_ms=[d1, d2], test=i))
    if not added:
        return tests, bps, sh, None, None
    best = fit(bps, sh)
    bps, sh, best, check = misfit_check(tests, bps, sh, best, fit, compare=compare,
                                       comparisons=records, force=True, whole_shift=whole_shift)
    if records:
        best = best._replace(correction=dict(best.correction, selection_comparisons=records))
    return tests, bps, sh, best, check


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


def breakpoint_gaps(r, valid=None):
    """Per breakpoint of a pair's correction, (start, end) in s between the corrected times of the last
    sample before it and the first after it: the stretch the step left without data (a gap for a
    negative step), or with the two segments overlapping (a positive one). The corrected curve is drawn
    at these times, so the band meets its ends. With ``valid`` (bool per sensor frame), the stretch
    widens to the last and first valid frames of the two neighbouring segments, so the band still meets
    the curve where samples next to the cut are missing."""
    tau = r['tau']
    valid = None if valid is None else np.asarray(valid, bool)
    out = []
    for k, (a, _) in enumerate(r['segs'][1:]):
        x0, x1 = tau[a - 1], tau[a]
        if valid is not None:
            pa = r['segs'][k][0]
            nb = r['segs'][k + 1][1]
            before = np.flatnonzero(valid[pa:a])
            after = np.flatnonzero(valid[a:nb])
            if len(before):
                x0 = tau[pa + before[-1]]
            if len(after):
                x1 = tau[a + after[0]]
        out.append(tuple(sorted((x0, x1))))
    return out


def pairs():
    """The pairs with breakpoints and a correction: per foot, then per site of the audit (P.XSENS_SITES)."""
    return FEET + P.XSENS_SITES


def rates_of(name):
    """The rate grid a pair is searched over (ppm): CORR_RATES_PPM for a foot, SITE_RATES_PPM for a site."""
    return P.SITE_RATES_PPM if name in P.XSENS_SITES else P.CORR_RATES_PPM


QUALITY_FLAG_NAMES = ('low NCC', 'small margin', 'rate at grid end', 'offset at grid end',
                      'rate grid unresolved', 'rate refinement undefined', 'weak motion')


def quality_flags(r):
    """The quality flags of a pair's correction ``r`` (correct() with 'ncc' and 'margin'), by the config's quality
    section: the corrected NCC or the NCC peak margin low, an active segment's rate plateau reaching an end of
    its grid, or an offset plateau reaching the correction offset grid's end."""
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
    if any(m.get('status') == 'weak motion' for m in r.get('motion_evidence', ())):
        flags.append('weak motion')
    return flags
