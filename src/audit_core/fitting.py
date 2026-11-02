"""The breakpoint search and the per-segment correction of a pair (sensor vs reference): see the
Breakpoints and Correction sections of the package docstring."""

import numpy as np

from . import accel
from . import params as P
from .sigproc import FEET, bridge_gaps, dense_reference, interp, ncc0, scored


def find_breakpoints(ins, omc, fps, sl=None, use=None):
    """Breakpoints of one pair (``ins`` matched() vs ``omc``, both (n, channels)) by
    binary_segmentation() of the per-frame squared residual summed over the channels, over the
    scored frames ``sl`` (default scored()) that are data (``use``, bool per frame; default all: the
    others add nothing). Candidate sides maximize NCC; their SSE is compared with the minimum
    whole-segment SSE. After candidate selection, segment shifts are refitted by integer-lag NCC.
    Returns its (tests, breakpoints, segment shifts); no tests or breakpoints and
    a shift of 0 if less than MIN_SEARCH_S is left."""
    n = len(omc)
    sl = scored(n, fps) if sl is None else sl
    lo, hi = sl.start, sl.stop
    if hi - lo < P.MIN_SEARCH_S * fps:
        return [], [], [0.0]
    frames = np.arange(lo, hi)
    data = np.ones(hi - lo, bool) if use is None else use[lo:hi]
    ins_ch, omc_ch = (np.ascontiguousarray(x.T) for x in (ins[lo:hi], omc))       # channel-major
    if accel.device() == 'cuda':
        costs = accel.residual_costs(ins_ch, omc_ch, lo, None if use is None else data)
    else:
        cum = {}

        def cumulative(s):
            """The shifts are whole frames: OMC at frame - s, clamped to the ends like np.interp."""
            if s not in cum:
                idx = np.clip(frames - s, 0, n - 1)
                r = sum((ins_ch[c] - omc_ch[c, idx]) ** 2 for c in range(len(ins_ch)))
                cum[s] = np.concatenate([[0], np.cumsum(r if use is None else r * data)])
            return cum[s]
        costs = CumulativeCosts(cumulative)

    def side_ncc(a, b, s):
        """NCC of the frames [a, b) (counted from lo) at a shift of s frames."""
        keep = data[a:b]
        return ncc0(ins[lo + a:lo + b][keep], omc[np.clip(frames[a:b] - s, 0, n - 1)][keep])

    from .ncc_costs import NccBestCosts
    costs = NccBestCosts(costs, lambda: coarse_ncc_costs(ins, omc, fps, sl=sl, use=use))
    return binary_segmentation(costs, side_ncc, hi - lo, (lo + np.arange(hi - lo + 1)) / fps, fps)


def coarse_ncc_costs(ins, omc, fps, sl=None, use=None):
    """NCC of integer lags on scored samples, for candidate sides and coarse-lag refits."""
    from .ncc_costs import NumpyNccCosts
    sl = scored(len(omc), fps) if sl is None else sl
    x, y = (np.ascontiguousarray(v.T) for v in (ins[sl], omc))
    data = None if use is None else use[sl]
    return (accel.correlation_costs(x, y, sl.start, data) if accel.device() == 'cuda'
            else NumpyNccCosts(x, y, sl.start, data))


def best_constant_shift(ins, omc, fps, sl=None, use=None):
    """The whole-frame lag maximizing NCC, without any breakpoint search."""
    sl = scored(len(omc), fps) if sl is None else sl
    return coarse_ncc_costs(ins, omc, fps, sl=sl, use=use).best(
        0, int(round(P.CP_MAX_SHIFT_S * fps)), 0, sl.stop-sl.start) * 1000 / fps


class CumulativeCosts:
    """The breakpoint search's costs (binary_segmentation()) from ``cumulative(s)``, the cumulative per-frame
    squared residual (L + 1 values) at a shift of s frames; accel.residual_costs() is the same on the GPU."""

    def __init__(self, cumulative):
        self.cumulative = cumulative

    def window(self, center, m):
        S = np.arange(center - m, center + m + 1)
        return S, np.array([self.cumulative(s) for s in S])

    def split(self, center, m, a, b, k):
        """The removed fraction of the residual at each split k (array) of [a, b), each side at its best shift
        within +/- m of ``center``; the best split's index into k and its two sides' shifts."""
        S, C = self.window(center, m)
        before, after = C[:, k] - C[:, [a]], C[:, [b]] - C[:, k]
        gain = 1 - (before.min(axis=0) + after.min(axis=0)) / (C[:, b] - C[:, a]).min()
        j = int(np.argmax(gain))
        return gain, int(S[np.argmin(before[:, j])]), int(S[np.argmin(after[:, j])]), j

    def best(self, center, m, a, b):
        """The shift within +/- m of ``center`` with the least residual over [a, b)."""
        S, C = self.window(center, m)
        return int(S[np.argmin(C[:, b] - C[:, a])])


def binary_segmentation(costs, side_ncc, L, t, fps):
    """Any number of breakpoints; ``costs`` supplies split gains and final lags (NccBestCosts)
    over the L frames (at times ``t``, L + 1 values),
    ``side_ncc(a, b, s)`` the NCC of [a, b) at shift s.

    In a segment, each candidate side selects its NCC-maximizing shift. The split k with the largest
    SSE drop is a breakpoint when it removes >= CP_MIN_GAIN of the minimum whole-segment SSE over
    constant shifts, the shift jumps by >=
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
    return 0.5 * (v[i - 1] - v[i + 1]) / curv if curv < 0 else 0.0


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
    e[lag // 2:lag // 2 + len(omc) - lag] = ((omc[lag:] - omc[:-lag]) ** 2).sum(axis=1)
    c = np.concatenate([[0], np.cumsum(e)])
    half = int(round(P.ACTIVITY_WINDOW_S * fps / 2))
    i = np.arange(len(omc))
    a, b = np.clip(i - half, 0, len(omc)), np.clip(i + half + 1, 0, len(omc))
    return np.sqrt((c[b] - c[a]) / (b - a))


def correct(ins, omc, breakpoints, shifts, fps, sl=None, rates=None, use=None):
    """One pair (``ins`` matched() vs ``omc``, both (n, channels)): per segment between the breakpoints
    an offset, refined around the segment's breakpoint-search shift (``shifts``, ms), and a clock rate,
    maximizing the segment's NCC on the ``rates`` (a Grid, default CORR_RATES_PPM) x CORR_OFFSETS_MS grid;
    the rate and then, at that rate, the offset are taken at peak_position(): refined by a parabola, at
    the middle of a top still flat after that. Each segment is fitted on its own: a breakpoint can hide
    a small step or come with a change of the rate, so a rate shared by the segments need not fit them
    (a short segment's rate is poorly determined: its plateau says how poorly). The reference is read at
    the candidates' sub-frame times on dense_reference() (linear interpolation between its frames would
    low-pass by an amount that changes with the fraction of a frame, making the NCC kink there and
    favouring rate 0 and whole-frame offsets), and the NCC is renormalized at every candidate (the cells of each
    round of the search in one batch, accel.cell_nccs(): on the GPU where one is available). A segment
    with less than MIN_ACTIVE_S of excitation() above MIN_EXCITATION is inactive: it has no rate (NaN;
    corrected_times() holds its offset) and keeps its breakpoint-search shift.

    Each offset holds at its segment's centre: d(t) = offset + rate * (t - tc), tc the mean time of the
    segment's frames weighted by w(t) = sum over channels of (d omc / dt)^2, how much a small shift
    changes the residual there: where a change of the rate leaves the best offset in place if sensor and
    reference have the same waveform (where they do not, the peak is a little tilted). The rates and the
    offsets are searched coarse to fine (every coarse step of their grids, then every fine step over the
    smallest box around the coarse cells near the segment's best).

    Each segment's peak is reported as its plateaus (by plateau_span()): the rates whose best NCC is within
    RATE_PLATEAU_TOL of the best, and the offsets whose best NCC over the rates is (so with the rate's
    uncertainty in it, as far as the peak is tilted); and as an ellipse (peak_ellipse(): area and tilt).
    ``sl``: the scored frames (default scored()); ``use``: which frames are data (bool per frame; default
    all), the others left out of everything.

    Returns the segments (frames) and the times of the cuts between them (s), per segment its offset (ms),
    rate (ppm; NaN for an inactive one), centre (s; for warp()), whether it is active, its rate's plateau
    (rate_spans: lowest, highest ppm, whether it reaches an end of the grid) and width (rate_widths, ppm;
    inf for an inactive one), its offsets' plateau (offset_spans, ms) and its peak ellipse (ellipses; the
    spans and ellipse None for an inactive segment), and the search, per segment: its coarse grid and fine
    box (coarse, fine: rates, offsets in ms around the search shift, and the NCC on them, rates x offsets;
    the coarse grid also for an inactive segment, no fine box for it) and its fine offset window
    (offset_windows: lowest, highest ms; None for an inactive segment); and the coarse steps (rate,
    offset)."""
    n = len(omc)
    t = np.arange(n) / fps
    sl = scored(n, fps) if sl is None else sl
    grid = P.CORR_RATES_PPM if rates is None else rates
    rates, offsets_ms = grid.values, P.CORR_OFFSETS_MS.values
    cuts = [0] + [int(round(ts * fps)) for ts, *_ in breakpoints] + [n]
    segs = list(zip(cuts, cuts[1:]))
    w = ((np.gradient(omc, axis=0) * fps) ** 2).sum(axis=1)
    def frames_of(a, b):
        """The scored frames of the segment [a, b) that are data: a slice, or indices with ``use``."""
        seg = slice(max(a, sl.start), min(b, sl.stop))
        return seg if use is None else np.arange(seg.start, seg.stop)[use[seg]]

    centres = []
    for a, b in segs:
        seg = frames_of(a, b)
        ws = w[seg]
        centres.append(float((ws * t[seg]).sum() / ws.sum()) if ws.sum() > 0 else (a + b - 1) / (2 * fps))
    _, omc_ref = dense_reference(omc, fps)
    ref = accel.reference(np.ascontiguousarray(omc_ref.T))            # channel-major: each channel contiguous
    per_s = fps * P.REFERENCE_UPSAMPLE
    # Per segment the sensor side, demeaned (channel-major), and its energy: fixed over all candidates.
    fitted = []
    moving = excitation(omc, fps) > P.MIN_EXCITATION
    active = []
    for (a, b), d0, tc in zip(segs, shifts, centres):
        seg = frames_of(a, b)
        x = np.ascontiguousarray((ins[seg] - ins[seg].mean(axis=0)).T)
        fitted.append((np.ascontiguousarray(t[seg]), d0, tc, x, np.vdot(x, x)))
        active.append(bool(moving[seg].sum() >= P.MIN_ACTIVE_S * fps))

    def cell_scores(cell_rates, cols, t_seg, d0, tc, x, xx):
        """The NCC at the cells (cell_rates[k], CORR_OFFSETS_MS[cols[k]] around the segment's breakpoint-search
        shift d0, its mean shift, which the offset at tc keeps), in one batch (accel.cell_nccs())."""
        return accel.cell_nccs(ref, t_seg, x, xx, cell_rates, d0 + offsets_ms[np.asarray(cols, np.intp)], tc, per_s)

    # Per active segment, rates and offsets coarse to fine: every coarse step over the grids, then every fine
    # step over the smallest box around the coarse top, a coarse step beyond either end (the top's edge lies
    # between coarse points): its rates where its best NCC, and its offsets where its best NCC over the rates,
    # is within the plateau tolerance or ELLIPSE_FIT_DROP of its best (its plateaus, its ellipse fit). As a
    # safeguard each window is widened by a coarse step while that top reaches one of its ends short of the
    # grid's. Only the coarse grid and the fine box are searched (an inactive segment's coarse grid for
    # display only); each segment's NCC is kept per rate over all CORR_OFFSETS_MS, NaN where not searched.
    step_r, step_o, n_o = grid.fine_step, P.CORR_OFFSETS_MS.fine_step, len(offsets_ms)
    stride = int(round(grid.coarse_step / step_r))
    o_stride = int(round(P.CORR_OFFSETS_MS.coarse_step / step_o))
    coarse_cols = np.array(sorted(set(range(0, n_o, o_stride)) | {n_o - 1}), np.intp)
    coarse = sorted(set(range(0, len(rates), stride)) | {len(rates) - 1})
    threshold = max(P.RATE_PLATEAU_TOL, P.ELLIPSE_FIT_DROP)
    span = lambda w: range(w[0], w[1] + 1)

    def widen(lo, hi, v, n_grid, h):
        """The window [lo, hi] of a grid of n_grid points, widened by h at an end the top of v (the values
        over the window within ``threshold`` of their best) reaches, short of the grid's end."""
        top = np.flatnonzero(v >= np.nanmax(v) - threshold)
        return (max(lo - h, 0) if top[0] == 0 else lo, min(hi + h, n_grid - 1) if top[-1] == hi - lo else hi)

    def box(idx, v, n_grid, h):
        """The window around the coarse points ``idx`` (indices into a grid of n_grid points) whose values v
        are within ``threshold`` of their best, h beyond either end."""
        top = np.asarray(idx)[v >= np.nanmax(v) - threshold]
        return max(int(top[0]) - h, 0), min(int(top[-1]) + h, n_grid - 1)

    c_o = coarse_cols
    keep = dict(coarse=[], fine=[], offset_windows=[])
    offs, seg_rates, rate_spans, offset_spans, ellipses = [], [], [], [], []
    for f, on in zip(fitted, active):
        rows = {k: np.full(n_o, np.nan) for k in coarse}             # the NCC per rate index, per offset

        def compute(ks, cols):
            """The cells of the rates ``ks`` x offsets ``cols`` (indices) not searched yet, in one batch."""
            todo = [(k, i) for k in ks for i in cols if np.isnan(rows.setdefault(k, np.full(n_o, np.nan))[i])]
            if todo:
                ks_, cols_ = (np.array(v, np.intp) for v in zip(*todo))
                for k, i, v in zip(ks_, cols_, cell_scores(rates[ks_], cols_, *f)):
                    rows[k][i] = v

        compute(coarse, c_o)
        keep['coarse'].append(dict(rates=rates[coarse], offsets=f[1] + offsets_ms[c_o],
                                   grid=np.array([rows[k][c_o] for k in coarse])))
        if not on:
            keep['fine'].append(None)
            keep['offset_windows'].append(None)
            offs.append(f[1])                                        # the search shift
            seg_rates.append(float('nan'))
            rate_spans.append(None)
            offset_spans.append(None)
            ellipses.append(None)
            continue
        rw = box(coarse, np.array([np.nanmax(rows[k][c_o]) for k in coarse]), len(rates), stride)
        ow = box(c_o, np.nanmax([rows[k][c_o] for k in coarse], axis=0), n_o, o_stride)
        while True:
            compute(span(rw), span(ow))
            prof = np.array([np.nanmax(rows[k][ow[0]:ow[1] + 1]) for k in span(rw)])
            rwider = widen(*rw, prof, len(rates), stride)
            owider = widen(*ow, np.nanmax([rows[k][ow[0]:ow[1] + 1] for k in span(rw)], axis=0), n_o, o_stride)
            if rwider == rw and owider == ow:
                break
            rw, ow = rwider, owider
        rate = float(rates[rw[0]] + peak_position(prof) * step_r)
        rate_span = plateau_span(prof, rates[rw[0]:rw[1] + 1])
        fine = dict(rates=rates[rw[0]:rw[1] + 1], offsets=f[1] + offsets_ms[ow[0]:ow[1] + 1],
                    grid=np.array([rows[k][ow[0]:ow[1] + 1] for k in span(rw)]))
        keep['fine'].append(fine)
        keep['offset_windows'].append((f[1] + offsets_ms[ow[0]], f[1] + offsets_ms[ow[1]]))
        offs.append(f[1] + offsets_ms[0] + peak_position(cell_scores(np.full(n_o, rate), np.arange(n_o), *f)) * step_o)
        seg_rates.append(rate)
        rate_spans.append(rate_span)
        offset_spans.append(plateau_span(fine['grid'].max(axis=0), fine['offsets']))
        ellipses.append(peak_ellipse(fine['grid'], fine['offsets'], fine['rates']))
    search = dict(coarse_steps=(grid.coarse_step, P.CORR_OFFSETS_MS.coarse_step), **keep)
    return dict(segs=segs, cut_times=[a / fps for a, _ in segs[1:]], offsets=[float(d) for d in offs],
                rates=seg_rates, centres=centres, active=active, rate_spans=rate_spans,
                rate_widths=[s_[1] - s_[0] if s_ else float('inf') for s_ in rate_spans],
                offset_spans=offset_spans, ellipses=ellipses, search=search)


def peak_ellipse(g, offsets, rates):
    """The peak of a segment's NCC on an even grid (``rates`` x ``offsets``) as an ellipse: the quadratic
    a x^2 + b y^2 + c x y + ... (x offset in ms, y rate in ppm) fitted to the cells within ELLIPSE_FIT_DROP of
    the maximum, and its contour RATE_PLATEAU_TOL below its top: its area (ms x ppm) and tilt (the
    correlation of offset and rate, c / (2 sqrt(a b)): how much a change of the rate moves the best offset),
    and the contour itself (x, y: offsets and rates, closed). None with fewer than 10 cells or no peak."""
    z = g - g.max()
    i, k = np.unravel_index(np.argmax(g), g.shape)
    X, Y = np.meshgrid(offsets - offsets[k], rates - rates[i])
    use = z >= -P.ELLIPSE_FIT_DROP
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


def peak_margin(ins, omc, corr, fps, sl=None, use=None):
    """The smallest NCC peak margin over the segments of a correction: per segment, its sensor samples
    (``ins``, matched()) at their corrected times vs ``omc`` (dense_reference()) at those times
    shifted by every whole-frame lag within +/- MARGIN_RANGE_S, and the margin of the NCC peak over the
    highest NCC at least MARGIN_EXCLUDE_MS from the peak's lag. A small margin means another lag, e.g.
    a gait cycle off, explains the segment almost as well. Only the samples whose corrected time lies
    in the scored frames (``sl``, default scored()), with room for every lag, and that are data
    (``use``, bool per frame; default all) count; NaN if no segment has more than 2 * MARGIN_RANGE_S of
    them."""
    n, R = len(omc), int(round(P.MARGIN_RANGE_S * fps))
    excl = int(round(P.MARGIN_EXCLUDE_MS * fps / 1000))
    sl = scored(n, fps) if sl is None else sl
    tau = corrected_times(len(ins), fps, corr) * fps                 # in OMC frames
    lags = np.arange(-R, R + 1)
    U = P.REFERENCE_UPSAMPLE
    _, dense = dense_reference(omc, fps)
    dense_ch = np.ascontiguousarray(dense.reshape(len(dense), -1).T)
    gpu = accel.device() == 'cuda'
    ref = accel.reference(dense_ch) if gpu else None
    margins = []
    for a, b in corr['segs']:
        q = tau[a:b]
        keep = (q >= max(sl.start, R)) & (q < min(sl.stop, n - R) - 1)
        if use is not None:
            keep &= use[a:b]
        if keep.sum() <= 2 * R:
            continue
        x = ins[a:b][keep]
        x = np.ascontiguousarray((x - x.mean(axis=0)).T)          # channel-major, as in correct()
        xx, m = np.vdot(x, x), x.shape[1]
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
        p = int(np.argmax(r))
        far = np.abs(lags - lags[p]) >= excl
        margins.append(float(r[p] - r[far].max()))
    return min(margins) if margins else float('nan')


def warp(x, fps, corr):
    """A sensor series (1-D or (n, channels)) on the OMC time base. Each segment's samples (sensor time
    t) belong at OMC time t - d(t), d(t) = the segment's offset + rate * (t - the segment's centre). OMC
    frames no segment maps to stay NaN: after a data loss the sensor has no samples for the lost time
    (none are made up); where segments overlap, the later one wins.

    Linear interpolation between the samples low-passes: it flattens impact peaks narrower than a
    frame, so only for series low-passed well below that already (the Newton check's forces; unfiltered
    only for display)."""
    t = np.arange(len(x)) / fps
    out = np.full(x.shape, np.nan)
    for (a, b), d0, tc, rate in zip(corr['segs'], corr['offsets'], corr['centres'], segment_rates(corr)):
        tau = t[a:b] - d0 / 1000 - rate * 1e-6 * (t[a:b] - tc)
        inside = (t >= tau[0]) & (t <= tau[-1])
        out[inside] = interp(t[inside], tau, x[a:b])
    return out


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


def merge_drift(tests, breakpoints, shifts, fit):
    """The breakpoints that are a change of rate only, merged. The breakpoint search gives each segment a
    constant shift, so over a long take a steady clock drift alone can pass its tests (each half its own
    shift); the correction then fits each segment's rate and the two lines meet. A breakpoint whose step
    (breakpoint_steps()) is below MERGE_MAX_STEP_MS, and without which the corrected NCC drops by no more
    than MERGE_MAX_NCC_LOSS, is dropped; smallest step first, until none qualifies. The merged segment is
    searched around its longer part's line at the merged segment's centre (merged_centre()): with a drift, its
    offset there is off the longer part's own by the rate times the distance of the centres, which can lie
    beyond the offsets searched. ``fit(breakpoints, shifts)`` is the pair's correction as a tuple (corr
    (correct()), its corrected NCC, ...). The tests (find_breakpoints()) of the dropped breakpoints are
    marked as not accepted. Returns the breakpoints, shifts and fit kept."""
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
            if best[1] - trial[1] <= P.MERGE_MAX_NCC_LOSS:
                for test in tests:
                    if test[3] == breakpoints[k][0]:
                        test[5] = False
                (breakpoints, shifts), best = merged, trial
                break
        else:
            break
    return breakpoints, shifts, best


def misfit_check(tests, breakpoints, shifts, best, fit):
    """The breakpoints left after merge_drift() (``best``: their fit) against none: the pair as one segment,
    searched around the longest segment's line at the take's centre. They are kept when they remove at least
    MIN_MISFIT_REMOVED of the misfit 1 - NCC of the one segment (a drift is taken up by the rate in either, a step
    only by the segments); otherwise the one segment is used and their tests are marked as not accepted.
    ``fit`` as in merge_drift(). Returns the breakpoints, shifts and fit used, and the check: the NCC of the one
    segment and of the segments, the misfit removed and whether they are kept (None without breakpoints)."""
    if not breakpoints:
        return breakpoints, shifts, best, None
    corr = best[0]
    longest = max(range(len(corr['segs'])), key=lambda k: corr['segs'][k][1] - corr['segs'][k][0])
    one_shift = [line_at(corr, longest, merged_centre(corr, range(len(corr['segs']))))]
    one = fit([], one_shift)
    removed = 1 - (1 - best[1]) / (1 - one[1])
    check = dict(single=float(one[1]), segmented=float(best[1]), removed=float(removed),
                 kept=bool(removed >= P.MIN_MISFIT_REMOVED))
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
    tests, breakpoints, _ = find_breakpoints(ins, bridge_gaps(ref_at), fps, use=use)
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
    its grid, a segment's offset within quality.shift_edge_s of the breakpoint search's range."""
    flags = []
    if not r['ncc'][1] >= P.QUALITY_MIN_NCC:
        flags.append('low NCC')
    if not r['margin'] >= P.QUALITY_MIN_MARGIN:
        flags.append('small margin')
    if any(s is not None and s[2] for s in r['rate_spans']):
        flags.append('rate at grid end')
    if any(abs(d) > (P.CP_MAX_SHIFT_S - P.QUALITY_SHIFT_EDGE_S) * 1000 for d in r['offsets']):
        flags.append('offset near search edge')
    return flags
