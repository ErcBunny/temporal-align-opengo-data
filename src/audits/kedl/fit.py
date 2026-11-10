"""The audit of one KEDL take: per foot the insole IMU against the OMC foot, and the Xsens suit against the OMC
segments (audit_core's breakpoint search, drift merge, misfit check and correction: per segment an offset and a rate,
corrections of the authors' placement; each Xsens sensor also on its own, the suit's internal timeline), then the two
validations, nothing fitted: the Newton check (the force sum vs the OMC de Leva centre of mass and pelvis) and the
treadmill check (each foot's force vs its belt)."""

import numpy as np

from audit_core import fitting, pipeline, sigproc

from . import settings as S
from .settings import FEET, OMC_FPS
from .signals import on_qtm


def fit_channels(fps, rel, delta, sensor, refs, stack, *, observed=None, before_kind='author', sensor_motion=None):
    """A sensor stream on its own frames (fps; released: per frame its time at the starting placement on the QTM clock,
    delta the shift that placement applies) aligned to the QTM clock on several channels at once. ``sensor``: per
    channel (shown, aligned, data): the series as displayed and as used for alignment and the frames holding data;
    ``refs``: per channel (y, valid) on the QTM frames, read at each sensor frame's released time (a cubic spline; held
    beyond the recording, where no frame is scored); ``stack``: (shown, aligned, refs) dicts -> the three stacked
    (frames, channels) arrays (each channel standardized). Decision frames: every channel holds data,
    edge_s inside both recordings at their released time, every reference trusted there.
    Returns the correction (fitting.correct(): offsets in ms against the released placement at segment centres in s
    of the sensor's frames, positive: the sensor is late) with its tests and breakpoints (QTM time), tau (per frame its
    corrected QTM time), the NCC and residual RMS released / corrected, the NCC peak margin, each channel's own NCC,
    the check (the breakpoint search once more as corrected) and the series to draw (ins: the stacked channels, ref0 /
    ref_at: the stacked reference at the released / corrected times); None with too little to fit."""
    n = len(rel)
    names = list(sensor)
    native_t = np.arange(len(refs[names[0]][0])) / OMC_FPS
    native_valid = {c: refs[c][1] & np.isfinite(refs[c][0]) for c in names}
    native_scored = {c: sigproc.decision_reference_support(refs[c][0], OMC_FPS, native_valid[c]) for c in names}
    ref_full = {c: sigproc.at_times(refs[c][0], rel, OMC_FPS, ref_use=native_valid[c]) for c in names}
    margin = S.EDGE_S
    t_end = (len(refs[names[0]][0]) - 1) / OMC_FPS
    use0 = np.zeros(n, bool)
    use0[sigproc.scored(n, fps)] = True
    use0 &= (rel >= margin) & (rel <= t_end - margin)
    for c in names:
        use0 &= sensor[c][2] & sigproc.valid_on_grid(native_scored[c], native_t, rel) & np.isfinite(ref_full[c]) \
            & np.isfinite(sensor[c][1])
    if use0.sum() < 2 * S.CP_MIN_SPLIT_S * fps:
        return None
    aligned = {c: sigproc.bridge_gaps(sensor[c][1]) for c in names}
    on_frames = {c: sigproc.bridge_gaps(ref_full[c]) for c in names}
    shown, ins, ref = stack({c: sigproc.bridge_gaps(sensor[c][0]) for c in names}, aligned, on_frames)
    t = np.arange(n) / fps

    def trusted_at(tau):
        return np.logical_and.reduce([sigproc.valid_on_grid(native_scored[c], native_t, tau - delta) for c in names])

    search_data = np.logical_and.reduce([sensor[c][2] & np.isfinite(sensor[c][1]) for c in names])
    search_reference = (rel >= S.EDGE_S) & (rel <= t_end - S.EDGE_S)
    for c in names:
        search_reference &= sigproc.valid_on_grid(native_scored[c], native_t, rel) & np.isfinite(ref_full[c])
    fit = pipeline.evaluator(ins, ref, fps, use0, use=search_data,
                             ref_use=search_reference, decision_valid=trusted_at, sensor_motion=sensor_motion)
    selected = pipeline.search(ins, ref, fps, fit, use=search_data, ref_use=search_reference)
    tests = selected.tests
    corr, ncc, tau, ref_at, use = selected.best
    to_q = lambda v: np.interp(v, t, tau) - delta
    channels = {c: (sigproc.ncc0(aligned[c][use0], on_frames[c][use0]),
                    sigproc.ncc0(aligned[c][use], sigproc.at_times(
                        on_frames[c], tau, fps, ref_use=search_reference)[use])) for c in names}
    out = dict(corr, tests=[[d, tk - delta, g, tb - delta, gb, ok] for d, tk, g, tb, gb, ok in tests],
               tau=tau - delta, ncc=(sigproc.ncc0(ins[use0], ref[use0]), ncc),
               rms=(sigproc.rms(ins[use0], ref[use0]), sigproc.rms(ins[use], ref_at[use])),
               margin=fitting.peak_margin(ins, ref, corr, fps, use=use0, ref_use=search_reference),
               check=fitting.residual_breakpoints(ins, ref_at, use, fps, to_q), ncc_channels=channels,
               centres_q=[c - delta for c in corr['centres']], ins=ins, shown=shown, ref0=ref, ref_at=ref_at,
               use0=use0, use=use, fps=fps)
    out['breakpoints'] = [(float(to_q(c)), s) for c, s in zip(corr['cut_times'], fitting.breakpoint_steps(corr))]
    # Plotting support before the fit's gap filling, without its scoring margins.
    out['ncc_sensor_valid'] = search_data.copy()
    out['ncc_ref_valid0'] = np.logical_and.reduce([
        sigproc.valid_on_grid(refs[c][1], np.arange(len(refs[c][0])) / OMC_FPS, rel)
        & np.isfinite(ref_full[c]) for c in names])
    out['ncc_ref_valid'] = np.logical_and.reduce([
        sigproc.valid_on_grid(refs[c][1], np.arange(len(refs[c][0])) / OMC_FPS, tau - delta)
        for c in names])
    # Preserve selection/quality scores while adding the paired reporting view.
    from .metrics import fit_report
    return fit_report(out, fps, rel, delta, sensor, refs, aligned, on_frames, tau, search_reference, observed, before_kind=before_kind)


def fit_foot(pr, *, before_kind='author'):
    """One foot (signals.extract()'s sig['feet'][foot]) aligned to the QTM clock by fit_channels(): the insole |acc| and
    |angular velocity| against the OMC foot's (the frames holding data and not clipped), stacked by
    sigproc.foot_channels() (methods.foot_channels; each channel standardized and scaled to the OMC acc's standard
    deviation)."""
    omc = pr['omc']
    sensor = {c: (pr['ch'][c], pr['ch'][f'{c}_m'], pr['data']) for c in sigproc.FOOT_CHANNEL_NAMES}
    refs = {c: (omc[c], omc['valid']) for c in sigproc.FOOT_CHANNEL_NAMES}
    motion = np.zeros(len(pr['released']), bool)
    for channel, threshold in (('acc', S.MIN_ACC_MOTION), ('angvel', S.MIN_GYRO_MOTION)):
        if channel in S.FOOT_CHANNELS:
            values = pr['ch'][channel+'_m']
            observed = pr['data'] & np.isfinite(values)
            activity = fitting.reference_motion(values[:, None], pr['fps'], observed)[1]
            motion |= activity > threshold
    return fit_channels(pr['fps'], pr['released'], pr['delta'], sensor, refs, sigproc.foot_channels,
                        observed=pr['observed'], before_kind=before_kind, sensor_motion=motion)


def standardized(shown, aligned, refs):
    """fit_channels()'s stack for channels of the same kind (the Xsens segments' |angular velocity|): each channel
    standardized on each side (the sensor's by its version used for alignment) and scaled to the first reference's
    standard deviation (rad/s)."""
    names = list(aligned)
    unit = np.nanstd(refs[names[0]])
    z = lambda x, of: (x - np.nanmean(of)) * (unit / np.nanstd(of))
    return (np.column_stack([z(shown[c], aligned[c]) for c in names]),
            np.column_stack([z(aligned[c], aligned[c]) for c in names]),
            np.column_stack([z(refs[c], refs[c]) for c in names]))


def coarse_shift(pr, sensor, refs):
    """A stream without the authors' placement (a trial they did not synchronize; ``pr`` at its subject's median
    DeltaT): the NCC of its channels (``sensor``: per channel (aligned, data), standardized over its frames with data)
    against the OMC references (``refs``: per channel (y, valid) on the QTM frames) over every whole-frame shift
    within +/- methods.coarse_search_s over the whole recording. NCC uses the intersection of all sensor
    channels' real samples and the trusted OMC samples at each shift. Each shift needs at least half of the
    joint-valid sensor frames; per-channel standardization retains its own valid frames.
    Moves the stream there (``pr``'s delta and released) and returns the shift (s, positive: the stream later), its
    NCC and margin (the peak over the best NCC at least correction.margin_exclude_ms away).
    None, leaving placement unchanged, when no shift has sufficient finite support."""
    fps, rel = pr['fps'], pr['released']
    n, m = len(rel), int(round(S.COARSE_SEARCH_S * fps))
    times = rel[0] + np.arange(-m, n + m) / fps
    yv, xv = np.ones(len(times), bool), np.ones(n, bool)
    ys, xs = [], []
    for c, (x, data) in sensor.items():
        valid = refs[c][1] & np.isfinite(refs[c][0])
        y = sigproc.at_times(refs[c][0], times, OMC_FPS, ref_use=valid)
        yv &= np.isfinite(y) & sigproc.valid_on_grid(valid, np.arange(len(valid)) / OMC_FPS, times)
        ys.append(y)
        ok = data & np.isfinite(x)
        xv &= ok
        xs.append(np.where(ok, (x - x[ok].mean()) / x[ok].std(), 0.0))
    y = np.column_stack([np.where(yv, (v - v[yv].mean()) / v[yv].std(), 0.0) for v in ys])
    r = sigproc.masked_ncc_curve(np.column_stack(xs), y, yv, x_valid=xv)
    if not np.isfinite(r).any():
        return None
    shifts = np.arange(-m, m + 1) / fps
    j = int(np.nanargmax(r))
    far = (np.abs(shifts - shifts[j]) >= S.MARGIN_EXCLUDE_MS / 1000) & np.isfinite(r)
    shift = float(shifts[j])
    pr['delta'] -= shift
    pr['released'] = pr['released'] + shift
    return dict(shift_s=shift, ncc=float(r[j]), margin=float(r[j] - r[far].max()) if far.any() else float('nan'))


def coarse_start(pr):
    """coarse_shift() of a foot: its insole IMU channels (methods.foot_channels, as used for alignment) against the OMC
    foot's; None without an observed reference pose."""
    if pr['omc'] is None or not pr['omc']['valid'].any():
        return None
    return coarse_shift(pr, {c: (pr['ch'][f'{c}_m'], pr['data']) for c in S.FOOT_CHANNELS},
                        {c: (pr['omc'][c], pr['omc']['valid']) for c in S.FOOT_CHANNELS})


def fit_segment(seg, label, *, before_kind='author'):
    """One Xsens sensor (signals.xsens_signals()'s segments[label]) aligned to the QTM clock on its own, by
    fit_channels(): its |angular velocity| against its OMC segment's."""
    return fit_channels(seg['fps'], seg['released'], seg['delta'],
                        {label: (seg['angvel'], seg['angvel_m'], seg['data'])}, {label: (seg['omc'], seg['omc_valid'])},
                        standardized, observed={label: seg['observed']}, before_kind=before_kind)


def coverage(seg, released):
    """The fraction of the Xsens frames where a segment's sensor holds data and its OMC markers are trusted at their
    released time."""
    return float((seg['data'] & sigproc.valid_on_grid(
        seg['omc_valid'], np.arange(len(seg['omc_valid'])) / OMC_FPS, released)).mean())


def fit_xsens(xs, *, before_kind='author'):
    """The Xsens suit aligned to the QTM clock, one correction for every sensor (fit_channels(): the |angular velocity|
    of every segment covering at least xsens.min_coverage of the frames (coverage()), at once, each standardized; the
    others are listed in ``excluded`` with their coverage); None without a segment to fit."""
    cover = {k: coverage(seg, xs['released']) for k, seg in xs['segments'].items()}
    used = [k for k, c in cover.items() if c >= S.XSENS_MIN_COVERAGE]
    if not used:
        return None
    seg = xs['segments']
    r = fit_channels(xs['fps'], xs['released'], xs['delta'],
                     {k: (seg[k]['angvel'], seg[k]['angvel_m'], seg[k]['data']) for k in used},
                     {k: (seg[k]['omc'], seg[k]['omc_valid']) for k in used}, standardized,
                     observed={k: seg[k]['observed'] for k in used}, before_kind=before_kind)
    if r is not None:
        r['excluded'] = {k: c for k, c in cover.items() if k not in used}
    return r


def xsens_coarse_start(xs):
    """coarse_shift() of the Xsens suit: every segment's |angular velocity| (as used for alignment) against its OMC
    segment's, at once; the shift moves the suit and every sensor alike."""
    seg = xs['segments']
    out = coarse_shift(xs, {k: (v['angvel_m'], v['data']) for k, v in seg.items()},
                       {k: (v['omc'], v['omc_valid']) for k, v in seg.items()})
    for v in seg.values():
        v['delta'], v['released'] = xs['delta'], xs['released']
    return out


def line_at(r, c):
    """A correction's line (fitting.correct()) at ``c`` (s of its stream's frames): the offset (ms) of the segment
    holding ``c``."""
    j = int(np.clip(np.searchsorted([a for a, _ in r['segs']], c * r['fps'], 'right') - 1, 0, len(r['segs']) - 1))
    rate = r['rates'][j] if np.isfinite(r['rates'][j]) else 0.0
    return r['offsets'][j] + rate * 1e-3 * (c - r['centres'][j])


def placement_ms(r, delta, c):
    """Where a stream's frame at time ``c`` (s of its frames) is placed on the QTM clock, as how much earlier than ``c``
    (ms): its starting shift (``delta``, s) plus its correction there (line_at())."""
    return 1000 * delta + line_at(r, c)


def xsens_timeline(suit, fits, xs):
    """The Xsens suit's internal timeline misalignment, the OMC as the common reference: per sensor aligned on its own
    (``fits``: label -> fit_segment() or None) its placement (placement_ms()) minus the suit's (``suit``: fit_xsens())
    at the middle of the Xsens recording (ms; positive: that sensor's data come later than the suit's), the sensors
    whose own fit lies beyond the correction's offset range (correction.offset_ms) from the suit (``slipped``: a cycle
    slip, e.g. the pelvis in running, its |angular velocity| as good a step away), the spread over the others (max -
    min) and the Xsens recording's start before QTM's frame 0 (ms: the suit's placement at the Xsens frame 0). Without
    the suit: the median sensor stands for it."""
    mid = (xs['n_frames'] - 1) / (2 * xs['fps'])
    place = {k: placement_ms(r, xs['segments'][k]['delta'], mid) for k, r in fits.items() if r}
    if suit is None and not place:
        return None
    ref = placement_ms(suit, xs['delta'], mid) if suit else float(np.median(list(place.values())))
    dev = {k: v - ref for k, v in place.items()}
    reach = float(np.abs(S.CORR_OFFSETS_MS.values).max())
    slipped = sorted(k for k, v in dev.items() if abs(v) > reach)
    kept = [place[k] for k in place if k not in slipped]
    return dict(deviation_ms=dev, slipped=slipped, spread_ms=(max(kept) - min(kept)) if kept else None,
                start_ms=placement_ms(suit, xs['delta'], 0.0) if suit else None)


def edges_out(mask, fps=OMC_FPS):
    """``mask`` without breakpoints.edge_s (the filter edges) at either end of the span it covers."""
    idx = np.flatnonzero(mask)
    out = mask.copy()
    if len(idx):
        m = int(round(S.EDGE_S * fps))
        out[:idx[0] + m] = False
        out[max(idx[-1] + 1 - m, 0):] = False
    return out


def validations(sig, fits, *, before_kind='author'):
    """The two validations, nothing fitted: each foot's force (N) low-passed on its own frames (signals.ncc_lowpass_hz,
    its missing samples bridged) and placed on the QTM frames at the authors' placement (released) and at its foot's
    corrected times (corrected; a foot not fitted keeps the released placement). Treadmill: per foot its force vs its
    belt's vertical force (both low-passed alike). Newton: (F_L + F_R) / mass (N/kg) vs g + a_z of each reference (the
    OMC de Leva centre of mass, the OMC pelvis; low-passed at signals.ncc_lowpass_hz). Each NCC over the QTM frames
    used by the decision path excludes breakpoints.edge_s from the common covered interval. Public NCC
    uses the original native observation guards and common support recorded by validation_report(). Returns per foot and for the sum the curves (low-passed and, '_raw', as recorded) and
    the NCCs (released, corrected)."""
    t_q, mass = sig['t_qtm'], sig['authors']['mass_kg']
    out = dict(treadmill={}, forces={})
    for foot in FEET:
        pr, r = sig['feet'][foot], fits[foot]
        lp = sigproc.lowpass(sigproc.bridge_gaps(pr['force']), pr['fps'])
        lp = np.where(np.isfinite(pr['force']), lp, np.nan)
        whole = [(0, len(lp))]
        f = {}
        for key, times, segs in (('released', pr['released'], whole),
                                 ('corrected', r['tau'] if r else pr['released'], r['segs'] if r else whole)):
            f[key] = on_qtm(t_q, times, lp, segs)
            f[f'{key}_raw'] = on_qtm(t_q, times, pr['force'], segs)
        out['forces'][foot] = f
        use = edges_out(np.isfinite(f['released']) & np.isfinite(f['corrected']) & pr['belt_valid'])
        out['treadmill'][foot] = dict(ncc=tuple(sigproc.ncc0(f[k][use], pr['belt'][use])
                                                for k in ('released', 'corrected')), frames=int(use.sum()))
    total = {k: sum(out['forces'][foot][k] for foot in FEET) / mass
             for k in ('released', 'corrected', 'released_raw', 'corrected_raw')}
    out['newton'] = dict(total, ncc={}, refs={})
    for name, (ref, valid) in sig['newton'].items():
        ref_lp = sigproc.lowpass(ref, OMC_FPS)
        use = edges_out(np.isfinite(total['released']) & np.isfinite(total['corrected']) & valid)
        out['newton']['refs'][name] = (ref, ref_lp)
        out['newton']['ncc'][name] = tuple(sigproc.ncc0(total[k][use], ref_lp[use]) for k in ('released', 'corrected'))
    from .metrics import validation_report
    validation_report(sig, fits, out, before_kind=before_kind)
    return out
