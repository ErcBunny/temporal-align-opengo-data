"""The clocks of a Grouvel session, by content: the Physilogs on their master's clock (their radio sync records), and
each insole on the master's clock against its foot Physilog (audit_core's breakpoint search and correction). Every
comparison is the NCC of the same channels, both low-passed alike (signals.smoothing_text()), a stream's clipped
samples (data.compared()) left out."""

import numpy as np
from scipy.interpolate import CubicSpline

from audit_core.sigproc import masked_ncc_curve

from . import settings as S
from .settings import INSOLE_FPS
from .signals import magnitudes


def sync_map(rec, is_master):
    """(a, b): a Physilog's own time s (from its first sample) on its master's clock, a + b s, the least-squares
    line through its sync records (data.load_physilog()); (0, 1) for the master. Also the records' residual RMS (s)."""
    if is_master:
        return 0.0, 1.0, 0.0
    own, master = rec['sync']
    b, a = np.polyfit(own, master, 1)
    return float(a), float(b), float(np.std(master - (a + b * own)))


def physilog_sync(physilogs, master):
    """Every Physilog of a session on the master's clock (sync_map()): per site its line (a, b), rate (ppm) and
    records (count, residual RMS ms), and per record its time on the master clock (s) and residual (ms) for the
    page; the master's own entry has none."""
    out = {}
    for site, rec in physilogs.items():
        a, b, rms = sync_map(rec, site == master)
        own, m = rec['sync']
        out[site] = dict(a=a, b=b, rate_ppm=(b - 1) * 1e6, n=len(own), rms_ms=rms * 1000, master=site == master,
                         at=m, residual_ms=(m - (a + b * own)) * 1000)
    return out


def peak_ncc(lags, r):
    """(NCC, margin) at the curve's maximum; margin: the maximum over the best NCC at least clock.margin_exclude_s
    away. NaN points (no NCC there) are left out."""
    j = int(np.nanargmax(r))
    far = (np.abs(lags - lags[j]) >= S.CLOCK_MARGIN_EXCLUDE_S) & np.isfinite(r)
    return float(r[j]), float(r[j] - r[far].max()) if far.any() else np.nan


def mean_curve(curves):
    """The mean of NCC curves over the same lags, each NaN where it has no NCC (masked_ncc_curve(): too few samples
    compared there, e.g. a Physilog clipped in fast gait): per lag the mean of those with one, NaN where fewer than
    half have one. A missing NCC is no evidence against that lag."""
    c = np.asarray(curves)
    have = np.isfinite(c).sum(axis=0)
    with np.errstate(invalid='ignore'):
        return np.where(have >= len(c) / 2, np.nansum(c, axis=0) / np.maximum(have, 1), np.nan)


def filled(curve):
    """An NCC curve with its NaN points at its lowest NCC: for a spline through it (no maximum lies there)."""
    return np.where(np.isfinite(curve), curve, np.nanmin(curve))


def on_grid(grid, x, y, segs, bridge=False):
    """A series ``y`` whose samples belong at the times ``x`` (s), interpolated onto the times ``grid`` within each
    segment only (samples [a, b) of y): NaN where no segment reaches or y is NaN (``bridge``: interpolated across
    its NaN samples instead), the later segment where two do. For low-passed series only."""
    out = np.full(len(grid), np.nan)
    for a, b in segs:
        inside = (grid >= x[a]) & (grid <= x[b - 1])
        ok = np.isfinite(y[a:b])
        if ok.sum() > 1:
            v = np.interp(grid[inside], x[a:b][ok], y[a:b][ok])
            near = bridge or np.interp(grid[inside], x[a:b], ok.astype(float)) > 1 - 1e-9
            out[inside] = np.where(near, v, np.nan)
    return out


def lowpassed(y, fps):
    """``y`` low-passed at newton.lowpass_hz (zero phase; its NaN bridged for the filter and NaN again after)."""
    from audit_core import sigproc
    return np.where(np.isfinite(y), sigproc.lowpass(sigproc.bridge_gaps(y), fps), np.nan)


def insole_forces(insoles, fits):
    """Each insole's total force on a 100 Hz grid of the master clock where both insoles are (on their frames, placed
    by the coarse lag and by the correction, fit.insole_master_fit() in ``fits``): the grid (s on the master clock)
    and per foot its force as placed and as corrected, each low-passed at newton.lowpass_hz and (key + '_raw') as
    recorded; None without both insoles."""
    if any(fits[foot] is None for foot in fits):
        return None
    series = {}
    for foot, r in fits.items():
        _, j, held = insole_frames(insoles[foot])
        f = np.where(held, insoles[foot]['force'][j], np.nan)
        start = r['T0'] + r['lag'] - r['shown']['master_start']
        series[foot] = dict(placed=(start + np.arange(len(f)) / INSOLE_FPS, [(0, len(f))]),
                            corrected=(start + r['tau'], r['segs']), y=(f, lowpassed(f, INSOLE_FPS)))
    lo = max(s[k][0][0] for s in series.values() for k in ('placed', 'corrected'))
    hi = min(s[k][0][-1] for s in series.values() for k in ('placed', 'corrected'))
    grid = np.arange(np.ceil(lo * INSOLE_FPS), np.floor(hi * INSOLE_FPS) + 1) / INSOLE_FPS
    feet = {foot: {f'{k}{suffix}': on_grid(grid, s[k][0], s['y'][i], s[k][1])
                   for k in ('placed', 'corrected') for i, suffix in ((0, '_raw'), (1, ''))}
            for foot, s in series.items()}
    from audit_core import reporting
    for foot, src in series.items():
        valid = reporting.guarded(np.isfinite(src['y'][0]), INSOLE_FPS).astype(float)
        for state in ('placed', 'corrected'):
            feet[foot][state + '_support'] = on_grid(grid, src[state][0], valid, src[state][1]) > 1 - 1e-9
    return dict(grid=grid, feet=feet)


def newton_check(forces, phy, sync):
    """Newton's second law at the centre of mass as a check of the insoles' clocks (nothing is fitted): the force sum
    F_L + F_R (``forces``: insole_forces()) against the |acc| of the Physilog ``phy`` near the centre of mass
    (newton.site; on the master clock by ``sync``, its (a, b); |a + g| ~ g + a_z where the vertical acc dominates;
    its samples not compared left out), both low-passed at newton.lowpass_hz, on the forces' grid. Returns the grid,
    the force sum as placed and as corrected and the reference, each low-passed and (key + '_raw') as recorded, for
    display; and the NCC as placed / corrected; None without the forces."""
    from audit_core import sigproc
    if forces is None:
        return None
    grid = forces['grid']
    acc = np.where(phy['compared'], np.linalg.norm(phy['acc'], axis=1) * S.G, np.nan)
    at = sync[0] + sync[1] * np.arange(len(acc)) / phy['fps']
    whole = [(0, len(acc))]
    out = dict(grid=grid, ref=on_grid(grid, at, lowpassed(acc, phy['fps']), whole),
               ref_raw=on_grid(grid, at, acc, whole))
    for k in ('placed', 'corrected', 'placed_raw', 'corrected_raw'):
        out[k] = sum(f[k] for f in forces['feet'].values())
    out['ncc'] = (sigproc.ncc0(out['placed'], out['ref']), sigproc.ncc0(out['corrected'], out['ref']))
    from audit_core import reporting as R
    rv = R.guarded(np.isfinite(phy['acc']).all(axis=1), phy['fps']) & phy['compared']
    reference_valid = on_grid(grid, at, rv.astype(float), whole) > 1 - 1e-9
    metric = R.validation(out['placed'], out['corrected'], out['ref'], INSOLE_FPS, name='pelvis',
        before_kind='coarse_lag', clock='master Physilog', origin_s=float(grid[0]),
        before_valid=np.logical_and.reduce([f['placed_support'] for f in forces['feet'].values()]),
        after_valid=np.logical_and.reduce([f['corrected_support'] for f in forces['feet'].values()]),
        reference_valid=reference_valid)
    R.attach(out, metric)
    return out


# --- the master clock on the QTM clock ---

def marker_set(markers, names):
    """The markers ``names`` (frames, k, 3) with their missing frames interpolated, and the frames OMC is trusted in:
    not within omc.dropout_margin_s of a frame any of them is missing in (the interpolation bends the positions,
    which the differentiation and its filters spread out)."""
    from audit_core import sigproc
    pts = np.stack([markers[n] for n in names], axis=1)
    lost = ~np.isfinite(pts).all(axis=(1, 2))
    m = int(round(S.OMC_DROPOUT_MARGIN_S * S.OMC_FPS))
    valid = ~(np.convolve(lost.astype(float), np.ones(2 * m + 1), 'same') > 0)
    return sigproc.bridge_gaps(pts.reshape(len(pts), -1)).reshape(pts.shape), valid


def rigid_rotation(points):
    """The orientation (scipy Rotation, frames) of a rigid marker set (frames, k, 3): per frame the least-squares
    rotation (Kabsch) taking the first frame's centred markers onto that frame's."""
    from scipy.spatial.transform import Rotation
    q = points - points.mean(axis=1, keepdims=True)
    u, _, vt = np.linalg.svd(np.einsum('ki,nkj->nij', q[0], q))
    v, ut = np.transpose(vt, (0, 2, 1)), np.transpose(u, (0, 2, 1))
    v[:, :, 2] *= np.sign(np.linalg.det(v @ ut))[:, None]
    return Rotation.from_matrix(v @ ut)


def omc_reference(markers, names, spin):
    """An OMC reference from the markers ``names``: |a + g z| (m/s^2) of their centre and, with ``spin``, the |angular
    velocity| (rad/s) of their least-squares rotation, (frames, channels); and the frames it is trusted in. Without
    ``spin`` (the rod's two markers: no spin about the rod) no glitch filter either (the impact is no glitch)."""
    from audit_core import sigproc
    pts, valid = marker_set(markers, names)
    acc = np.linalg.norm(sigproc.omc_derivative(pts.mean(axis=1), S.OMC_FPS, robust=spin) + [0, 0, S.G], axis=1)
    if not spin:
        return acc[:, None], valid
    return np.column_stack([acc, sigproc.omc_angular_speed(rigid_rotation(pts), S.OMC_FPS)]), valid


def physilog_on_master(phy, sync):
    """A Physilog on the master clock (``sync``: its (a, b)): per sample its master time (s from the master's header
    start), its |acc| and |angular velocity| low-passed (magnitudes()), its samples not compared bridged, and which
    are compared."""
    from audit_core import sigproc
    m = magnitudes(phy['acc'], phy['gyr'], phy['fps'])
    ok = phy['compared'] & np.isfinite(m['acc_m'])
    ch = np.column_stack([sigproc.bridge_gaps(np.where(ok, m[f'{c}_m'], np.nan)) for c in ('acc', 'angvel')])
    return sync[0] + sync[1] * np.arange(len(ch)) / phy['fps'], ch, ok


def master_lag(x, valid, q_start, rec, master_start):
    """Where an OMC reference ``x`` (frames, channels; trusted where ``valid``) lies on a Physilog's recording (``rec``:
    physilog_on_master(), the same channels first): placed by the local times (QTM's start ``q_start``, the master's
    header start ``master_start``, epoch s both), the NCC over lags within +/- qtm.search_s, its maximum read by
    spline_peak(). Returns the lag (s: the master's local time minus QTM's at the recording), the NCC and its margin
    (peak_ncc()) and the NCC over the lags (the lags are the same for every recording: -qtm.search_s to +qtm.search_s
    every frame; NaN where too few samples are compared); None without enough samples."""
    pm, ch, ok = rec
    n, R = len(x), int(round(S.QTM_SEARCH_S * S.OMC_FPS))
    grid = q_start - master_start + np.arange(-R, n + R) / S.OMC_FPS
    yv = (grid >= pm[0]) & (grid <= pm[-1]) & (np.interp(grid, pm, ok.astype(float)) > 1 - 1e-9)
    if yv.sum() < n or valid.sum() < n / 2:
        return None
    y = np.column_stack([np.interp(grid, pm, ch[:, k]) for k in range(x.shape[1])])
    xs = np.where(valid[:, None], (x - x[valid].mean(axis=0)) / x[valid].std(axis=0), 0.0)
    r = masked_ncc_curve(xs, (y - y[yv].mean(axis=0)) / y[yv].std(axis=0), yv, valid)
    if not np.isfinite(r).any():
        return None
    lags = np.arange(-R, R + 1) / S.OMC_FPS
    return (spline_peak(lags, r)[0], *peak_ncc(lags, r), r)


def spline_peak(lags, curve):
    """The maximum of an NCC curve over ``lags`` read by the cubic spline through its points (as joint_line() reads
    it), within a frame of its largest point, to 0.01 ms (NaN points left out: filled()). Returns (lag s, NCC)."""
    j = int(np.nanargmax(curve))
    fine = np.clip(lags[j] + np.arange(-1, 1.00001, 0.001) / S.OMC_FPS, lags[0], lags[-1])
    r = CubicSpline(lags, filled(curve))(fine)
    return float(fine[np.argmax(r)]), float(r.max())


def joint_line(curves, m, d0, rate0, fixed_rate=False):
    """The line d(m) = offset + rate (m - centre) (s) maximizing the sum over the recordings of their NCC curves
    (``curves``: per recording its NCC over the lags of master_lag(), at its master time ``m``) read at d(m), each by a
    cubic spline through its points; searched around (``d0`` at the centre, ``rate0`` ppm), offsets within +/- 50 ms
    and rates within +/- 50 ppm (only ``rate0`` with ``fixed_rate``), coarse (1 ms, 1 ppm) then fine (0.02 ms,
    0.02 ppm) around the coarse best. Returns (offset s at centre, rate ppm, centre, the summed NCC, the search: per
    grid (coarse, fine) its offsets (ms), rates (ppm) and the recordings' mean NCC, offsets x rates)."""
    R = int(round(S.QTM_SEARCH_S * S.OMC_FPS))
    lags = np.arange(-R, R + 1) / S.OMC_FPS
    splines = [CubicSpline(lags, filled(c)) for c in curves]
    centre = float(np.mean(m))
    dm = np.asarray(m) - centre

    search = {}

    def best(name, offsets, rates):
        O, P = np.meshgrid(offsets, rates, indexing='ij')
        total = sum(sp(np.clip(O + P * 1e-6 * x, lags[0], lags[-1])) for sp, x in zip(splines, dm))
        i, k = np.unravel_index(np.argmax(total), total.shape)
        search[name] = dict(offsets=offsets * 1000, rates=rates, ncc=total / len(curves))
        return offsets[i], rates[k], float(total[i, k])

    span = lambda half, step: np.zeros(1) if fixed_rate else np.arange(-half, half + step / 2, step)
    o, p, _ = best('coarse', d0 + np.arange(-0.05, 0.05001, 0.001), rate0 + span(50, 1.0))
    o, p, score = best('fine', o + np.arange(-0.002, 0.00201, 0.00002), p + span(2, 0.02))
    return float(o), float(p), centre, score, search


def cluster_refs(rec, physilogs):
    """A trial's OMC references of the Physilogs' 4-marker clusters (omc_reference(), with the spin): {site: (x,
    valid)} for the sites in ``physilogs`` with their four markers in ``rec`` (data.qtm_recordings()), kept in it."""
    if 'refs' not in rec:
        rec['refs'] = {site: omc_reference(rec['markers'], [f'{site}{k}' for k in range(1, 5)], True)
                       for site in physilogs if all(f'{site}{k}' in rec['markers'] for k in range(1, 5))}
    return rec['refs']


def channels_on_master(physilogs, sync):
    """site -> physilog_on_master() of that Physilog (by ``sync``: physilog_sync()), each computed once."""
    cache = {}

    def get(site):
        if site not in cache:
            cache[site] = physilog_on_master(physilogs[site], (sync[site]['a'], sync[site]['b']))
        return cache[site]
    return get


def qtm_line(session, recordings, physilogs, sync, master, on_master, prior=None):
    """The master clock on the QTM clock: the master's local time minus QTM's, d(m) = offset + rate (m - centre), m
    the master time (s from its header start), a line through the anchors, the recordings whose start on the QTM
    clock is known (``recordings``: data.qtm_recordings(), the uncropped ones): each rod impact (the rod markers'
    |a + g z| vs the master's |acc|) and each Physilog's 4-marker cluster in an uncropped trial (|a + g z| and |ω| vs
    that Physilog's, on the master clock by ``sync``: physilog_sync(); ``on_master``: channels_on_master()), each at
    master_lag(), used where its NCC and
    margin are at least qtm.min_ncc and qtm.min_margin or it is in qtm.accepted_anchors (a reviewer's decision). A
    recording counts once: the mean of its used anchors' NCC curves (over the lags), held at its middle (a recording is
    too short for a rate of its own). The line is the one of the largest sum of the recordings' curves read at it
    (joint_line(), one step over all of them), from the line through their own peaks. A line needs two such
    recordings. Returns the line (offset ms at centre s, rate ppm, the summed NCC), the anchors (kind, recording,
    site, master time, d ms, NCC, margin, used, accepted, residual ms), the recordings fitted (master time, d ms:
    the peak of their curve, its NCC, residual ms against the line) and their residual RMS, the search (joint_line())
    and the recordings' curves (``curves``: recording -> its NCC over the lags), or the reason there is no line.
    With fewer than two such recordings the rate cannot be fitted: given ``prior`` (rate ppm, the sessions it is
    from: the other sessions with the same master), the rate is that and only the offset is searched ('prior' in the
    result); without, ``one_sided`` is set (main() runs the session again with its prior)."""
    master_start = physilogs[master]['start']
    anchors = []
    for rec in recordings:
        if rec['cropped']:
            continue
        if rec['kind'] == 'rod':
            pairs = [(master, omc_reference(rec['markers'], list(rec['markers']), False))]
        else:
            pairs = cluster_refs(rec, physilogs).items()
        for site, (x, valid) in pairs:
            found = master_lag(x, valid, rec['start'], on_master(site), master_start)
            if found is None:
                continue
            lag, ncc, margin, curve = found
            clear = ncc >= S.QTM_MIN_NCC and margin >= S.QTM_MIN_MARGIN
            accepted = not clear and f'{session}/{rec["name"]}' in S.QTM_ACCEPTED
            # the lag is the recording's mean shift: it holds at its middle (with a rate, not at its start)
            middle = rec['start'] - master_start + lag + (len(x) - 1) / (2 * S.OMC_FPS)
            anchors.append(dict(kind=rec['kind'], recording=rec['name'], site=site, m=middle, d_ms=lag * 1000,
                                ncc=ncc, margin=margin, used=clear or accepted, accepted=accepted, curve=curve))
    # One curve per recording: its clusters share its start's error on the QTM clock (they agree to a few ms within
    # a trial, the trials differ by ~10 ms), so they count once: the mean of its used anchors' curves.
    R = int(round(S.QTM_SEARCH_S * S.OMC_FPS))
    lags = np.arange(-R, R + 1) / S.OMC_FPS
    recordings_used, curves = [], []
    for name in dict.fromkeys(a['recording'] for a in anchors):
        used = [a for a in anchors if a['recording'] == name and a['used']]
        if used:
            curve = mean_curve([a['curve'] for a in used])
            if not np.isfinite(curve).any():
                continue
            peak, ncc = spline_peak(lags, curve)
            recordings_used.append(dict(recording=name, kind=used[0]['kind'], n=len(used), d_ms=peak * 1000,
                                        m=float(np.median([a['m'] for a in used])), ncc=ncc))
            curves.append(curve)
    for a in anchors:
        del a['curve']
    out = dict(anchors=anchors, recordings=recordings_used,
               curves={r['recording']: c for r, c in zip(recordings_used, curves)})
    m = np.array([r['m'] for r in recordings_used])
    fixed = len(recordings_used) < 2
    if not recordings_used or (fixed and prior is None):
        out['reason'] = (f'{len(recordings_used)} recording(s) with a clear anchor; a line needs two at different '
                         'times')
        out['one_sided'] = bool(recordings_used)
        return out
    if fixed:
        rate0, d0 = prior[0] * 1e-6, float(np.mean([r['d_ms'] / 1000 for r in recordings_used]))
        out['prior'] = dict(rate_ppm=prior[0], sessions=prior[1])
    else:
        # the start: the line through the recordings' own peaks; then the line of the largest summed NCC
        rate0, d0 = np.polyfit(m - m.mean(), [r['d_ms'] / 1000 for r in recordings_used], 1)
    offset, rate, centre, score, search = joint_line(curves, m, d0, rate0 * 1e6, fixed)
    for a in anchors + recordings_used:
        a['residual_ms'] = float(a['d_ms'] - (offset * 1000 + rate * 1e-3 * (a['m'] - centre)))
    out.update(offset_ms=offset * 1000, rate_ppm=rate, centre_s=centre, n_used=len(recordings_used),
               ncc_sum=score, search=search,
               rms_ms=float(np.sqrt(np.mean([r['residual_ms'] ** 2 for r in recordings_used]))))
    return out


def qtm_of_master(line, m, master_start):
    """Master times ``m`` (s from the master's header start) on the QTM clock (epoch s): the master's local time
    less d(m) (qtm_line())."""
    m = np.asarray(m)
    return master_start + m - (line['offset_ms'] + line['rate_ppm'] * 1e-3 * (m - line['centre_s'])) / 1000


def master_of_qtm(line, q, master_start):
    """QTM times ``q`` (epoch s) on the master clock (s from its header start): qtm_of_master() inverted."""
    q = np.asarray(q, float) - master_start
    m = q.copy()
    for _ in range(3):
        m = q + (line['offset_ms'] + line['rate_ppm'] * 1e-3 * (m - line['centre_s'])) / 1000
    return m


def crop_starts(recordings, physilogs, on_master, master_start, line, master):
    """Where each cropped trial's frames begin in its uncropped recording (``recordings``: data.qtm_recordings(); its
    start on the QTM clock is that of the uncropped recording): its frames placed on the master clock by the QTM line
    (``line``: qtm_line(), with its rate) at every whole-frame crop start from -qtm.crop_beyond_s to its largest
    possible (uncropped minus its frames) plus qtm.crop_beyond_s; at each, per Physilog's 4-marker cluster its
    |a + g z| and |ω| against that Physilog's (``on_master``: channels_on_master()), one NCC (masked_ncc_curve());
    the clusters' NCC curves averaged (mean_curve(): a cluster without an NCC at a start, too few of its samples
    compared there, is left out of it). Found where the mean curve's maximum is at least qtm.min_ncc with margin
    (peak_ncc()) at least qtm.min_margin, lies in the possible range (or within qtm.crop_agree_frames of it, then
    taken at its end: QTM's start stamps are off by a frame at times), and each
    cluster's own maximum is within qtm.crop_agree_frames of it: a periodic movement (gait, running) repeats every
    cycle, so its peaks are seldom clear. Returns per cropped trial: recording, crop start (frames; None where not
    found), the mean curve's best start (frames) and its best within the possible range (``likely``: the most likely
    where none is found), NCC, margin, clusters, clusters agreeing, the largest start, why it is not found (or None)
    and the mean curve (``curve``: crop starts s, NCC); the trials without a cluster are left out. A cropped rod
    impact likewise, its rod markers' |a + g z| against the master's (``master``) |acc|: its one curve (kind 'rod')."""
    out = []
    beyond = int(round(S.QTM_CROP_BEYOND_S * S.OMC_FPS))
    for rec in recordings:
        if not rec['cropped'] or rec['kind'] not in ('trial', 'rod'):
            continue
        n, top = rec['frames'], rec['uncropped'] - rec['frames']
        row = dict(recording=rec['name'], kind=rec['kind'], crop=None, best=None, ncc=np.nan, margin=np.nan,
                   clusters=0, agree=0, top=top, reason=None)
        out.append(row)
        j = np.arange(-beyond, top + n + beyond)
        m = master_of_qtm(line, rec['start'] + j / S.OMC_FPS, master_start)
        curves, peaks = [], []
        refs = (cluster_refs(rec, physilogs) if rec['kind'] == 'trial' else
                {master: (rec['rod']['acc'][:, None], np.isfinite(rec['rod']['acc']))})
        for site, (x, valid) in refs.items():
            pm, ch, ok = on_master(site)
            yv = (m >= pm[0]) & (m <= pm[-1]) & (np.interp(m, pm, ok.astype(float)) > 1 - 1e-9)
            if yv.sum() < n or valid.sum() < n / 2:
                continue
            y = np.column_stack([np.interp(m, pm, ch[:, k]) for k in range(x.shape[1])])
            xs = np.where(valid[:, None], (x - x[valid].mean(axis=0)) / x[valid].std(axis=0), 0.0)
            r = masked_ncc_curve(xs, (y - y[yv].mean(axis=0)) / y[yv].std(axis=0), yv, valid)
            if np.isfinite(r).any():
                curves.append(r)
                peaks.append(int(np.nanargmax(r)))
        r = mean_curve(curves) if curves else None
        if r is None or not np.isfinite(r[beyond:beyond + top + 1]).any():
            out.pop()
            continue
        k = int(np.nanargmax(r))
        lags = (np.arange(len(r)) - beyond) / S.OMC_FPS
        row['curve'] = (lags, r)
        ncc, margin = peak_ncc(lags, r)
        agree = sum(abs(p - k) <= S.QTM_CROP_AGREE_FRAMES for p in peaks)
        row.update(best=k - beyond, likely=int(np.nanargmax(r[beyond:beyond + top + 1])), ncc=ncc, margin=margin,
                   clusters=len(curves), agree=agree)
        if not (ncc >= S.QTM_MIN_NCC and margin >= S.QTM_MIN_MARGIN):
            row['reason'] = f'not clear (NCC {ncc:.3f}, margin {margin:.3f})'
        elif agree < len(curves):
            row['reason'] = f'{len(curves) - agree} of {len(curves)} clusters peak elsewhere'
        elif not -S.QTM_CROP_AGREE_FRAMES <= k - beyond <= top + S.QTM_CROP_AGREE_FRAMES:
            row['reason'] = f'its peak ({(k - beyond) / S.OMC_FPS:.2f} s) out of the possible range'
        else:
            row['crop'] = int(np.clip(k - beyond, 0, top))
    return out


def insole_force_at(insoles, fits, m):
    """F_L + F_R at master times ``m`` (s from the master's header start): each insole's total force
    (data.load_insoles()) at its frames' corrected times (insole_master_fit() in ``fits``: T0 + lag + tau, the
    frames holding a sample), interpolated between them within each segment (on_grid(); a frame the insole's clock
    skips is bridged, a breakpoint is not); NaN beyond either insole."""
    total = 0.0
    for foot, r in fits.items():
        _, j, held = insole_frames(insoles[foot])
        t = r['T0'] + r['lag'] + r['tau'] - r['shown']['master_start']
        total = total + on_grid(m, t, np.where(held, insoles[foot]['force'][j], np.nan), r['segs'], bridge=True)
    return total


def jump_check(recordings, insoles, fits, master_start, line):
    """The jumps (data.qtm_recordings(), kind 'jump', with plates) against the insoles: the plates' vertical force
    summed (on QTM's clock) against the insoles' total forces summed, F_L + F_R as corrected (insole_force_at(): the
    ``insoles`` by their ``fits``), placed by the QTM line (``line``: qtm_line(), with its rate) at every
    whole-frame start from -qtm.crop_beyond_s to its largest possible (uncropped minus its frames; 0 for an uncropped
    jump) plus qtm.crop_beyond_s, one NCC each (masked_ncc_curve()). A jump is aperiodic (crouch, push-off, flight at
    no force, landing), so its peak is clear. An uncropped jump checks the line: residual_ms, its peak's start
    (spline_peak()) minus QTM's (negative: the insoles' force comes earlier on the QTM clock than the plates'; the
    insoles' force lags or leads their IMU, so a constant part is theirs: their spread and trend over the session
    check the line, not their size). A cropped one gets its crop start as crop_starts() does: found where the peak is
    clear (qtm.min_ncc, qtm.min_margin) and in the possible range (or within qtm.crop_agree_frames of it), else the
    most likely (``likely``: its highest NCC in the range). Returns per jump: recording, cropped, master time at its
    middle (m), best start (frames), likely, crop (None where not found), NCC, margin, largest start, residual_ms
    (uncropped; else None), why the crop start is not found (or None) and the NCC curve (``curve``: starts s, NCC)."""
    if not insoles or any(fits[foot] is None for foot in fits):
        return []
    out = []
    beyond = int(round(S.QTM_CROP_BEYOND_S * S.OMC_FPS))
    for rec in recordings:
        if rec['kind'] != 'jump' or rec.get('plates_fz') is None:
            continue
        n, top = rec['frames'], rec['uncropped'] - rec['frames']
        j = np.arange(-beyond, top + n + beyond)
        m = master_of_qtm(line, rec['start'] + j / S.OMC_FPS, master_start)
        y = insole_force_at(insoles, fits, m)
        yv = np.isfinite(y)
        if yv.sum() < n:
            continue
        y = np.where(yv, y, 0.0)
        x = rec['plates_fz']
        r = masked_ncc_curve(((x - x.mean()) / x.std())[:, None], ((y - y[yv].mean()) / y[yv].std())[:, None], yv)
        if not np.isfinite(r[beyond:beyond + top + 1] if rec['cropped'] else r).any():
            continue
        lags = (np.arange(len(r)) - beyond) / S.OMC_FPS
        k = int(np.nanargmax(r))
        ncc, margin = peak_ncc(lags, r)
        row = dict(recording=rec['name'], cropped=rec['cropped'],
                   m=float(master_of_qtm(line, rec['start'] + n / (2 * S.OMC_FPS), master_start)), best=k - beyond,
                   likely=int(np.nanargmax(r[beyond:beyond + top + 1])) if rec['cropped'] else 0, crop=None,
                   ncc=ncc, margin=margin, top=top,
                   residual_ms=None, reason=None, curve=(lags, r))
        if not rec['cropped']:
            row['residual_ms'] = spline_peak(lags, r)[0] * 1000
        elif not (ncc >= S.QTM_MIN_NCC and margin >= S.QTM_MIN_MARGIN):
            row['reason'] = f'not clear (NCC {ncc:.3f}, margin {margin:.3f})'
        elif not -S.QTM_CROP_AGREE_FRAMES <= k - beyond <= top + S.QTM_CROP_AGREE_FRAMES:
            row['reason'] = f'its peak ({(k - beyond) / S.OMC_FPS:.2f} s) out of the possible range'
        else:
            row['crop'] = int(np.clip(k - beyond, 0, top))
        out.append(row)
    return out


def cluster_ncc(recordings, physilogs, on_master, master_start, line):
    """Per trial the Physilogs against their 4-marker clusters (``recordings``: data.qtm_recordings(), a cropped trial
    at its 'crop' (frames; crop_starts(): found or the most likely), without one left out): each cluster's |a + g z|
    and |ω| against its Physilog's (``on_master``: channels_on_master()), each channel of each cluster standardized
    over its frames compared. Placed by the local times (before: QTM's start, the master's header start; a cropped
    trial at crop 0, where its start is not recorded) and by the QTM line (``line``: qtm_line()) with the crop start
    (after). Returns per trial (in recording order) a dict: recording, cropped, crop_found (None for an uncropped
    trial), NCC (before, after; one multichannel NCC over its clusters), RMS (before, after; of the standardized
    channels' difference scaled to the cluster's |a + g z| standard deviation over its trusted frames, the same both
    placed, m/s^2; each cluster's mean square over its frames compared, the clusters weighted alike: their frames
    compared differ with the placement, e.g. a foot Physilog clipped in fast gait), margin (after: the trial shifted
    by whole-frame lags within +/- display.margin_range_s, the NCC peak over the best at least
    display.margin_exclude_ms from it; its clusters' NCC curves averaged, weighted by their frames) and clusters."""
    from audit_core import params as P
    from audit_core import sigproc
    R, excl = int(round(P.MARGIN_RANGE_S * S.OMC_FPS)), int(round(P.MARGIN_EXCLUDE_MS * S.OMC_FPS / 1000))
    z = lambda v: (v - v.mean(axis=0)) / v.std(axis=0)
    out = []
    for rec in recordings:
        if rec['kind'] != 'trial' or (rec['cropped'] and rec.get('crop') is None):
            continue
        pairs = {'before': [], 'after': []}
        sq = {'before': [], 'after': []}
        curve, weight = np.zeros(2 * R + 1), 0
        for site, (x, valid) in cluster_refs(rec, physilogs).items():
            pm, ch, ok = on_master(site)
            covered = lambda m: (m >= pm[0]) & (m <= pm[-1]) & (np.interp(m, pm, ok.astype(float)) > 1 - 1e-9)
            n = len(x)
            scale = x[valid, 0].std()
            q = rec['start'] + np.arange(-R, n + R) / S.OMC_FPS
            for key, m in (('before', q - master_start),
                           ('after', master_of_qtm(line, q + (rec.get('crop') or 0) / S.OMC_FPS, master_start))):
                mid = m[R:R + n]
                use = valid & covered(mid)
                if use.sum() < n / 2:
                    continue
                y = np.column_stack([np.interp(mid[use], pm, ch[:, k]) for k in range(x.shape[1])])
                zx, zy = z(x[use]), z(y)
                pairs[key].append((zx, zy))
                sq[key].append(float((((zx - zy) * scale) ** 2).sum(axis=1).mean()))
                yv = covered(m)
                if key != 'after' or yv.sum() < n:
                    continue
                yy = np.column_stack([np.interp(m, pm, ch[:, k]) for k in range(x.shape[1])])
                xs = np.where(valid[:, None], (x - x[valid].mean(axis=0)) / x[valid].std(axis=0), 0.0)
                r = masked_ncc_curve(xs, (yy - yy[yv].mean(axis=0)) / yy[yv].std(axis=0), yv, valid)
                if np.isfinite(r).all():
                    curve += use.sum() * r
                    weight += use.sum()
        if not pairs['after']:
            continue
        ncc = [sigproc.ncc0(np.concatenate([a for a, _ in pairs[k]]), np.concatenate([b for _, b in pairs[k]]))
               if pairs[k] else np.nan for k in ('before', 'after')]
        rms = [float(np.sqrt(np.mean(sq[k]))) if sq[k] else np.nan for k in ('before', 'after')]
        margin = np.nan
        if weight:
            curve /= weight
            j = int(np.argmax(curve))
            far = np.abs(np.arange(len(curve)) - j) >= excl
            margin = float(curve[j] - curve[far].max())
        out.append(dict(recording=rec['name'], cropped=rec['cropped'],
                        crop_found=rec.get('crop_found') if rec['cropped'] else None, ncc=ncc, rms=rms,
                        margin=margin, clusters=len(pairs['after'])))
    return out


def insole_frames(ins):
    """An insole's samples on an even INSOLE_FPS grid of its .go clock: frame k at T0 + k / INSOLE_FPS (epoch s; T0 the
    first whole frame from its first sample), each frame holding the sample nearest it where that is within half a
    frame (none in a gap, nor in a frame the clock, a little slower than the grid, skips). Returns T0, the sample
    index per frame and whether the frame holds it."""
    t = ins['t']
    T0 = np.ceil(t[0] * INSOLE_FPS) / INSOLE_FPS
    T = T0 + np.arange(int(np.floor((t[-1] - T0) * INSOLE_FPS)) + 1) / INSOLE_FPS
    j = np.clip(np.searchsorted(t, T), 1, len(t) - 1)
    j = np.where(np.abs(t[j - 1] - T) < np.abs(t[j] - T), j - 1, j)
    return T0, j, np.abs(t[j] - T) <= 0.5 / INSOLE_FPS


def insole_master_fit(ins, phy, sync, master_start):
    """One insole (data.load_insoles() of a foot) on the master Physilog's clock, against its foot Physilog
    (data.load_physilog(); on the master clock by ``sync``, its (a, b) of sync_map()). The insole's samples on the
    frames of insole_frames(), the Physilog placed on them by the absolute times (its master clock from the master's
    header start ``master_start``, the insole's from its start_time), both low-passed alike (magnitudes()), a
    stream's samples not compared (data.compared()) left out. First the NCC maximum of the whole recordings over
    lags within +/- (clock.insole_search_s + clock.physilog_search_s) (the two wall clocks' errors added: ``lag``,
    whole frames, the Physilog at absolute time T + lag matching the insole at T), then audit_core's breakpoint
    search, drift merge, misfit check and correction with the Physilog placed at T + lag as the reference.

    Returns the pair as the audit_core take pages use it: the correction (fitting.correct(): offsets d in ms against
    that placement, at the segments' centres in s from T0) with tests, breakpoints, tau, NCC and residual RMS (as
    placed by the coarse lag, corrected), margin and the check (fitting.residual_breakpoints()); T0, lag (s) and the
    coarse NCC curve (``coarse_curve``: lags s, NCC), its peak and margin;
    the insole's clock against the master's, per segment: insole time minus master time (s since the master's
    header start, both) = (d - 1000 lag) ms + rate (t - centre), t the insole's time from T0 (``offsets_abs_ms``);
    and the curves to draw (``shown``: both sides' magnitudes low-passed and, '_raw', as recorded, the
    insole's per frame, NaN where not compared, the Physilog's per sample at ``physilog_x``, s on the master
    clock). None where no lag compares enough of the two (masked_ncc_curve()): no coarse lag, no fit."""
    from audit_core import fitting, sigproc
    a, b = sync
    T0, j, held = insole_frames(ins)
    n = len(j)
    T = T0 + np.arange(n) / INSOLE_FPS
    keep = held & ins['compared'][j]
    m = magnitudes(np.where(keep[:, None], ins['acc'][j], np.nan), np.where(keep[:, None], ins['gyr'][j], np.nan),
                   INSOLE_FPS, insole=True)
    pt = master_start + a + b * np.arange(len(phy['acc'])) / phy['fps']
    mp = magnitudes(phy['acc'], phy['gyr'], phy['fps'])
    pok = phy['compared'] & np.isfinite(mp['acc_m'])
    pch = np.column_stack([sigproc.bridge_gaps(np.where(pok, mp[f'{c}_m'], np.nan)) for c in ('acc', 'angvel')])
    valid_at = lambda T: (T >= pt[0]) & (T <= pt[-1]) & (np.interp(T, pt, pok.astype(float)) > 1 - 1e-9)
    # the coarse lag: the insole's frames against the Physilog on the same grid, R frames beyond either end
    R = int(round((S.CLOCK_INSOLE_SEARCH_S + S.CLOCK_PHYSILOG_SEARCH_S) * INSOLE_FPS))
    Tw = T0 + np.arange(-R, n + R) / INSOLE_FPS
    yv = valid_at(Tw)
    x = np.column_stack([sigproc.bridge_gaps(m[f'{c}_m']) for c in ('acc', 'angvel')])
    x = np.where(keep[:, None], (x - x[keep].mean(axis=0)) / x[keep].std(axis=0), 0.0)
    y = np.column_stack([np.interp(Tw, pt, c) for c in pch.T])
    lc = masked_ncc_curve(x, (y - y[yv].mean(axis=0)) / y[yv].std(axis=0), yv, keep)
    if not np.isfinite(lc).any():
        return None
    lc = np.nan_to_num(lc, nan=-1.0)
    lags = np.arange(-R, R + 1) / INSOLE_FPS
    coarse_ncc, coarse_margin = peak_ncc(lags, lc)
    lag = float(lags[int(np.argmax(lc))])
    # the pair on the insole's frames: the Physilog at T + lag (a cubic spline through its low-passed samples)
    Tr = T + lag
    inside = (Tr >= pt[0]) & (Tr <= pt[-1])
    ref_raw = np.full((n, 2), np.nan)
    ref_raw[inside] = CubicSpline(pt, pch, axis=0)(Tr[inside])
    names = ('acc', 'angvel')
    _, ins_ch, ref = sigproc.foot_channels({c: m[c] for c in names}, {c: m[f'{c}_m'] for c in names},
                                           {c: ref_raw[:, k] for k, c in enumerate(names)})
    ins_ch, ref = sigproc.bridge_gaps(ins_ch), sigproc.bridge_gaps(ref)
    scored = np.zeros(n, bool)
    scored[sigproc.scored(n, INSOLE_FPS)] = True
    use0 = scored & keep & valid_at(Tr)
    # Physilog filter edges belong to its own recording, mapped by the sync
    # slope to the master clock, rather than to the insole's numeric ends.
    ref_use = valid_at(Tr) & (Tr >= pt[0] + b * S.EDGE_S) & (Tr <= pt[-1] - b * S.EDGE_S)
    t = np.arange(n) / INSOLE_FPS

    def fit(breakpoints, shifts):
        corr = fitting.correct(ins_ch, ref, breakpoints, shifts, INSOLE_FPS, use=keep, ref_use=ref_use)
        tau = fitting.corrected_times(n, INSOLE_FPS, corr)
        ref_at = sigproc.at_times(ref, tau, INSOLE_FPS, ref_use=ref_use)
        use = use0 & np.isfinite(ref_at).all(axis=1) & valid_at(T0 + tau + lag)
        return corr, sigproc.ncc0(ins_ch[use], ref_at[use]), tau, ref_at, use

    tests, breakpoints, shifts = fitting.find_breakpoints(
        ins_ch, ref, INSOLE_FPS, use=keep, ref_use=ref_use)
    breakpoints, shifts, best = fitting.merge_drift(tests, breakpoints, shifts, fit)
    breakpoints, shifts, (corr, ncc, tau, ref_at, use), _ = fitting.misfit_check(tests, breakpoints, shifts, best, fit)
    out = dict(corr, tests=tests, breakpoints=breakpoints, tau=tau,
                ncc=(sigproc.ncc0(ins_ch[use0], ref[use0]), ncc),
                rms=(sigproc.rms(ins_ch[use0], ref[use0]), sigproc.rms(ins_ch[use], ref_at[use])),
                margin=fitting.peak_margin(ins_ch, ref, corr, INSOLE_FPS, use=use0, ref_use=ref_use),
                check=fitting.residual_breakpoints(ins_ch, ref_at, use, INSOLE_FPS, lambda v: np.interp(v, t, tau)),
                T0=float(T0), lag=lag, coarse_ncc=coarse_ncc, coarse_margin=coarse_margin, coarse_curve=(lags, lc),
                offsets_abs_ms=[d - 1000 * lag for d in corr['offsets']],
                shown=dict(master_start=master_start, physilog_x=pt - master_start,
                           **{f'{side}_{c}{v}': src[c + k] for side, src in (('insole', m), ('physilog', mp))
                              for c in ('acc', 'angvel') for v, k in (('', '_m'), ('_raw', ''))}))

    from .metrics import foot_report
    return foot_report(out, ins_ch, ref, ref_raw, m, keep, pok, pt, Tr, ref_use,
                       np.isfinite(phy['acc']).all(axis=1) & np.isfinite(phy['gyr']).all(axis=1), phy['fps'], held)
