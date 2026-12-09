"""Signal processing shared by the audits: filters, the OMC-style derivatives and their glitch filter,
the feet's channels, NCC and residual, references at sub-frame times, and the windowed NCC delta."""

import numpy as np
from scipy.fft import next_fast_len
from scipy.ndimage import median_filter
from scipy.signal import butter, fftconvolve, filtfilt

from . import params as P, policy
from .resampling import interpolate as interp
from .reference import CubicReference, box_support

FEET = ['L_Foot', 'R_Foot']
# The channels a foot pair can be fitted on (methods.foot_channels): the |acc| and the |angular velocity|.
FOOT_CHANNEL_NAMES = ('acc', 'angvel')
FOOT_CHANNEL_SYMBOLS = {'acc': '|acc|', 'angvel': '|ω|'}


def lowpass(x, fps, cutoff_hz=None, order=None):
    """Zero-phase Butterworth low-pass along axis 0 (defaults: NCC_LP_HZ, NCC_LP_ORDER)."""
    b, a = butter(order or P.NCC_LP_ORDER, (cutoff_hz or P.NCC_LP_HZ) / (fps / 2))
    return filtfilt(b, a, x, axis=0)


def match_omc(x, fps, diffs=None, reference_fps=None):
    """Match a position-derived reference: low-pass per derivative and empirical
    [1,4,1]/6 smoothing per derivative, using the native reference frame step.
    This kernel approximates derivative smoothing; it is not its exact transfer.
    Processing interpolation adds no observations."""
    return policy.filter_signal(x, fps, cutoff_hz=P.OMC_LP_HZ, order=P.OMC_LP_ORDER,
        passes=P.OMC_CENTRAL_DIFFS if diffs is None else diffs, reference_fps=reference_fps, kernel=True)


def matched(x, fps, diffs=None, reference_fps=None):
    """The sensor side of breakpoints, correction, NCC and residual: smoothed like the OMC acc
    (match_omc()) if MATCH_OMC, else as released."""
    return match_omc(x, fps, diffs, reference_fps) if P.MATCH_OMC else x


def geometric_median_windows(v, half):
    """Euclidean geometric medians, initialized and iterated equivariantly.

    Smoothed Weiszfeld iterations avoid division by zero at repeated samples.
    All distances/tolerances are scalars, so a fixed rotation rotates the result.
    """
    windows = np.lib.stride_tricks.sliding_window_view(
        np.pad(v, ((half, half), (0, 0)), mode='edge'), 2 * half + 1, axis=0).transpose(0, 2, 1)
    centre = windows.mean(axis=1)
    scale = np.maximum(np.linalg.norm(windows-centre[:, None], axis=2).max(axis=1), 1.)
    for _ in range(40):
        distance = np.linalg.norm(windows-centre[:, None], axis=2)
        weight = 1 / np.maximum(distance, 1e-10*scale[:, None])
        update = np.einsum('nk,nkj->nj', weight, windows) / weight.sum(axis=1)[:, None]
        done = np.linalg.norm(update-centre, axis=1) <= 1e-9*scale
        centre = update
        if done.all():
            break
    return centre


def hampel_steps(s, fps, *, rotation_invariant=None):
    """The frame steps ``s`` (n or (n, channels); rates) with each step deviating from the median of the
    steps within +/- GLITCH_WINDOW_S by more than GLITCH_SIGMAS times their spread replaced by that median (a
    Hampel filter): a glitch of the OMC fit (a marker lost or swapped: the fit jumps within a frame or two) is
    an outlier there, real motion changes over several frames. The spread: 1.4826 x the median absolute
    deviation from the median within the window, at least its median over the take (standing still, the
    spread would vanish)."""
    # Vector references default to rotation-invariant geometric medians;
    # coordinate medians are an explicit option.
    h = max(2, int(round(P.GLITCH_WINDOW_S * fps)))
    if rotation_invariant is None:
        rotation_invariant = getattr(P, 'VECTOR_HAMPEL_MODE', 'rotation_invariant') == 'rotation_invariant'
    if not len(s):
        return s.copy()
    v = s.reshape(len(s), -1)
    med = (geometric_median_windows(v, h) if rotation_invariant and v.shape[1] > 1
           else median_filter(v, size=(2 * h + 1, 1), mode='nearest'))
    dev = np.linalg.norm(v - med, axis=1)
    spread = 1.4826 * median_filter(dev, size=2 * h + 1, mode='nearest')
    glitch = dev > P.GLITCH_SIGMAS * np.maximum(spread, np.median(spread))
    return np.where(glitch[:, None], med, v).reshape(s.shape)


def median_plateau_index(values, half=0):
    """Index of the peak of ``values`` after a centre-anchored median filter with half-width ``half``.

    Each filtered value is the median of the 2*half+1 values centred on it, the curve reflected beyond
    either end. Non-finite values are unavailable and enter the filter as -inf. The maximum of the
    filtered curve is taken over its first contiguous run of exactly equal values, at the midpoint of that
    run (an even run takes the upper middle index). Without a finite value the first index is returned."""
    v = np.asarray(values, float)
    if not len(v):
        return 0
    v = np.where(np.isfinite(v), v, -np.inf)
    if half > 0:
        v = median_filter(v, size=2 * half + 1, mode='reflect')
    i = int(np.argmax(v))
    if not np.isfinite(v[i]):
        return 0
    a, b = i, i
    while a > 0 and v[a - 1] == v[i]:
        a -= 1
    while b < len(v) - 1 and v[b + 1] == v[i]:
        b += 1
    return (a + b + 1) // 2


def deglitched(x, fps, *, rotation_invariant=None):
    """A position path ``x`` (n or (n, 3)) with its frame steps passed through hampel_steps() and integrated
    again from x[0]: a jump of the fit leaves no step (the path after it is shifted, which no derivative
    sees)."""
    d = hampel_steps(np.diff(x.astype(np.float64), axis=0) * fps, fps,
                     rotation_invariant=rotation_invariant) / fps
    return np.concatenate([x[:1], x[0] + np.cumsum(d, axis=0)])


def body_angular_velocity(rot, fps, robust=True, *, rotation_invariant=None):
    """The body-frame angular velocity (n, 3; rad/s) of the orientations ``rot`` (scipy Rotation, n, body to
    world): the rotation's frame steps log(R[k]^T R[k+1]) / dt, passed through hampel_steps() unless not
    ``robust``, averaged onto the frames (the central difference; the end frames take their one step). A gyro
    measures it turned by its constant mounting, which leaves the magnitude as it is."""
    s = (rot[:-1].inv() * rot[1:]).as_rotvec() * fps
    s = hampel_steps(s, fps, rotation_invariant=rotation_invariant) if robust else s
    return np.vstack([s[:1], (s[:-1] + s[1:]) / 2, s[-1:]])


def omc_angular_speed(rot, fps, robust=True, *, rotation_invariant=None):
    """The OMC foot's |angular velocity| (rad/s): body_angular_velocity() (glitches of the fit filtered out
    unless not ``robust``), its components low-passed like one differentiation of the OMC acc (one OMC_LP_HZ
    filtfilt)."""
    return angular_speed(rot, fps, cutoff_hz=P.OMC_LP_HZ, order=P.OMC_LP_ORDER,
                         robust=robust, rotation_invariant=rotation_invariant)


def angular_speed(rot, fps, *, cutoff_hz, order, robust=True, rotation_invariant=None):
    """Shared rotation derivative, component low-pass and vector magnitude."""
    return np.linalg.norm(lowpass(body_angular_velocity(rot, fps, robust,
        rotation_invariant=rotation_invariant), fps, cutoff_hz, order), axis=1)


def position_derivative(values, fps, *, cutoff_hz, order, derivatives=2):
    """Shared per-derivative component low-pass followed by native central difference."""
    x = values
    for _ in range(derivatives):
        x = np.gradient(lowpass(x, fps, cutoff_hz, order), axis=0)*fps
    return x


def omc_derivative(pos, fps, robust=True, *, rotation_invariant=None):
    """The acc of a position series (n, 3) the way PRISM derived the OMC acc: per differentiation an OMC_LP_HZ
    zero-phase low-pass, then a central difference (one-sided at the ends); the path deglitched() first unless
    not ``robust`` (PRISM's released acc: as without)."""
    x = deglitched(pos, fps, rotation_invariant=rotation_invariant) if robust else pos.astype(np.float64)
    return position_derivative(x, fps, cutoff_hz=P.OMC_LP_HZ, order=P.OMC_LP_ORDER,
                               derivatives=P.OMC_CENTRAL_DIFFS)


def foot_channels(display, aligned, ref, *, sensor_valid=None, reference_valid=None,
                  return_normalization=False):
    """A foot pair's channels FOOT_CHANNELS stacked (n, channels): the sensor as displayed and as used for
    alignment, and the reference; each argument maps the names in FOOT_CHANNEL_NAMES to 1-D series. The
    acc alone stays as it is. Otherwise each channel is standardized on each side (the sensor's by the mean
    and standard deviation of its version used for alignment) and scaled to the standard deviation of the
    reference acc: the channels then weigh alike in the NCC and the residual, the residual and
    correction.min_excitation keep the acc's units, and no constant (gravity in the acc, a gain or an
    offset) is left in the residual, where no shift could take it up."""
    from .channels import normalize
    result = normalize(display, aligned, ref, P.FOOT_CHANNELS, sensor_valid=sensor_valid,
                       reference_valid=reference_valid, raw_single=P.FOOT_CHANNELS == ['acc'])
    return result if return_normalization else result[:3]


def channel_nccs(aligned, ref, tau, fps, use0, use, ref_use=None):
    """Per channel of ``aligned`` its own NCC as released / corrected: ``aligned`` (the sensor as used
    for alignment) and ``ref`` map the names to 1-D series on the frame grid, or to CubicReference
    objects already on that grid; gaps stay unsupported. ``tau`` the corrected times,
    ``use0`` / ``use`` the frames counted as released / corrected; ``ref_use``
    independently marks valid reference frames before interpolation (series only)."""
    names = list(aligned)
    if not names:
        return {}
    t = np.arange(len(aligned[names[0]]))/fps

    def released(series):
        return series.at(t) if isinstance(series, CubicReference) else series

    def corrected(series):
        return series.at(tau) if isinstance(series, CubicReference) else at_times(series, tau, fps, ref_use=ref_use)

    return {c: (ncc0(aligned[c][use0], released(ref[c])[use0]),
                ncc0(aligned[c][use], corrected(ref[c])[use])) for c in names}


def breakpoint_scored(n, fps):
    """Sensor frames available to estimation in both stages: filter edges only, no lag pre-crop."""
    edge = int(round(P.EDGE_S * fps))
    return slice(edge, max(edge, n - edge))


def scored(n, fps):
    """Decision samples omit filter edges only, independently of the lag search range.

    Original observation masks and each mapping's valid reference queries are
    applied by callers. Candidate comparisons intersect those actual supports.
    """
    return breakpoint_scored(n, fps)


def decision_reference_support(reference, fps, ref_use=None):
    """Reference query eligibility, without changing interpolation knots or values."""
    valid = np.isfinite(np.asarray(reference))
    if valid.ndim > 1:
        valid = valid.all(axis=tuple(range(1, valid.ndim)))
    if ref_use is not None:
        valid &= ref_use
    edge = scored(len(valid), fps)
    valid[:edge.start] = False
    valid[edge.stop:] = False
    return valid


def ncc0(a, b):
    """Zero-lag NCC over the frames where both are defined. For (n, channels) it is multichannel: each
    channel demeaned, the products summed over the channels, normalized by the total energies."""
    if a.ndim == 1:
        a, b = a[:, None], b[:, None]
    ok = np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
    if ok.sum() < 2:
        return float('nan')
    a, b = a[ok] - a[ok].mean(axis=0), b[ok] - b[ok].mean(axis=0)
    denominator = np.sqrt((a*a).sum()*(b*b).sum())
    return float((a*b).sum()/denominator) if denominator > 0 else float('nan')


def rms(a, b):
    """RMS of the difference (its norm over the channels) over the frames where both are defined."""
    if not len(a):
        return float('nan')
    d = (a - b).reshape(len(a), -1)
    d = d[np.isfinite(d).all(axis=1)]
    return float(np.sqrt((d ** 2).sum(axis=1).mean()))


def at_times(x, tau, fps, ref_use=None):
    """x (1-D or (n, channels), on the frame grid) at the times tau (s) by a cubic spline through its
    valid continuous runs; NaN in gaps and beyond the recording. ``ref_use`` independently
    marks valid reference frames, including finite placeholders used for filtering.
    For the smooth references only (resampling a sensor's sharp samples would change them).
    Linear interpolation would low-pass by an amount that changes with the fraction
    of a frame, which makes NCC and residual kink at sub-frame times."""
    return CubicReference.from_samples(x, fps, ref_use).at(tau)


def common_reference_support(times, tc, rates, offsets, valid, fps):
    """Sensor samples valid throughout a rectangular offset/rate box.

    Thin native-grid wrapper over reference.box_support(), shared with
    CubicReference.common_support() so both paths keep identical semantics.
    """
    valid = np.asarray(valid, bool)
    starts = np.flatnonzero(valid & ~np.r_[False, valid[:-1]]) / fps
    ends = np.flatnonzero(valid & ~np.r_[valid[1:], False]) / fps
    return box_support(times, tc, rates, offsets, starts, ends)


def bridge_gaps(x):
    """x (1-D or (n, channels)) with its NaN frames filled by linear interpolation (the ends held), for
    filters that cannot take NaN."""
    if np.isfinite(x).all():
        return x
    y = x.reshape(len(x), -1).copy()
    i = np.arange(len(y))
    for k in range(y.shape[1]):
        ok = np.isfinite(y[:, k])
        if ok.any():
            y[:, k] = np.interp(i, i[ok], y[ok, k])
    return y.reshape(x.shape)


def sliding_ncc(a, b, fps, start_frame=0):
    """Over NCC_WIN_S windows every NCC_STEP_S: window center time (s) and NCC delta (NCC max within
    +/-NCC_MAXLAG_S minus NCC at zero lag).

    ``a`` and ``b`` are 1-D, or (n, channels) for a multichannel NCC: each channel is demeaned, both
    sides are scaled by their total (all-channel) energy, and the per-channel correlations are summed.
    That weights each channel by its variance and stays within [-1, 1]; unlike a magnitude it does not
    rectify zero-mean transients. ``start_frame`` keeps a global window stride
    when this calculation is restricted to a supported continuous run."""
    a, b = (lowpass(x, fps).reshape(len(x), -1) for x in (a, b))
    win, step, maxlag = (int(round(x * fps)) for x in (P.NCC_WIN_S, P.NCC_STEP_S, P.NCC_MAXLAG_S))
    starts = np.arange(start_frame, len(a) - win + 1, step)
    lags = np.arange(-maxlag, maxlag + 1)

    def windows(x):
        """All windows of x (windows, win, channels), demeaned and scaled by their total energy."""
        w = x[starts[:, None] + np.arange(win)]
        w = w - w.mean(axis=1, keepdims=True)
        return w / (np.sqrt((w ** 2).sum(axis=2).mean(axis=1))[:, None, None] + 1e-12)

    # all windows' cross-correlations at once, by FFT (zero-padded: no wrap-around); lag l at index l mod nfft
    nfft = next_fast_len(2 * win - 1)
    spec = np.fft.rfft(windows(a), nfft, axis=1) * np.conj(np.fft.rfft(windows(b), nfft, axis=1))
    r = np.fft.irfft(spec, nfft, axis=1).sum(axis=2)[:, lags % nfft] / (win - np.abs(lags))
    return (starts + win / 2) / fps, r.max(axis=1) - r[:, maxlag]


def sliding_ncc_with_gaps(a, b, fps, max_gap_s, valid_a=None, valid_b=None):
    """Windowed NCC delta with bounded, internal-only interpolation.

    A gap lasts its number of missing frames divided by fps. Only internal gaps
    no longer than max_gap_s are interpolated; recording ends are never held.
    Low-pass filtering and NCC operate separately inside each supported run.
    Window centres retain the recording's original stride. A window intersecting
    an unsupported run has NaN delta, including for all-missing or short inputs.
    Original arrays and validity masks are not modified.
    """
    if not np.isfinite(max_gap_s) or max_gap_s < 0:
        raise ValueError('max_gap_s must be finite and nonnegative')
    if len(a) != len(b):
        raise ValueError('NCC diagnostic inputs must share a frame grid')
    n = len(a)
    win, step = (int(round(x * fps)) for x in (P.NCC_WIN_S, P.NCC_STEP_S))
    starts = np.arange(0, max(0, n - win + 1), step)
    centres = (starts + win / 2) / fps
    delta = np.full(len(starts), np.nan)

    def bounded(x, valid):
        y = np.asarray(x, dtype=float).copy()
        keep = np.isfinite(y.reshape(n, -1)).all(axis=1)
        if valid is not None:
            keep &= np.asarray(valid, dtype=bool)
        y[~keep] = np.nan
        limit = int(np.floor(max_gap_s * fps + 1e-8))
        for start, count in runs(~keep):
            end = start + count
            if start > 0 and end < n and count <= limit:
                y[start:end] = np.linspace(y[start - 1], y[end], count + 2)[1:-1]
                keep[start:end] = True
        return y, keep

    if not n or not len(starts):
        return centres, delta
    aa, usable_a = bounded(a, valid_a)
    bb, usable_b = bounded(b, valid_b)
    minimum = max(win, 3 * (P.NCC_LP_ORDER + 1) + 1)
    for start, count in runs(usable_a & usable_b):
        first = (-start) % step
        if count < max(minimum, first + win):
            continue
        c, d = sliding_ncc(aa[start:start + count], bb[start:start + count], fps, start_frame=first)
        index = np.rint(((c * fps + start) - win / 2) / step).astype(int)
        delta[index] = d
    return centres, delta


def runs(mask):
    """(first index, length) of each run of True in a bool array."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return [(int(a), int(b - a)) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))]


def valid_on_grid(valid, t, grid):
    """Validity on another grid: both linear-interpolation neighbours must hold data.

    No extrapolation or nearest-sample filling. Use this alongside interpolated
    diagnostic values to retain the original support even if values were filled
    earlier for fitting or filtering.
    """
    return np.interp(grid, t, np.asarray(valid, dtype=float), left=0, right=0) > 1 - 1e-9


def valid_at(valid, times, fps):
    """``valid`` (per frame at ``fps``) at the nearest frame of each time in ``times`` (s); False beyond the
    recording and for NaN times."""
    i = np.rint(np.asarray(times) * fps)
    inside = (i >= 0) & (i <= len(valid) - 1)
    out = np.zeros(len(i), bool)
    out[inside] = valid[i[inside].astype(np.intp)]
    return out


def masked_ncc_curve(x, y, valid, x_valid=None):
    """The multichannel NCC of ``x`` (n, channels; standardized) against every window y[j:j + n] of ``y`` (m >= n,
    the same channels on the same grid), j = 0..m - n, over the samples i where both are valid (y[j + i] where
    ``valid``, x[i] where ``x_valid``; default all of x): per channel the covariance and the variances over those
    samples, summed over the channels; NaN for a window with fewer than half of x's valid samples compared."""
    n = len(x)
    vx = np.ones(n) if x_valid is None else x_valid.astype(float)
    vy = valid.astype(float)
    corr = lambda v, k: fftconvolve(v, k[::-1], 'valid')
    sw = np.maximum(np.rint(corr(vy, vx)), 1)                   # sample counts, without the FFT's round-off
    cov = varx = vary = 0
    for c in range(x.shape[1]):
        xw, yw = np.where(vx > 0, x[:, c], 0.0), np.where(vy > 0, y[:, c], 0.0)
        sxy, sx, sxx = corr(yw, xw), corr(vy, xw), corr(vy, xw ** 2)
        sy, syy = corr(yw, vx), corr(yw ** 2, vx)
        cov = cov + sxy - sx * sy / sw
        varx = varx + np.maximum(sxx - sx ** 2 / sw, 1e-12)
        vary = vary + np.maximum(syy - sy ** 2 / sw, 1e-12)
    return np.where(sw >= vx.sum() / 2, cov / np.sqrt(varx * vary), np.nan)
