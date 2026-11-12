"""The signals of a WearGait-PD take: the sensor and reference series of each pair, the Newton check's references."""

import numpy as np
from scipy.fft import next_fast_len

from audit_core import fitting, inertial, sigproc, pair, reporting, policy

from . import settings as S
from .settings import FEET, FPS


def displayed(x):
    """A series as displayed: signals.imu_lowpass_hz's low-pass (the NaN frames bridged, then NaN again), or
    as released."""
    if S.IMU_LOWPASS_HZ <= 0:
        return x
    ok = np.isfinite(x).reshape(len(x), -1).all(axis=1)
    y = sigproc.lowpass(sigproc.bridge_gaps(x), FPS, S.IMU_LOWPASS_HZ, S.IMU_LOWPASS_ORDER)
    return np.where(ok.reshape((-1,) + (1,) * (x.ndim - 1)), y, np.nan)


def fit_magnitude(v, ok):
    """The magnitude the fits use of a vector series (n, 3) whose frames ``ok`` are data: the vectors
    low-passed (methods.fit_lowpass_hz, the other frames bridged), then their norm; NaN off ``ok``. Low-pass
    first: the norm of the raw vectors would rectify the impacts (and the insole's 16 g clipping) into the
    band."""
    y = np.where(ok[:, None], v, np.nan)
    if S.FIT_LP_HZ > 0:
        y = policy.filter_signal(sigproc.bridge_gaps(y), FPS, cutoff_hz=S.FIT_LP_HZ, order=S.FIT_LP_ORDER)
    return np.where(ok, np.linalg.norm(y, axis=1), np.nan)


def extract(data):
    """Per foot its signals: ``acc`` / ``angvel`` the insole magnitudes as displayed and ``acc_lp`` /
    ``angvel_lp`` as used for alignment (inertial.insole_acc_magnitude() for acc, fit_magnitude() for gyro),
    NaN off the insole's data; ``xacc`` / ``xangvel``
    and ``xacc_lp`` / ``xangvel_lp`` the Xsens DorsalFoot's, NaN off its error-free frames; ``fit`` /
    ``fit_ref`` the channels the fits use (sigproc.foot_channels(), standardized over each side's own frames, then
    bridged: no NaN) and ``fit_display`` the insole's as displayed; and the data masks."""
    sig = {}
    for foot in FEET:
        f = data['feet'][foot]
        has, ok = f['data'], f['xsens_ok']
        norm = lambda v, mask: np.where(mask, np.linalg.norm(displayed(np.where(mask[:, None], v, np.nan)), axis=1),
                                        np.nan)
        observed = f.get('insole_observed', reporting.imu_observations(f['acc'], f['gyr'], has))
        acc_ok, gyr_ok = observed['acc'], observed['angvel']
        original_x = f.get('xsens_observed', dict(acc=ok, angvel=ok))
        xobserved = reporting.imu_observations(
            np.where(original_x['acc'][:, None], f['xacc'], np.nan),
            np.where(original_x['angvel'][:, None], f['xgyr'], np.nan))
        smooth = ((lambda a: policy.filter_signal(a, FPS, cutoff_hz=S.FIT_LP_HZ, order=S.FIT_LP_ORDER))
                  if S.FIT_LP_HZ > 0 else (lambda a: a))
        insole_acc = inertial.measured_acc_magnitude(f['acc'], f['gyr'], FPS, smooth,
            acc_mask=acc_ok, gyr_mask=gyr_ok)
        reference_acc = inertial.measured_acc_magnitude(f['xacc'], f['xgyr'], FPS, smooth,
            acc_mask=original_x['acc'], gyr_mask=original_x['angvel'])
        s = dict(data=has, xsens_ok=ok,
                 acc=norm(f['acc'], acc_ok), angvel=norm(f['gyr'], gyr_ok),
                 acc_lp=np.where(acc_ok, insole_acc, np.nan), angvel_lp=fit_magnitude(f['gyr'], gyr_ok),
                 xacc=norm(f['xacc'], xobserved['acc']), xangvel=norm(f['xgyr'], xobserved['angvel']),
                 xacc_lp=reference_acc,
                 xangvel_lp=fit_magnitude(f['xgyr'], xobserved['angvel']))
        prepared = pair.prepare({c: s[c] for c in sigproc.FOOT_CHANNEL_NAMES},
            {c: s[c+'_lp'] for c in sigproc.FOOT_CHANNEL_NAMES},
            {c: s['x'+c+'_lp'] for c in sigproc.FOOT_CHANNEL_NAMES}, FPS, FPS,
            sensor_observed=observed, reference_observed=xobserved)
        s.update(prepared)
        s['fit_display'], s['fit'] = prepared['shown'], prepared['fitted']
        sig[foot] = s
    return sig


def sync_signal(v):
    """An Xsens gyro (n, 3) as the shank sync check compares it: |w| of the vectors low-passed as the fits' (the
    frames beyond the sensor's range bridged); and which frames are data."""
    ok = np.isfinite(v).all(axis=1) & (np.linalg.norm(np.nan_to_num(v), axis=1) <= S.XSENS_MAX_GYR)
    return fit_magnitude(v, ok), ok


def sync_lag(a, b, frames):
    """The lag (ms, sub-frame) by which ``a`` is late on ``b`` over ``frames`` (a(t + lag) matches b(t) best,
    within +/- SYNC_MAX_LAG_S) and its NCC. Each lag needs 3 s of actual finite
    pairs outside both streams' filter edges; NaN lag for undefined/edge peaks."""
    R = int(round(S.SYNC_MAX_LAG_S * FPS))
    edge_a, edge_b = sigproc.scored(len(a), FPS), sigproc.scored(len(b), FPS)
    frames = frames[(frames >= edge_b.start) & (frames < edge_b.stop)]
    frames = frames[np.isfinite(b[frames])]
    if len(frames) < 3 * FPS:
        return float('nan'), float('nan')
    r = []
    for k in range(-R, R + 1):
        fr = frames[(frames + k >= edge_a.start) & (frames + k < edge_a.stop)]
        fr = fr[np.isfinite(a[fr + k])]
        r.append(sigproc.ncc0(a[fr + k], b[fr]) if len(fr) >= 3 * FPS else np.nan)
    r = np.asarray(r)
    if not np.isfinite(r).any():
        return float('nan'), float('nan')
    p = int(np.nanargmax(r))
    if p in (0, 2 * R):
        return float('nan'), float(r[p])
    d = r[p - 1] - 2 * r[p] + r[p + 1]
    frac = 0.5 * (r[p - 1] - r[p + 1]) / d if np.isfinite(d) and d < 0 else 0.0
    return (p - R + frac) * 1000 / FPS, float(r[p])


def shank_sync(f, scored):
    """The shank sync check of one leg (``f``: data['feet'][foot]): the two Xsens IMUs on its shank (one rigid
    segment), the lag of the LatShank vs the Ankle |w| over the scored frames where both have data, its deviation
    from SYNC_BASELINE_MS and its NCC. None without both IMUs."""
    if f['shank'] is None or f['ankle'] is None:
        return None
    (a, _), (b, ob) = sync_signal(f['shank']), sync_signal(f['ankle'])
    lag, ncc = sync_lag(a, b, np.flatnonzero(ob & scored))
    return dict(lag=lag, deviation=lag - S.SYNC_BASELINE_MS, ncc=ncc)


def sync_flags(s):
    """The flag of a leg's shank sync check (shank_sync()) when its two IMUs are out of sync: the lag further than
    SYNC_MAX_DEV_MS from its baseline with an NCC of at least SYNC_MIN_NCC."""
    if s is None or not (s['ncc'] >= S.SYNC_MIN_NCC and abs(s['deviation']) > S.SYNC_MAX_DEV_MS):
        return []
    return [f'shank IMUs out of sync: LatShank vs Ankle {s["deviation"]:.0f} ms off']


def on_mat(walkway):
    """The frames of the walkway check: per pass over the mat, from the foot's first contact to its last
    (walkway pressure > 0; contacts further apart than WALKWAY_PASS_GAP_S are separate passes). The zeros
    between its contacts are its swings on the mat; outside the passes the walkway reads 0 whatever the foot
    does, so those frames are left out."""
    out = np.zeros(len(walkway), bool)
    contacts = sigproc.runs(walkway > 0)
    if not contacts:
        return out
    gap = S.WALKWAY_PASS_GAP_S * FPS
    start, end = contacts[0][0], sum(contacts[0])
    for a, k in contacts[1:]:
        if a - end > gap:
            out[start:end] = True
            start = a
        end = a + k
    out[start:end] = True
    return out


def force_series(f):
    """A foot's force as released (N, NaN off its data) and low-passed (signals.ncc_lowpass_hz, the dropped
    samples bridged; NaN outside the insole recording). Internal fills are for
    filtering/display only: audit() carries f['data'] separately through warping."""
    raw = f['force']
    inside = np.zeros(len(raw), bool)
    observed = f.get('force_data', np.isfinite(raw))
    if observed.any():
        inside[np.argmax(observed):len(raw)-np.argmax(observed[::-1])] = True
    return raw, np.where(inside, sigproc.lowpass(sigproc.bridge_gaps(raw), FPS), np.nan)


def stride_period(sig, scored):
    """The take's stride period (s), from each foot's Xsens DorsalFoot |w| (low-passed as the fits): the lag of
    its autocorrelation's peak within STRIDE_RANGE_S (the first peak within 0.8 of the highest there, so not a
    multiple of the stride; refined by a parabola), at least STRIDE_MIN_ACF high; the median over the feet. None
    when no foot walks periodically (standing still, sitting)."""
    lo, hi = (int(round(x * FPS)) for x in S.STRIDE_RANGE_S)
    periods = []
    for foot in FEET:
        x = sig[foot]['xangvel_lp']
        ok = scored & np.isfinite(x)
        if ok.sum() < 2 * hi:
            continue
        y = np.where(ok, x - np.nanmean(x[ok]), 0.0)
        spec = np.fft.rfft(y, next_fast_len(2 * len(y)))
        acf = np.fft.irfft(spec * np.conj(spec))[:hi + 2]
        acf = acf / acf[0]
        peaks = [k for k in range(lo, hi + 1) if acf[k] >= acf[k - 1] and acf[k] >= acf[k + 1]]
        if not peaks or max(acf[peaks]) < S.STRIDE_MIN_ACF:
            continue
        k = next(k for k in peaks if acf[k] >= 0.8 * max(acf[peaks]))
        periods.append((k + fitting.parabolic_step(acf, k)) / FPS)
    return float(np.median(periods)) if periods else None
