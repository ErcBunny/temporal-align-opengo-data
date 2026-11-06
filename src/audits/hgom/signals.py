"""The signals of a Grouvel session: an IMU's magnitudes as recorded and low-passed for the alignment, and whole
recordings for display as their minimum and maximum per bin."""

import numpy as np

from audit_core import inertial, sigproc

from . import settings as S
from .settings import FEET, SIDE


def smoothing_text():
    """What the alignment's sensor curves are (methods.match_omc, the smoothing section)."""
    k = S.OMC_CENTRAL_DIFFS
    smoothing = (f'low-passed: |acc| of the acc vector after a {S.OMC_LP_HZ:g} Hz zero-phase Butterworth (order '
                 f'{S.OMC_LP_ORDER}) and the 3-point kernel [1, 4, 1] / 6, each {k} times; |ω| of the gyro vector '
                 'after each once' if S.MATCH_OMC else 'unfiltered')
    return smoothing + '; insole acc: ' + inertial.acceleration_description()


def magnitudes(acc_g, gyr_dps, fps, *, insole=False):
    """|acc| (m/s^2) and |angular velocity| (rad/s) of a sensor's samples as recorded and as used for alignment
    (sigproc.matched(), smoothing_text(); the samples taken as uniform at ``fps``, NaN frames bridged for the
    filters and NaN again after). ``insole=True`` selects methods.insole_acc_signal;
    Physilog references retain their body-frame component filtering."""
    bad = ~np.isfinite(acc_g).all(axis=1) | ~np.isfinite(gyr_dps).all(axis=1)
    acc, gyr = sigproc.bridge_gaps(acc_g) * S.G, np.deg2rad(sigproc.bridge_gaps(gyr_dps))
    out = dict(acc=np.linalg.norm(acc, axis=1), angvel=np.linalg.norm(gyr, axis=1),
               acc_m=(inertial.insole_acc_magnitude(acc, gyr, fps, lambda a: sigproc.matched(a, fps)) if insole
                      else np.linalg.norm(sigproc.matched(acc, fps), axis=1)),
               angvel_m=np.linalg.norm(sigproc.matched(gyr, fps, 1), axis=1))
    return {k: np.where(bad, np.nan, v) for k, v in out.items()}


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def plates_on_frames(rec):
    """A recording's plate forces (data.read_c3d()) on its OMC frames: a zero-phase low-pass at 0.4 x the frame rate,
    then the analog sample at each frame (the analog rate a whole multiple of the frame rate): (frames, plates), N;
    None without plates."""
    plates = rec['plates']
    if plates is None:
        return None
    step = int(round(plates['fps'] / S.OMC_FPS))
    if step < 1 or abs(step * S.OMC_FPS - plates['fps']) > 1e-6 * plates['fps']:
        raise ValueError(f'the plates\' rate {plates["fps"]:g} Hz is not a whole multiple of {S.OMC_FPS:g} Hz')
    return sigproc.lowpass(plates['fz'], plates['fps'], 0.4 * S.OMC_FPS, 4)[::step][:rec['frames']]


def rod_impact(rec):
    """A rod impact's (data.read_c3d() ``rec``) OMC: the |a + g z| (m/s^2) of its markers' centre (no glitch filter:
    the impact is no glitch), NaN where a marker is missing (fit.omc_reference()), and its plate forces
    (plates_on_frames())."""
    from .fit import omc_reference
    acc, valid = omc_reference(rec['markers'], list(rec['markers']), False)
    return dict(acc=np.where(valid, acc[:, 0], np.nan), plates=plates_on_frames(rec))


def trial_feet(rec):
    """A trial's feet (data.read_c3d() ``rec``), per foot on its OMC frames: the anatomical foot's |a + g z| (m/s^2) of
    a point methods.foot_point_m along HEE -> TOE from TOE (near the insole IMU under the forefoot) and its |angular
    velocity| (rad/s; the foot frame: x HEE -> TOE, z normal to HEE, TOE, FMH, up), NaN where a marker is missing
    (fit.marker_set()); and its plate force (N): the vertical force of the plates it alone stands on (its markers'
    centre in a plate's box while that plate reads more than plates.contact_n), NaN where it is on none (or the
    plate is shared); None without plates."""
    from scipy.spatial.transform import Rotation
    from .fit import marker_set
    mk, out, centres = rec['markers'], {}, {}
    for foot in FEET:
        names = [f'{SIDE[foot]}{m}' for m in ('HEE', 'TOE', 'FMH')]
        pts, valid = marker_set(mk, names)
        hee, toe, fmh = pts[:, 0], pts[:, 1], pts[:, 2]
        x = unit(toe - hee)
        z = unit(np.cross(x, fmh - hee)) * (1 if foot == 'R_Foot' else -1)    # FMH is medial
        rot = Rotation.from_matrix(np.stack([x, np.cross(z, x), z], axis=2))
        acc = np.linalg.norm(sigproc.omc_derivative(toe + S.FOOT_POINT_M * x, S.OMC_FPS) + [0, 0, S.G], axis=1)
        angvel = sigproc.omc_angular_speed(rot, S.OMC_FPS)
        out[foot] = dict(acc=np.where(valid, acc, np.nan), angvel=np.where(valid, angvel, np.nan), plate=None)
        centres[foot] = pts.mean(axis=1)[:, :2]
    plates = rec['plates']
    if plates is None:
        return out
    fz = plates_on_frames(rec)
    n = len(fz)
    inside = {foot: np.stack([(c[:n, 0] >= x0) & (c[:n, 0] <= x1) & (c[:n, 1] >= y0) & (c[:n, 1] <= y1)
                              for x0, x1, y0, y1 in plates['boxes']], axis=1) for foot, c in centres.items()}
    on = fz > S.PLATE_CONTACT_N
    for foot, other in zip(FEET, FEET[::-1]):
        alone = on & inside[foot] & ~inside[other]
        force = np.where(alone, fz, 0.0).sum(axis=1)
        plate = np.full(rec['frames'], np.nan)
        plate[:n] = np.where(alone.any(axis=1), force, np.nan)
        out[foot]['plate'] = plate
    return out


def envelope(t, y, bin_s):
    """A long series for display: per bin of ``bin_s`` its minimum and maximum (at the bin's start and middle),
    the line broken where bins without a finite sample are skipped (a gap)."""
    ok = np.isfinite(y)
    t, y = t[ok], y[ok]
    if len(t) == 0:
        return np.empty(0), np.empty(0)
    b = np.floor((t - t[0]) / bin_s).astype(np.int64)
    starts = np.flatnonzero(np.r_[True, np.diff(b) > 0])
    tb = t[0] + b[starts] * bin_s
    x = np.column_stack([tb, tb + bin_s / 2]).ravel()
    v = np.column_stack([np.minimum.reduceat(y, starts), np.maximum.reduceat(y, starts)]).ravel()
    at = 2 * (np.flatnonzero(np.diff(b[starts]) > 1) + 1)
    return np.insert(x, at, np.nan), np.insert(v, at, np.nan)


def envelopes(t, ys, bin_s):
    """envelope() of several series on the same times ``t`` (e.g. as released and as used for alignment), over the
    samples where all are finite, so they share their x: (x, [y, ...])."""
    ok = np.logical_and.reduce([np.isfinite(y) for y in ys])
    pairs = [envelope(t[ok], y[ok], bin_s) for y in ys]
    return pairs[0][0], [v for _, v in pairs]


def joined(pieces):
    """(t, y) pieces as one curve, broken between them."""
    pieces = [(t, y) for t, y in pieces if len(t)]
    if not pieces:
        return None
    return (np.concatenate([np.r_[t, np.nan] for t, _ in pieces]),
            np.concatenate([np.r_[y, np.nan] for _, y in pieces]))
