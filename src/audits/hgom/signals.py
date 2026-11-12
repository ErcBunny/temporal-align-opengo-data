"""The signals of a Grouvel session: an IMU's magnitudes as recorded and low-passed for the alignment, and whole
recordings for display as their minimum and maximum per bin."""

import numpy as np

from audit_core import geometry, inertial, sigproc, policy

from . import settings as S
from .settings import FEET, SIDE


def smoothing_text():
    """What the alignment's sensor curves are (methods.match_omc, the smoothing section)."""
    smoothing = (f'measured insole/Physilog vectors low-passed once at {S.OMC_LP_HZ:g} Hz '
                 f'(zero-phase Butterworth order {S.OMC_LP_ORDER}) before norms; '
                 'Physilog-to-OMC matching uses two acc / one gyro passes and the empirical '
                 '3-point kernel at the native OMC frame step' if S.MATCH_OMC else 'unfiltered')
    return smoothing + '; all measured acc: ' + inertial.acceleration_description()


def magnitudes(acc_g, gyr_dps, fps, *, insole=False, reference_fps=None, derived=False,
               acc_mask=None, gyr_mask=None):
    """|acc| (m/s^2) and |angular velocity| (rad/s) of a sensor's samples as recorded and as used for alignment
    (sigproc.matched(), smoothing_text(); the samples taken as uniform at ``fps``, NaN frames bridged for the
    filters and NaN again after). Both measured sensors use the shared acceleration
    selection. ``insole`` selects the insole acceleration signal."""
    acc_ok, gyr_ok = np.isfinite(acc_g).all(axis=1), np.isfinite(gyr_dps).all(axis=1)
    if acc_mask is not None:
        acc_ok &= acc_mask
    if gyr_mask is not None:
        gyr_ok &= gyr_mask
    bad = ~acc_ok | ~gyr_ok
    acc = sigproc.bridge_gaps(np.where(acc_ok[:, None], acc_g, np.nan)) * S.G
    gyr = np.deg2rad(sigproc.bridge_gaps(np.where(gyr_ok[:, None], gyr_dps, np.nan)))
    def smooth(x, diffs):
        if not S.MATCH_OMC:
            return x
        return policy.filter_signal(x, fps, cutoff_hz=S.OMC_LP_HZ, order=S.OMC_LP_ORDER,
            passes=diffs if derived else 1, reference_fps=reference_fps, kernel=derived)
    out = dict(acc=np.linalg.norm(acc, axis=1), angvel=np.linalg.norm(gyr, axis=1),
               acc_m=inertial.measured_acc_magnitude(acc_g*S.G, np.deg2rad(gyr_dps), fps,
                    lambda a: smooth(a, S.OMC_CENTRAL_DIFFS), acc_mask=acc_ok, gyr_mask=gyr_ok),
               angvel_m=np.linalg.norm(smooth(gyr, 1), axis=1))
    return {k: np.where(bad, np.nan, v) for k, v in out.items()}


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


def foot_frame(hee, ajc, toe, *, min_sine=0.05, dorsal=None):
    """TOE frame: x = unit(TOE-AJC), y normal to HEE/AJC/TOE, z dorsal.

    y = unit(x cross (HEE-AJC)); z = x cross y points away from the sole,
    up in natural stance, for both feet. Columns are right-handed world axes.
    A supplied dorsal guide chooses only the normal's sign, not its plane.
    """
    y, valid = geometry.triangle_normal(ajc, toe, hee, min_sine)
    x = toe-ajc
    nx = np.linalg.norm(x, axis=1)
    valid &= nx > 1e-8
    rotation = np.full((len(toe), 3, 3), np.nan)
    x = x[valid]/nx[valid, None]
    rotation[valid] = np.stack((x, y[valid], np.cross(x, y[valid])), axis=2)
    if dorsal is not None:
        direction = np.einsum('ni,ni->n', rotation[:, :, 2], dorsal)
        size = np.linalg.norm(dorsal, axis=1)
        valid &= np.isfinite(dorsal).all(axis=1) & (size > 1e-12) & (np.abs(direction) >= min_sine*size)
        rotation[valid, :, 1:] *= np.sign(direction[valid, None, None])
        rotation[~valid] = np.nan
    return rotation, valid


def continuous_dorsal(rotation, observed, dorsal, max_gap, min_cos):
    """Resolve normal polarity by continuity and a robust guide vote per block.

    The two signs describe the same plane. Unwrap them using consecutive poses,
    then choose the block's absolute sign from the median normalized dorsal dot
    product. Missing/ambiguous FMH guides abstain; they add no pose requirement.
    Gaps longer than max_gap frames start independent blocks.
    """
    rotation = rotation.copy()
    ids = np.flatnonzero(observed)
    for block in np.split(ids, np.flatnonzero(np.diff(ids) > max_gap) + 1):
        if not len(block):
            continue
        axes = rotation[block]
        alignment = (axes[1:, :, 1:] * axes[:-1, :, 1:]).sum(axis=(1, 2))
        signs = np.r_[1., np.cumprod(np.where(alignment < 0, -1., 1.))]
        axes[:, :, 1:] *= signs[:, None, None]
        if dorsal is not None:
            guide = dorsal[block]
            size = np.linalg.norm(guide, axis=1)
            dot = np.einsum('ni,ni->n', axes[:, :, 2], guide)
            reliable = np.isfinite(guide).all(axis=1) & (size > 1e-12) & (np.abs(dot) >= min_cos*size)
            if reliable.any() and np.median(dot[reliable]/size[reliable]) < 0:
                axes[:, :, 1:] *= -1
        rotation[block] = axes
    return rotation


def trial_feet(rec):
    """Trial OMC |a + g z| at TOE + R @ omc.foot_offset_m and frame |omega|.

    Missing/degenerate HEE/AJC/TOE poses and their dropout margins are excluded.
    Plate assignment retains the HEE/TOE/FMH centre and contact rule, independently
    of the acceleration frame; plate=None without plates.
    A temporally continuous normal and a robust FMH vote set dorsal polarity;
    triangle conditioning and pose steps protect
    the derivatives, whose foot-only vector deglitching is rotation equivariant.
    """
    from .fit import marker_set
    mk, out, centres = rec['markers'], {}, {}
    for foot in FEET:
        missing = np.full((rec['frames'], 3), np.nan)
        hee, ajc, toe = [mk.get(f'{SIDE[foot]}{m}', missing) for m in ('HEE', 'AJC', 'TOE')]
        fmh = mk.get(f'{SIDE[foot]}FMH')
        dorsal = None if fmh is None else np.cross(toe-hee, fmh-hee)*(1 if foot == 'R_Foot' else -1)
        if fmh is not None:
            dorsal[~np.isfinite(fmh).all(axis=1) | (fmh == 0).all(axis=1)] = np.nan
        rotation, observed = foot_frame(hee, ajc, toe, min_sine=S.FOOT_MIN_TRIANGLE_SINE)
        rotation = continuous_dorsal(rotation, observed, dorsal,
            max_gap=max(1, round(S.OMC_DROPOUT_MARGIN_S*S.OMC_FPS)), min_cos=S.FOOT_MIN_TRIANGLE_SINE)
        observed = geometry.stable_rotation_support(rotation, observed, S.OMC_FPS, S.FOOT_MAX_ANGULAR_SPEED)
        point, rot, observed = geometry.marker_pose(toe, rotation, observed, S.FOOT_OFFSET_M, S.OMC_FPS)
        valid = geometry.trusted(~observed, S.OMC_FPS, S.OMC_DROPOUT_MARGIN_S)
        if rot is None:
            valid[:] = False
            acc = angvel = np.full(rec['frames'], np.nan)
        else:
            acc = np.linalg.norm(sigproc.omc_derivative(point, S.OMC_FPS) + [0, 0, S.G], axis=1)
            angvel = sigproc.omc_angular_speed(rot, S.OMC_FPS)
        out[foot] = dict(acc=np.where(valid, acc, np.nan), angvel=np.where(valid, angvel, np.nan), valid=valid, plate=None)
        names = [f'{SIDE[foot]}{m}' for m in ('HEE', 'TOE', 'FMH')]
        centres[foot] = marker_set(mk, names)[0].mean(axis=1)[:, :2] if all(n in mk for n in names) else missing[:, :2]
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
