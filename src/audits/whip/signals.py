"""Three-point foot frames and the requested ToeBase-fixed acceleration references."""

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.spatial.transform import Rotation, Slerp

from audit_core import inertial, sigproc, reporting, newton
from . import settings as S


def foot_frame(knee, ankle, toe):
    """Origin ToeBase; columns of R are x forward, y lateral, z toward the knee.

    x = unit(ToeBase - Foot), y = unit((Leg - Foot) cross x),
    z = x cross y. This right-handed construction works identically on both feet.
    Missing, zero-length or collinear points produce an invalid frame, never an
    arbitrary fallback orientation.
    """
    x = toe - ankle
    y = np.cross(knee - ankle, x)
    valid = np.isfinite(np.stack((knee, ankle, toe))).all(axis=(0, 2))
    valid &= ~np.stack([(p == 0).all(axis=1) for p in (knee, ankle, toe)]).any(axis=0)
    nx, ny = np.linalg.norm(x, axis=1), np.linalg.norm(y, axis=1)
    valid &= (nx > 1e-8) & (ny > 1e-8)
    rotation = np.full((len(x), 3, 3), np.nan)
    x, y = x[valid] / nx[valid, None], y[valid] / ny[valid, None]
    rotation[valid] = np.stack((x, y, np.cross(x, y)), axis=2)
    return rotation, valid


def pose_support(valid, fps):
    """Original poses and the existing dropout margin, with no endpoint extrapolation."""
    if not valid.any():
        return np.zeros(len(valid), bool)
    margin = int(np.ceil(S.DROPOUT_MARGIN_S * fps))
    supported = ~maximum_filter1d(~valid, size=2 * margin + 1, mode='constant', cval=0)
    first, last = np.flatnonzero(valid)[[0, -1]]
    return supported & (np.arange(len(valid)) >= first) & (np.arange(len(valid)) <= last)


def foot_reference(joints, side, fps):
    toe = joints[side + 'ToeBase']
    rotation, valid = foot_frame(joints[side + 'Leg'], joints[side + 'Foot'], toe)
    n = len(toe)
    missing = {c: np.full(n, np.nan) for c in sigproc.FOOT_CHANNEL_NAMES}
    if valid.sum() < 2 or n <= 3 * (S.OMC_LP_ORDER + 1):
        return missing, {c: x.copy() for c, x in missing.items()}, np.zeros(n, bool)
    t = np.arange(n) / fps
    # Processing fills only. Original support and the configured margin are restored below.
    r = Slerp(t[valid], Rotation.from_matrix(rotation[valid]))(np.clip(t, t[valid][0], t[valid][-1]))
    position = sigproc.bridge_gaps(np.where(valid[:, None], toe, np.nan)) + r.apply(S.FOOT_OFFSET_M)
    supported = pose_support(valid, fps)
    versions = []
    for robust in (False, True):
        versions.append(dict(acc=np.linalg.norm(sigproc.omc_derivative(position, fps, robust=robust)
                                                + [0, S.G, 0], axis=1),
                             angvel=sigproc.omc_angular_speed(r, fps, robust=robust)))
        for x in versions[-1].values():
            x[~supported] = np.nan
    return *versions, supported


def hips_reference(joints, fps):
    """g + a_y of the published Hips joint; a held-out CoM proxy, not a body model."""
    hips = joints['Hips']
    valid = np.isfinite(hips).all(axis=1) & ~(hips == 0).all(axis=1)
    reference = np.full(len(hips), np.nan)
    if valid.sum() >= 2 and len(hips) > 3 * (S.OMC_LP_ORDER + 1):
        filled = sigproc.bridge_gaps(np.where(valid[:, None], hips, np.nan))
        reference = S.G + sigproc.omc_derivative(filled, fps)[:, 1]
        reference[~pose_support(valid, fps)] = np.nan
    return reference


def extract_signals(data):
    fps, n = data['fps'], data['info']['n_frames']
    if max(S.OMC_LP_HZ, S.NCC_LP_HZ, S.IMU_LOWPASS_HZ) >= fps / 2:
        raise ValueError('Filter cutoff must be below the published 30 Hz Nyquist frequency')
    t = np.arange(n) / fps
    sig = dict(t=t, t_reference=t)
    for foot, side in zip(sigproc.FEET, ('Left', 'Right')):
        released, reference, ref_valid = foot_reference(data['joints'], side, fps)
        ins = data['insoles'][foot]
        acc, gyr = ins['acc'] * S.G, np.deg2rad(ins['gyr'])
        valid = np.isfinite(acc).all(axis=1) & np.isfinite(gyr).all(axis=1)
        display, aligned = ({c: np.full(n, np.nan) for c in sigproc.FOOT_CHANNEL_NAMES} for _ in range(2))
        if valid.sum() >= 2 and n > 3 * (S.OMC_LP_ORDER + 1):
            a, g = (sigproc.bridge_gaps(x) for x in (acc, gyr))
            aligned = dict(acc=inertial.insole_acc_magnitude(a, g, fps, lambda x: sigproc.matched(x, fps)),
                           angvel=np.linalg.norm(sigproc.matched(g, fps, 1), axis=1))
            report_aligned = {c: x.copy() for c, x in aligned.items()}
            for c, x in (('acc', acc), ('angvel', gyr)):
                raw = sigproc.bridge_gaps(x)
                if S.IMU_LOWPASS_HZ > 0:
                    raw = sigproc.lowpass(raw, fps, S.IMU_LOWPASS_HZ, S.IMU_LOWPASS_ORDER)
                display[c] = np.where(np.isfinite(x).all(axis=1), np.linalg.norm(raw, axis=1), np.nan)
                aligned[c][~valid] = np.nan
        if not (valid.sum() >= 2 and n > 3 * (S.OMC_LP_ORDER + 1)):
            report_aligned = {c: x.copy() for c, x in aligned.items()}
        shown, fitted, fit_ref = sigproc.foot_channels(display, aligned, reference)
        sig[foot] = dict(display=display, aligned=aligned, reference=reference,
                         native_reference=reference, native_reference_released=released,
                         report_aligned=report_aligned, report_observed=reporting.imu_observations(acc, gyr),
                         shown=shown, fitted=fitted, fit_ref=fit_ref, valid=valid,
                         ref_valid=ref_valid & np.isfinite(fit_ref).all(axis=1), force=ins['force'])
    sig['newton_reference'] = hips_reference(data['joints'], fps)
    sig['newton_reference_lp'], sig['newton_reference_lp_report'] = newton.finite_filter(
        sig['newton_reference'], fps, return_values=True)
    return sig
