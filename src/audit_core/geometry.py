"""Marker geometry shared by optical-reference dataset adapters."""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from . import sigproc


def foot_frame(knee, ankle, toe):
    """ToeBase frame: x forward, y = unit((Leg - Foot) cross x), z = x cross y.

    Columns are world-space axes of the same right-handed frame for either foot.
    Missing, all-zero, coincident or collinear points have no valid orientation.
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


def foot_point(toe, rotation, offset_m):
    """P = origin + R @ offset_m, with a fixed local offset in metres."""
    return toe + np.einsum('nij,j->ni', rotation, offset_m)


def foot_pose(knee, ankle, toe, offset_m, fps):
    """Filled point/orientation for processing, plus independent original validity.

    Linear ToeBase filling and orientation Slerp follow the WHIP construction.
    Callers must restore their dataset's support after filtering/differentiating;
    held endpoints and internal fills are never additional observations.
    Fewer than two valid frames return an all-missing point and no Rotation.
    """
    rotation, valid = foot_frame(knee, ankle, toe)
    return marker_pose(toe, rotation, valid, offset_m, fps)


def marker_pose(origin, rotation, valid, offset_m, fps):
    """Fill a marker-defined pose for processing, keeping observation support separate."""
    if valid.sum() < 2:
        return np.full_like(origin, np.nan, dtype=float), None, valid
    times = np.arange(len(origin)) / fps
    r = Slerp(times[valid], Rotation.from_matrix(rotation[valid]))(
        np.clip(times, times[valid][0], times[valid][-1]))
    origin = sigproc.bridge_gaps(np.where(valid[:, None], origin, np.nan))
    return foot_point(origin, r.as_matrix(), offset_m), r, valid


def stable_rotation_support(rotation, valid, fps, max_speed):
    """Reject both ends of an implausible observed one-frame rotation step."""
    keep = valid.copy()
    if len(keep) < 2:
        return keep
    cosine = (np.einsum('nij,nij->n', rotation[:-1], rotation[1:])-1)/2
    bad = valid[:-1] & valid[1:] & (np.arccos(np.clip(cosine, -1, 1))*fps > max_speed)
    keep[:-1] &= ~bad
    keep[1:] &= ~bad
    return keep


def triangle_normal(a, b, c, min_sine):
    """Oriented normal, conditioned by the smallest interior-angle sine.

    Checking every vertex also rejects almost coincident markers: an angle at
    the nearly coincident pair alone can look healthy while the plane is unstable.
    """
    u, v = b-a, c-a
    normal = np.cross(u, v)
    size = np.linalg.norm(normal, axis=1)
    nu, nv, nw = (np.linalg.norm(p, axis=1) for p in (u, v, c-b))
    product = np.maximum.reduce((nu*nv, nu*nw, nv*nw))
    valid = np.isfinite(np.stack((a, b, c))).all(axis=(0, 2))
    valid &= ~np.stack([(p == 0).all(axis=1) for p in (a, b, c)]).any(axis=0)
    valid &= (product > 1e-12) & (size >= min_sine*product) & (size > 1e-12)
    result = np.full_like(normal, np.nan, dtype=float)
    result[valid] = normal[valid]/size[valid, None]
    return result, valid


def rigid_rotation(points):
    """Kabsch rotation of each centred marker set from its first frame."""
    q = points - points.mean(axis=1, keepdims=True)
    u, _, vt = np.linalg.svd(np.einsum('ki,nkj->nij', q[0], q))
    v, ut = np.transpose(vt, (0, 2, 1)), np.transpose(u, (0, 2, 1))
    v[:, :, 2] *= np.sign(np.linalg.det(v @ ut))[:, None]
    return Rotation.from_matrix(v @ ut)


def trusted(lost, fps, margin_s):
    """Exclude frames within the dataset's existing margin of a marker loss."""
    margin = int(round(margin_s * fps))
    if not len(lost):
        return np.zeros(0, bool)
    return ~(np.convolve(lost.astype(float), np.ones(2 * margin + 1), 'full')[margin:margin+len(lost)] > 0)


def marker_set(markers, names, fps, margin_s):
    """Filled marker positions for filtering, with independent trusted support."""
    points = np.stack([markers[name] for name in names], axis=1)
    lost = ~np.isfinite(points).all(axis=(1, 2))
    filled = sigproc.bridge_gaps(points.reshape(len(points), -1)).reshape(points.shape)
    return filled, trusted(lost, fps, margin_s)
