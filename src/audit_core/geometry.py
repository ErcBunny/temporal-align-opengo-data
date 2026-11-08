"""Marker geometry shared by optical-reference dataset adapters."""

import numpy as np
from scipy.spatial.transform import Rotation

from . import sigproc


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
    return ~(np.convolve(lost.astype(float), np.ones(2 * margin + 1), 'same') > 0)


def marker_set(markers, names, fps, margin_s):
    """Filled marker positions for filtering, with independent trusted support."""
    points = np.stack([markers[name] for name in names], axis=1)
    lost = ~np.isfinite(points).all(axis=(1, 2))
    filled = sigproc.bridge_gaps(points.reshape(len(points), -1)).reshape(points.shape)
    return filled, trusted(lost, fps, margin_s)
