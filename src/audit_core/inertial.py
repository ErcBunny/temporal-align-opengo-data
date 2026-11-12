"""Shared measured IMU acceleration magnitudes, with gravity retained.

Inputs are acceleration in m/s² and angular velocity in rad/s on a uniform frame grid.
The dataset supplies its existing component filter; orientation estimation always sees
the unfiltered IMU. Missing samples are bridged for processing only; dataset readers
restore their original validity masks. Already-world and position-derived sources
keep their native frames. Angular speed uses body-frame component filtering.
"""

import numpy as np
from scipy.spatial.transform import Rotation

from . import params as P, sigproc

ACC_SIGNALS = ('vqf_world', 'mahony_world', 'body')


def acceleration_description(method=None):
    """A portable description for pages, indexes and alignment metadata."""
    method = P.INSOLE_ACC_SIGNAL if method is None else method
    descriptions = {
        'vqf_world': 'offlineVQF 6D world-frame acceleration, component filtering, then magnitude',
        'mahony_world': 'Mahony IMU world-frame acceleration, component filtering, then magnitude',
        'body': 'sensor body-frame acceleration, component filtering, then magnitude',
    }
    try:
        return descriptions[method] + ' (gravity retained)'
    except KeyError:
        raise ValueError(f'Unknown measured acceleration signal: {method!r}') from None


def acceleration_metadata(method):
    """The selected computation, including orientation parameters, for an alignment file."""
    out = dict(method=method, description=acceleration_description(method),
               scope='all raw measured IMU acceleration used for alignment, including measured references; '
                     'already-world and position-derived vectors retain their frames; angular speed uses body components',
               config_key='methods.insole_acc_signal',
               units='m/s²', gravity_retained=True,
               gaps='linear interpolation for processing only; original validity masks restored',
               filter='the dataset component filter, applied after world rotation for world-frame methods')
    if method == 'vqf_world':
        out.update(estimator='vqf.offlineVQF', parameters='defaults', magnetometer=False, orientation_causal=False)
    elif method == 'mahony_world':
        out.update(estimator='ahrs.filters.Mahony.updateIMU', parameters=dict(k_P=1.0, k_I=0.3),
                   initialization='first-sample acceleration direction; arbitrary yaw',
                   magnetometer=False, orientation_causal=True)
    return out


def _mahony_quaternions(acc, gyr, fps):
    try:
        from ahrs.filters import Mahony
    except ImportError as exc:
        raise ImportError('mahony_world requires ahrs; install ahrs==0.4.0.') from exc
    # The shortest rotation taking the first measured gravity direction to +z.
    # Zero first acceleration has no tilt information: start at the identity.
    length = np.linalg.norm(acc[0])
    v = acc[0] / length if length > 0 else np.array([0., 0., 1.])
    q = np.r_[1 + v[2], np.cross(v, [0., 0., 1.])]
    if np.linalg.norm(q) < 1e-10:
        q = np.array([0., 1., 0., 0.])
    q /= np.linalg.norm(q)
    filt = Mahony(frequency=fps, k_P=1.0, k_I=0.3)
    quaternions = np.empty((len(acc), 4))
    quaternions[0] = q
    for i in range(1, len(acc)):
        q = filt.updateIMU(q, gyr=gyr[i], acc=acc[i])
        quaternions[i] = q
    return quaternions


def world_acceleration(acc, gyr, fps, method=None):
    """Raw body acceleration rotated to world using offlineVQF or causal Mahony.

    Both estimators return scalar-first body-to-world quaternions. Absolute yaw
    is arbitrary without a magnetometer. No gravity subtraction is performed.
    """
    method = P.INSOLE_ACC_SIGNAL if method is None else method
    if method not in ACC_SIGNALS[:2]:
        raise ValueError(f'A world-frame method is required, got {method!r}')
    acc, gyr = np.asarray(acc, dtype=float), np.asarray(gyr, dtype=float)
    if acc.ndim != 2 or acc.shape[1] != 3 or gyr.shape != acc.shape:
        raise ValueError('acc and gyr must have matching (n, 3) shapes')
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('fps must be finite and positive')
    if not len(acc):
        return acc.copy()
    if not np.isfinite(acc).any(axis=0).all() or not np.isfinite(gyr).any(axis=0).all():
        return np.full_like(acc, np.nan)
    acc = np.ascontiguousarray(sigproc.bridge_gaps(acc))
    gyr = np.ascontiguousarray(sigproc.bridge_gaps(gyr))
    if not np.isfinite(acc).all() or not np.isfinite(gyr).all():
        return np.full_like(acc, np.nan)
    if method == 'vqf_world':
        try:
            from vqf import offlineVQF
        except ImportError as exc:
            raise ImportError('vqf_world requires VQF; install vqf==2.1.2.') from exc
        q = offlineVQF(gyr, acc, None, 1 / fps)['quat6D']
    else:
        q = _mahony_quaternions(acc, gyr, fps)
    return Rotation.from_quat(q[:, [1, 2, 3, 0]]).apply(acc)


def measured_acc_magnitude(acc, gyr, fps, smooth, method=None, *, acc_mask=None, gyr_mask=None):
    """Measured |acc| after world rotation and the supplied vector filter.

    ``body`` reproduces component filtering followed by the norm and needs no
    orientation dependency. World observations need both original acc and gyro.
    Masked finite error spikes are removed before orientation/filtering; bridging
    supports computation only and never creates an observed frame.
    """
    method = P.INSOLE_ACC_SIGNAL if method is None else method
    if method not in ACC_SIGNALS:
        raise ValueError(f'Unknown measured acceleration signal: {method!r}')
    acc, gyr = np.asarray(acc, float), np.asarray(gyr, float)
    if acc.ndim != 2 or acc.shape[1] != 3 or gyr.shape != acc.shape:
        raise ValueError('acc and gyr must have matching (n, 3) shapes')
    def valid(values, mask):
        out = np.isfinite(values).all(axis=1)
        if mask is not None:
            mask = np.asarray(mask, bool)
            if mask.shape != out.shape:
                raise ValueError('IMU observation mask must match the frame grid')
            out &= mask
        return out
    acc_ok, gyr_ok = valid(acc, acc_mask), valid(gyr, gyr_mask)
    observed = acc_ok if method == 'body' else acc_ok & gyr_ok
    if not observed.any():
        return np.full(len(acc), np.nan)
    acc = np.where(acc_ok[:, None], acc, np.nan)
    gyr = np.where(gyr_ok[:, None], gyr, np.nan)
    vectors = (sigproc.bridge_gaps(acc) if method == 'body'
               else world_acceleration(acc, gyr, fps, method))
    return np.where(observed, np.linalg.norm(smooth(vectors), axis=1), np.nan)


def insole_acc_magnitude(acc, gyr, fps, smooth, method=None, **masks):
    """Alias for measured_acc_magnitude()."""
    return measured_acc_magnitude(acc, gyr, fps, smooth, method, **masks)
