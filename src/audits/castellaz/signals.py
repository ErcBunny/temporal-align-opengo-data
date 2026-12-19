"""Per-pair IMU signals on the author-synchronized ForceShoe 100 Hz grid.

Two independent per-foot pairs share the author-synchronized MVN reference:

- Moticon insole vs MVN, at the UnderPressure heel-to-toe sole point;
- ForceShoe posterior IMU vs MVN, at the heel-center extension point.

Both use |acc| and |angular velocity|; all reference points are the record's own MVNX
``<points><pos_b>`` offsets.
"""

import numpy as np
from scipy.spatial.transform import Rotation

from audit_core import inertial, pair, reporting, sigproc
from . import settings as S

CHANNELS = sigproc.FOOT_CHANNEL_NAMES


def rotate(q, v):
    """v (3,) in the body frame of the unit quaternions q (n, 4; w, x, y, z) to the global frame, (n, 3)."""
    w, x, y, z = q.T
    return np.column_stack([
        (1 - 2 * (y * y + z * z)) * v[0] + 2 * (x * y - w * z) * v[1] + 2 * (x * z + w * y) * v[2],
        2 * (x * y + w * z) * v[0] + (1 - 2 * (x * x + z * z)) * v[1] + 2 * (y * z - w * x) * v[2],
        2 * (x * z - w * y) * v[0] + 2 * (y * z + w * x) * v[1] + (1 - 2 * (x * x + y * y)) * v[2]])


def insole_point(points, side):
    """UnderPressure's insole IMU point in the Foot body frame.

    The toe tip is the ball joint plus the Toe point, with the toes straight (the Toe
    and Foot frames coincide in the neutral pose); the point stays fixed in the Foot
    segment and does not follow toe articulation.
    """
    heel = points[(f'{side}Foot', f'p{side}HeelFoot')]
    toe = points[(f'{side}Foot', f'j{side}BallFoot')] + points[(f'{side}Toe', f'p{side}Toe')]
    return heel + S.INSOLE_FOOT_POINT * (toe - heel)


def forceshoe_point(points, side):
    """The ForceShoe IMU point: ``pHeelCenter`` extended along ``jAnkle -> pHeelCenter``."""
    ankle = points[(f'{side}Foot', f'j{side}Ankle')]
    heel = points[(f'{side}Foot', f'p{side}HeelCenter')]
    direction = (heel - ankle) / np.linalg.norm(heel - ankle)
    return heel + S.FORCESHOE_HEEL_EXTENSION_M * direction


def reference(motion, points, side, point, fps, *, robust=True):
    """(acc, angvel) of a body-frame point on the MVN foot, on the author-synchronized grid.

    acc is the point's second derivative plus gravity (m/s², Z up); angvel is the
    Foot segment's body angular-speed magnitude (rad/s). Non-observed author queries
    stay NaN.
    """
    j = {'Left': 0, 'Right': 1}[side]
    rot = Rotation.from_quat(motion['quaternion'][:, j][:, [1, 2, 3, 0]])
    pos = motion['position'][:, j] + rot.apply(point)
    acc = np.linalg.norm(sigproc.omc_derivative(pos, fps, robust=robust) + [0, 0, S.G], axis=1)
    angvel = sigproc.omc_angular_speed(rot, fps, robust=robust)
    observed = np.asarray(motion['observed'], bool)
    observed &= np.isfinite(motion['position'][:, j]).all(axis=1)
    observed &= np.isfinite(motion['quaternion'][:, j]).all(axis=1)
    acc[~observed] = np.nan
    angvel[~observed] = np.nan
    return {'acc': acc, 'angvel': angvel}


def _display(values, fps, valid):
    raw = sigproc.bridge_gaps(values)
    if S.IMU_LOWPASS_HZ > 0:
        raw = sigproc.lowpass(raw, fps, S.IMU_LOWPASS_HZ, S.IMU_LOWPASS_ORDER)
    return np.where(valid, np.linalg.norm(raw, axis=1), np.nan)


def _pair(data, motion, points, key, side, side_index, native, released, display, aligned, valid,
          report_aligned, reports, force):
    """Common pair.prepare() call and the signal dictionary shared by the pages and fitting."""
    fps, rfps = data['fps'], data['reference_fps']
    t = np.arange(len(valid)) / fps
    prepared = pair.prepare(display, aligned, native, fps, rfps,
        sensor_observed={c: valid for c in CHANNELS},
        reference_observed={c: motion['observed'] for c in CHANNELS})
    # Page/display reference stays in physical units; fit_ref is standardized for the fit.
    reference = {c: sigproc.at_times(native[c], t, rfps) for c in CHANNELS}
    support = sigproc.valid_on_grid(reporting.guarded(np.asarray(motion['observed'], bool), fps), t, t)
    sig = dict(prepared)
    sig.update(display=display, aligned=aligned, native_reference=native,
               native_reference_released=released, reference=reference,
               report_aligned=report_aligned, report_observed=reports,
               report_reference_support=support, force=force, side=side, side_index=side_index)
    return sig


def extract_signals(data):
    """The four pair signals on the author-synchronized ForceShoe grid, plus the Newton reference."""
    fps, rfps = data['fps'], data['reference_fps']
    motion, points = data['motion'], data['points']
    n = data['info']['n_frames']
    if max(S.OMC_LP_HZ, S.NCC_LP_HZ, S.IMU_LOWPASS_HZ) >= min(fps, rfps) / 2:
        raise ValueError('Cutoffs must be below both native Nyquist frequencies')
    t = np.arange(n) / fps
    t_reference = np.arange(n) / rfps
    sig = dict(t=t, t_reference=t_reference, reference_fps=rfps, author_sync=data['author_sync'],
               newton_reference=np.where(motion['observed'], S.G + motion['com'][:, 8], np.nan))
    smooth = lambda x, diffs=2: sigproc.matched(x, fps, diffs, reference_fps=rfps)

    for foot, side in S.SIDES.items():
        ins = data['insoles'][foot]
        acc, gyr = ins['acc'] * S.G, np.deg2rad(ins['gyr'])
        valid = np.isfinite(acc).all(axis=1) & np.isfinite(gyr).all(axis=1)
        a, g = ins['processing_acc'] * S.G, np.deg2rad(ins['processing_gyr'])
        aligned = dict(acc=inertial.insole_acc_magnitude(a, g, fps, smooth),
                       angvel=np.linalg.norm(smooth(g, 1), axis=1))
        display = {'acc': _display(acc, fps, valid), 'angvel': _display(gyr, fps, valid)}
        for c in CHANNELS:
            aligned[c][~valid] = np.nan
        report_aligned = {c: x.copy() for c, x in aligned.items()}
        native = reference(motion, points, side, insole_point(points, side), fps, robust=True)
        released = reference(motion, points, side, insole_point(points, side), fps, robust=False)
        side_index = 0 if side == 'Left' else 1
        sig[foot] = _pair(data, motion, points, foot, side, side_index, native, released, display,
                          aligned, valid, report_aligned, reporting.imu_observations(acc, gyr),
                          ins['force'])

    for foot, side in S.SIDES.items():
        serial = data['info']['forceshoe_serials'][foot]['posterior']
        sensor = data['shoes']['sensors'][serial]
        acc, gyr = sensor['acc'].astype(float), sensor['gyr'].astype(float)
        valid = np.isfinite(acc).all(axis=1) & np.isfinite(gyr).all(axis=1)
        acc_p, gyr_p = sigproc.bridge_gaps(acc), sigproc.bridge_gaps(gyr)
        aligned = dict(
            acc=inertial.insole_acc_magnitude(acc_p, gyr_p, fps, smooth, acc_mask=valid, gyr_mask=valid),
            angvel=np.linalg.norm(smooth(gyr_p, 1), axis=1))
        display = {'acc': _display(acc, fps, valid), 'angvel': _display(gyr, fps, valid)}
        for c in CHANNELS:
            aligned[c][~valid] = np.nan
        report_aligned = {c: x.copy() for c, x in aligned.items()}
        side_index = 0 if side == 'Left' else 1
        key = f'{side[0]}_ForceShoe'
        native = reference(motion, points, side, forceshoe_point(points, side), fps, robust=True)
        released = reference(motion, points, side, forceshoe_point(points, side), fps, robust=False)
        sig[key] = _pair(data, motion, points, key, side, side_index, native, released, display,
                         aligned, valid, report_aligned,
                         {c: valid for c in CHANNELS}, sensor['force'])
    return sig
