"""Native BVH references, insole IMU channels and held-out force signals."""

import numpy as np
from scipy.spatial.transform import Rotation

from audit_core import geometry, inertial, sigproc, reporting, newton, pair, policy
from . import settings as S


def finite_filter(x, fps, *, return_values=False):
    """Shared run-local diagnostic filter and common recording-edge guard."""
    return newton.finite_filter(x, fps, return_values=return_values, edge_s=S.EDGE_S)


def extract_signals(data):
    """Reference derivatives stay on BVH frames until queried at nominal sensor times.

    Filled IMU gaps are processing inputs only; each channel retains its measured
    mask. No clipping or saturation threshold is introduced.
    """
    fps, rfps = data['fps'], data['reference_fps']
    if max(S.OMC_LP_HZ, S.NCC_LP_HZ) >= min(fps, rfps) / 2:
        raise ValueError('Filter cutoff must be below both native Nyquist frequencies')
    n = data['info']['n_frames']
    t = np.arange(n) / fps
    rt = np.arange(data['info']['n_frames_reference']) / rfps
    query = t - data['delta_s']
    sig = dict(t=t, t_reference=rt + data['delta_s'])
    native_edges = (rt >= S.EDGE_S) & (rt <= rt[-1] - S.EDGE_S)
    for foot, prefix in zip(sigproc.FEET, ('Left', 'Right')):
        ankle, rotation = data['poses'][prefix + 'Foot']
        toe, _ = data['poses'][prefix + 'ToeBase']
        knee = data['poses'][prefix + 'Leg'][0]
        pos, _, pose_valid = geometry.foot_pose(knee, ankle, toe, S.FOOT_OFFSET_M, rfps)
        pose_valid = policy.pose_support(pose_valid, rfps, S.DROPOUT_MARGIN_S)
        native_valid = native_edges & pose_valid
        native = dict(acc=np.linalg.norm(sigproc.omc_derivative(pos, rfps) + [0, S.G, 0], axis=1),
                      angvel=sigproc.omc_angular_speed(Rotation.from_matrix(rotation), rfps))
        released = dict(acc=np.linalg.norm(sigproc.omc_derivative(pos, rfps, robust=False) + [0, S.G, 0], axis=1),
                        angvel=sigproc.omc_angular_speed(Rotation.from_matrix(rotation), rfps, robust=False))
        ins = data['insoles'][foot]
        acc, gyr = ins['acc'] * S.G, np.deg2rad(ins['gyr'])
        filled_gyr = sigproc.bridge_gaps(gyr)
        smooth = lambda x, diffs=2: sigproc.matched(x, fps, diffs, reference_fps=rfps)
        aligned = dict(acc=inertial.insole_acc_magnitude(acc, gyr, fps, smooth),
                       angvel=np.linalg.norm(smooth(filled_gyr, 1), axis=1))
        report_aligned = {c: value.copy() for c, value in aligned.items()}
        report_observed = reporting.imu_observations(acc, gyr)
        display = {}
        valid = np.isfinite(acc).all(axis=1) & np.isfinite(gyr).all(axis=1)
        for c, x in (('acc', acc), ('angvel', gyr)):
            raw = sigproc.bridge_gaps(x)
            if S.IMU_LOWPASS_HZ > 0:
                raw = sigproc.lowpass(raw, fps, S.IMU_LOWPASS_HZ, S.IMU_LOWPASS_ORDER)
            display[c] = np.where(np.isfinite(x).all(axis=1), np.linalg.norm(raw, axis=1), np.nan)
        ref = {c: sigproc.at_times(x, query, rfps, ref_use=native_valid) for c, x in native.items()}
        prepared = pair.prepare(display, aligned, native, fps, rfps,
            sensor_observed=report_observed, reference_observed=pose_valid,
            reference_origin_s=data['delta_s'])
        shown, fitted, reference = (prepared[k] for k in ('shown', 'fitted', 'fit_ref'))
        ref = {c: r.at(t) for c, r in prepared['raw_references'].items()}
        sig[foot] = dict(display=display, aligned=aligned, reference=ref,
                         native_reference=native, native_reference_released=released,
                         report_aligned=report_aligned, report_observed=report_observed,
                         shown=shown, fitted=fitted, fit_ref=reference, valid=valid,
                         ref_valid=np.isfinite(reference).all(axis=1), force=ins['force'],
                         report_reference_support=sigproc.valid_on_grid(
                             reporting.guarded(pose_valid, rfps), rt, query))
        sig[foot].update(prepared)
    hips = data['poses']['Hips'][0]
    sig['newton_reference'] = S.G + sigproc.omc_derivative(hips, rfps)[:, 1]
    sig['newton_reference_lp'], sig['newton_reference_lp_report'] = finite_filter(
        sig['newton_reference'], rfps, return_values=True)
    return sig
