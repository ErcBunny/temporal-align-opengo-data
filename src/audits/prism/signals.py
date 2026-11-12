"""The signals of a PRISM take: the sensor and reference series of each pair, the Newton check's references."""

import numpy as np
from scipy.spatial.transform import Rotation

from audit_core import figures, inertial, sigproc, pair, reporting

from . import settings as S
from .smpl import centre_of_mass


def extract_signals(data):
    """The signals of one take, acc in m/s^2, angular velocity in rad/s, force in N/kg.

    IMU_LOWPASS_HZ > 0 low-passes the displayed insole IMU and Xsens vectors; the ``_matched`` versions
    are matched() from the data as released (the gyro as one differentiation). The OMC acc is derived from
    imu_gt's positions like PRISM's (omc_derivative(): it reproduces imu_gt's acc), its glitches filtered out;
    ``<foot>_smpl_angvel``: omc_angular_speed() of imu_gt's foot orientation; the feet's ``_released``: both
    as released (without the filter), for display. ``newton_refs``: per reference in NEWTON_REFS, g
    plus its vertical acc (newton_acc())."""
    imu, imu_gt, insole = data['imu'], data['imu_gt'], data['insole']
    fps = data['info']['data_info']['fps']
    gravity = np.array([0.0, 0.0, S.G])

    def displayed(x):
        return sigproc.lowpass(x, fps, S.IMU_LOWPASS_HZ, S.IMU_LOWPASS_ORDER) if S.IMU_LOWPASS_HZ > 0 else x

    sig = {}
    for foot in sigproc.FEET:
        acc = imu[foot]['acc_local_raw'].astype(np.float64)
        sig[f'{foot}_insole_acc'] = np.linalg.norm(displayed(acc), axis=1) * S.G
        sig[f'{foot}_insole_acc_matched'] = inertial.insole_acc_magnitude(
            acc * S.G, np.deg2rad(imu[foot]['gyr_local_raw'].astype(np.float64)), fps,
            lambda a: sigproc.matched(a, fps))
        sig[f'{foot}_smpl_acc'] = np.linalg.norm(sigproc.omc_derivative(imu_gt[foot]['pos_world'], fps) + gravity,
                                                 axis=1)
        sig[f'{foot}_smpl_acc_released'] = np.linalg.norm(imu_gt[foot]['acc_world'] + gravity, axis=1)
        gyr = np.deg2rad(imu[foot]['gyr_local_raw'].astype(np.float64))
        sig[f'{foot}_insole_angvel'] = np.linalg.norm(displayed(gyr), axis=1)
        sig[f'{foot}_insole_angvel_matched'] = np.linalg.norm(sigproc.matched(gyr, fps, 1), axis=1)
        rot = Rotation.from_matrix(imu_gt[foot]['ori_world'])
        sig[f'{foot}_smpl_angvel'] = sigproc.omc_angular_speed(rot, fps)
        sig[f'{foot}_smpl_angvel_released'] = sigproc.omc_angular_speed(rot, fps, robust=False)
        sig[f'{foot}_force'] = insole[foot]['force'][:, 0].astype(np.float64)
        sig[f'{foot}_pair'] = pair.prepare(
            {c: sig[f'{foot}_insole_{c}'] for c in sigproc.FOOT_CHANNEL_NAMES},
            {c: sig[f'{foot}_insole_{c}_matched'] for c in sigproc.FOOT_CHANNEL_NAMES},
            {c: sig[f'{foot}_smpl_{c}'] for c in sigproc.FOOT_CHANNEL_NAMES}, fps, fps,
            sensor_observed=reporting.imu_observations(acc, gyr))
    sig['force_sum'] = sig['L_Foot_force'] + sig['R_Foot_force']
    for site in S.XSENS_SITES:
        sig[f'{site}_smpl_acc'] = sigproc.omc_derivative(imu_gt[site]['pos_world'], fps)
        xsens = imu[site]['acc_world_raw'].astype(np.float64)
        sig[f'{site}_xsens_acc'] = displayed(xsens)
        sig[f'{site}_xsens_acc_matched'] = sigproc.matched(xsens, fps)
        sig[f'{site}_pair'] = pair.prepare({'acc': sig[f'{site}_xsens_acc']},
            {'acc': sig[f'{site}_xsens_acc_matched']}, {'acc': sig[f'{site}_smpl_acc']},
            fps, fps, sensor_observed=np.isfinite(xsens).all(axis=1), names=['acc'], raw_single=True)
    sig['newton_refs'] = {ref: S.G + newton_acc(data, ref)[:, 2] for ref in S.NEWTON_REFS}
    return sig


def newton_acc(data, ref):
    """The acc (n, 3; world frame, gravity removed) of the Newton check's reference ``ref``: com, the
    whole-body centre of mass (centre_of_mass(), differentiated by omc_derivative()); omc_pelvis, the
    OMC/SMPL pelvis vertex."""
    if ref == 'com':
        com = centre_of_mass(data['smpl_params'], S.SMPL_DIR)
        return sigproc.omc_derivative(com, data['info']['data_info']['fps'])
    return sigproc.omc_derivative(data['imu_gt']['Pelvis']['pos_world'], data['info']['data_info']['fps'])


def foot_signals(sig, name):
    """foot_channels() of a PRISM foot."""
    if f'{name}_pair' in sig:
        p = sig[f'{name}_pair']
        return p['shown'], p['fitted'], p['fit_ref']
    channels = sigproc.FOOT_CHANNEL_NAMES
    return sigproc.foot_channels(*({c: sig[f'{name}_insole_{c}{v}'] for c in channels} for v in ('', '_matched')),
                                 {c: sig[f'{name}_smpl_{c}'] for c in channels})


def pair_signals(sig, name):
    """(sensor as displayed, sensor matched(), OMC reference) of a pair in pairs(), each (n, channels)."""
    if f'{name}_pair' in sig:
        p = sig[f'{name}_pair']
        return p['shown'], p['fitted'], p['fit_ref']
    if name in sigproc.FEET:
        return foot_signals(sig, name)
    return sig[f'{name}_xsens_acc'], sig[f'{name}_xsens_acc_matched'], sig[f'{name}_smpl_acc']


def ncc_pairs(sig):
    """(label, signal as displayed, signal as used for alignment, reference) of the NCC delta subplot, as
    released, keyed by PAIR_COLORS keys; the force sum against the first Newton reference (one version: None)."""
    out = {foot: (figures.PAIR_LABELS[foot], *foot_signals(sig, foot)) for foot in sigproc.FEET}
    ref = S.NEWTON_REFS[0]
    out['Force'] = (f'force sum vs {figures.NEWTON_LABELS[ref]}', sig['force_sum'], None, sig['newton_refs'][ref])
    for site in S.XSENS_SITES:
        out[site] = (figures.PAIR_LABELS[site], sig[f'{site}_xsens_acc'], sig[f'{site}_xsens_acc_matched'],
                     sig[f'{site}_smpl_acc'])
    return out
