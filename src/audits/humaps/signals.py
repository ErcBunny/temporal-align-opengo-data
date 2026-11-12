"""The signals of a HUMAPS-4D take: the sensor and reference series of each pair, the Newton check's references."""

import numpy as np

from audit_core import geometry, deleva, figures, fitting, inertial, sigproc, pair, reporting

from . import settings as S
from .settings import ALL_IMU_SITES, FEET, FOOT_SIDES, JOINT_NAMES, NEWTON_LABELS, OMC_FPS, site_joints


def vert_scale(joints, height_m):
    """The factor of (Head - Neck) that puts the vertex at the subject's standing height: the median of
    (height - Head_z) / (Head_z - Neck_z) over the upright frames (the head at least at the 90th
    percentile of its height in the take, so sitting and bending do not count) where the head is above
    the neck."""
    head = joints['Head'][:, 2]
    dz = head - joints['Neck'][:, 2]
    ok = (dz > 0.02) & (head >= np.percentile(head, 90))
    if int(ok.sum()) < 10:
        return 1.5
    v = (height_m - head[ok]) / dz[ok]
    return float(np.clip(np.median(v), 0.5, 3.0))


def trunk_stations(gender):
    """de Leva's OMPH and XYPH as fractions of the way from MIDH to SUPR: his trunk lengths (up, mid,
    low) scaled to the whole MIDH -> SUPR span (SUPR is taken at the Neck joint)."""
    up, mid, low = deleva.DE_LEVA_TRUNK_MM[gender]
    total = up + mid + low
    return {'OMPH': low / total, 'XYPH': (low + mid) / total, 'SUPR': 1.0}


def centre_of_mass(joints, gender, height_m):
    """The whole-body centre of mass (n, 3; m) by de Leva's segmental method (deleva.DE_LEVA) on the QTM
    joints, with the landmark approximations of the section above."""
    scale = vert_scale(joints, height_m)
    stations = trunk_stations(gender)

    def at(name, side):
        if name == 'MIDH':
            return (joints['LeftUpLeg'] + joints['RightUpLeg']) / 2
        if name == 'MIDG':
            return joints['Head']
        if name == 'VERT':
            return joints['Head'] + scale * (joints['Head'] - joints['Neck'])
        if name in stations:
            return at('MIDH', side) + stations[name] * (joints['Neck'] - at('MIDH', side))
        if name == 'SJC':
            return joints[f'{side}Arm']
        if name == 'EJC':
            return joints[f'{side}ForeArm']
        if name == 'WJC':
            return joints[f'{side}Hand']
        if name == 'MET3':
            return joints[f'{side}Hand'] + 0.5 * (joints[f'{side}Hand'] - joints[f'{side}ForeArm'])
        if name == 'HJC':
            return joints[f'{side}UpLeg']
        if name == 'KJC':
            return joints[f'{side}Leg']
        if name == 'AJC':
            return joints[f'{side}Foot']
        if name == 'HEEL':
            return joints[f'{side}Foot']
        if name == 'TTIP':
            return joints[f'{side}ToeBase']
        raise ValueError(f'no landmark for de Leva name {name}')

    return deleva.centre_of_mass(at, gender, sides=('Left', 'Right'), single_side=None)


def omc_valid(lost, fps):
    """Per OMC frame, whether its reference is trusted: not within OMC_DROPOUT_MARGIN_S of a frame the
    skeleton lost (the interpolation across it bends the positions, which the differentiation and its
    filters spread out)."""
    return geometry.trusted(lost, fps, S.OMC_DROPOUT_MARGIN_S)


def foot_point(joints, side, fps=OMC_FPS):
    """ToeBase + R @ omc.foot_offset_m and original three-point validity."""
    point, _, valid = geometry.foot_pose(joints[f'{side}Leg'], joints[f'{side}Foot'],
                                        joints[f'{side}ToeBase'], S.FOOT_OFFSET_M, fps)
    return point, valid


def standing_pitch(joints, side):
    """Standing-pitch/flat-stance diagnostic; never changes the reference point.

    Use one second of low, still ankle/toe frames when available, otherwise low
    toe frames or the whole take. This retains the cross-take skeleton-pose flags.
    """
    ankle, ball = joints[f'{side}Foot'], joints[f'{side}ToeBase']
    speed = lambda p: np.linalg.norm(np.gradient(p, axis=0), axis=1) * OMC_FPS
    axis = ball - ankle
    length = np.linalg.norm(axis, axis=1, keepdims=True)
    x = np.divide(axis, length, out=np.full_like(axis, np.nan), where=length > 1e-8)
    low = ball[:, 2] < np.percentile(ball[:, 2], 20) + S.STILL_HEIGHT_M
    flat = low & (speed(ankle) < S.STILL_MPS) & (speed(ball) < S.STILL_MPS)
    use = flat if flat.sum() >= OMC_FPS else low if low.sum() >= OMC_FPS else np.ones(len(x), bool)
    pitch = float(np.median(np.arcsin(np.clip(-x[use, 2], -1, 1))))
    return float(np.degrees(pitch)), bool(flat.sum() >= OMC_FPS)


def reference_joints(name):
    """The skeleton joints a pair's OMC reference (or a Newton reference: 'com', 'hips') is computed from."""
    if name in FEET:
        return [f'{FOOT_SIDES[name]}{j}' for j in ('Leg', 'Foot', 'ToeBase')]
    if name in ALL_IMU_SITES:
        side, j1, j2 = site_joints(name)
        return [f'{side}{j1}', f'{side}{j2}']
    return {'com': JOINT_NAMES, 'hips': ['Hips']}[name]


def extract_signals(data):
    """The signals of one take, acc in m/s^2, angular velocity in rad/s, force left in N (divided by the
    weight for the Newton check).

    IMU_LOWPASS_HZ > 0 low-passes the displayed insole and IMU acc and insole gyro; the ``_matched``
    versions are matched() from the data as released (the gyro as one differentiation). ``<foot>_angvel``
    is the insole |gyro|, ``<foot>_ref_angvel`` the OMC foot's (sigproc.omc_angular_speed() of its orientation)
    on the OMC frames. ``<pair>_ref`` is the OMC reference acc magnitude on the OMC
    frames; ``<pair>_ref_at0`` is it splined at the sensor's own frames (NaN beyond the recording):
    the released comparison and the breakpoint search's input. ``<pair>_fit`` is the matched magnitude
    with the insole's dropped-sample frames end-held (no NaN): what the fits read, the ``data`` mask and
    use0 leaving those frames out of everything. ``<pair>_omc_valid``: per OMC frame, omc_valid() of the
    frames where the skeleton lost a joint the pair's reference uses (reference_joints()),
    also excluding unusable three-point foot poses and the same dropout margin;
    ``<pair>_omc_ok`` it at the sensor's own frames. ``newton_refs``: per reference in NEWTON_REFS, g
    plus the vertical acc of the reference; ``newton_valid`` its omc_valid()."""
    fps_o = data['fps']['omc']
    n_o = len(data['skeleton']['t'])
    t_o = np.arange(n_o) / fps_o
    gravity = np.array([0.0, 0.0, S.G])
    joints = data['skeleton']['joints']
    lost = data['skeleton']['lost']
    valid = lambda name: omc_valid(lost[:, [JOINT_NAMES.index(j) for j in reference_joints(name)]].any(axis=1), fps_o)

    def displayed(x, fps):
        return sigproc.lowpass(x, fps, S.IMU_LOWPASS_HZ, S.IMU_LOWPASS_ORDER) if S.IMU_LOWPASS_HZ > 0 else x

    sig = dict(t_omc=t_o, weight_kg=data['measures']['weight_kg'], fps=data['fps'])
    for foot in FEET:
        fps, side = data['fps']['insole'], FOOT_SIDES[foot]
        acc = sigproc.bridge_gaps(data['insoles']['feet'][foot]['acc'])     # NaN frames (dropped samples) filled
        data_mask = data['insoles']['data']
        t_s = data['insoles']['time']
        point, pose_valid = foot_point(joints, side, fps_o)
        sig[f'{foot}_pitch_deg'], sig[f'{foot}_flat'] = standing_pitch(joints, side)
        ref = np.linalg.norm(sigproc.omc_derivative(point, fps_o) + gravity, axis=1)
        sig[f'{foot}_ref_released'] = np.linalg.norm(sigproc.omc_derivative(point, fps_o, robust=False) + gravity,
                                                     axis=1)
        display = np.linalg.norm(displayed(acc, fps), axis=1) * S.G
        matched_v = inertial.insole_acc_magnitude(
            data['insoles']['feet'][foot]['acc'] * S.G,
            np.deg2rad(data['insoles']['feet'][foot]['gyr']), fps,
            lambda a: sigproc.matched(a, fps, reference_fps=fps_o),
            acc_mask=data_mask, gyr_mask=data_mask)
        sig[f'{foot}_acc'] = np.where(data_mask, display, np.nan)
        sig[f'{foot}_acc_matched'] = np.where(data_mask, matched_v, np.nan)
        gyr = np.deg2rad(sigproc.bridge_gaps(data['insoles']['feet'][foot]['gyr']))
        sig[f'{foot}_angvel'] = np.where(data_mask, np.linalg.norm(displayed(gyr, fps), axis=1), np.nan)
        sig[f'{foot}_angvel_matched'] = np.where(data_mask, np.linalg.norm(sigproc.matched(gyr, fps, 1, reference_fps=fps_o), axis=1),
                                                 np.nan)
        rot = data['skeleton']['foot_rot'][side]
        sig[f'{foot}_omc_valid'] = valid(foot) & omc_valid(~pose_valid, fps_o)
        ref_valid = sig[f'{foot}_omc_valid']
        sig[f'{foot}_ref_angvel'] = sigproc.omc_angular_speed(rot, fps_o)
        sig[f'{foot}_ref_angvel_released'] = sigproc.omc_angular_speed(rot, fps_o, robust=False)
        sig[f'{foot}_angvel_ref_at0'] = sigproc.at_times(sig[f'{foot}_ref_angvel'], t_s, fps_o, ref_use=ref_valid)
        sig[f'{foot}_data'] = data_mask
        sig[f'{foot}_ref'] = ref
        sig[f'{foot}_ref_at0'] = sigproc.at_times(ref, t_s, fps_o, ref_use=ref_valid)
        ball = np.linalg.norm(sigproc.omc_derivative(joints[f'{side}ToeBase'], fps_o) + gravity, axis=1)
        sig[f'{foot}_ball_at0'] = sigproc.at_times(ball, t_s, fps_o, ref_use=ref_valid)
        observed = reporting.imu_observations(data['insoles']['feet'][foot]['acc'],
            data['insoles']['feet'][foot]['gyr'], data_mask)
        prepared = pair.prepare(
            {c: sig[f'{foot}_{c}'] for c in sigproc.FOOT_CHANNEL_NAMES},
            {c: sig[f'{foot}_{c}_matched'] for c in sigproc.FOOT_CHANNEL_NAMES},
            {'acc': ref, 'angvel': sig[f'{foot}_ref_angvel']}, fps, fps_o,
            sensor_observed=observed, reference_observed=ref_valid)
        sig[f'{foot}_pair'] = prepared
        sig[f'{foot}_fit_display'], sig[f'{foot}_fit'], sig[f'{foot}_fit_ref'] = (
            prepared[k] for k in ('shown', 'fitted', 'fit_ref'))
        sig[f'{foot}_omc_ok'] = sigproc.valid_on_grid(ref_valid, t_o, t_s)
        sig[f'{foot}_force'] = data['insoles']['feet'][foot]['force']
        sig[f'{foot}_t'] = t_s
    for site in S.IMU_SITES:
        fps, (side, j1, j2) = data['fps']['imu'], site_joints(site)
        acc = data['imu']['acc'][site]
        gyr = np.deg2rad(data['imu']['gyr'][site])
        t_s = np.arange(len(acc)) / fps
        point = joints[f'{side}{j1}'] + S.SITE_POINT * (joints[f'{side}{j2}'] - joints[f'{side}{j1}'])
        ref = np.linalg.norm(sigproc.omc_derivative(point, fps_o) + gravity, axis=1)
        sig[f'{site}_omc_valid'] = valid(site)
        ref_valid = sig[f'{site}_omc_valid']
        sig[f'{site}_acc'] = np.linalg.norm(displayed(acc, fps), axis=1) * S.G
        sig[f'{site}_acc_matched'] = inertial.measured_acc_magnitude(
            acc*S.G, gyr, fps, lambda a: sigproc.matched(a, fps, reference_fps=fps_o))
        sig[f'{site}_fit_display'] = sig[f'{site}_acc'][:, None]
        sig[f'{site}_fit'] = sig[f'{site}_acc_matched'][:, None]
        sig[f'{site}_data'] = np.ones(len(acc), bool)
        sig[f'{site}_ref'] = ref
        sig[f'{site}_ref_at0'] = sigproc.at_times(ref, t_s, fps_o, ref_use=ref_valid)
        sig[f'{site}_fit_ref'] = sig[f'{site}_ref_at0'][:, None]
        sig[f'{site}_omc_ok'] = sigproc.valid_on_grid(ref_valid, t_o, t_s)
        sig[f'{site}_t'] = t_s
        prepared = pair.prepare({'acc': sig[f'{site}_acc']}, {'acc': sig[f'{site}_acc_matched']},
            {'acc': ref}, fps, fps_o, sensor_observed=reporting.imu_observations(acc, gyr)['acc'],
            reference_observed=ref_valid, names=['acc'])
        sig[f'{site}_pair'] = prepared
        sig[f'{site}_fit_display'], sig[f'{site}_fit'], sig[f'{site}_fit_ref'] = (
            prepared[k] for k in ('shown', 'fitted', 'fit_ref'))
    refs = {'com': centre_of_mass(joints, data['measures']['gender'], data['measures']['height_m']),
            'hips': joints['Hips']}
    sig['newton_refs'] = {ref: S.G + sigproc.omc_derivative(refs[ref], fps_o)[:, 2] for ref in S.NEWTON_REFS}
    sig['newton_valid'] = {ref: valid(ref) for ref in S.NEWTON_REFS}
    return sig


def sensor_fps(data, name):
    """The frame rate of a pair's sensor stream."""
    return data['fps']['insole'] if name in FEET else data['fps']['imu']


def warp_to(x, fps, corr, t_dst):
    """A sensor series ``x`` on the target times ``t_dst`` (s) by its correction: each segment's
    samples (sensor time t) belong at t - d(t), within that segment only (never across a breakpoint);
    target times no segment reaches stay NaN; where two segments reach the same time the later one
    wins (fitting.warp(), but onto another grid: the Newton check's force on the OMC frames)."""
    return fitting.warp(x, fps, corr, grid=t_dst)


def ncc_pairs(sig, res):
    """(label, signal as displayed, signal as used for alignment, reference, fps) of the NCC delta subplot, as
    released, keyed by PAIR_COLORS keys; the force sum against the first Newton reference (one version: None)."""
    fps_i, fps_m, fps_o = sig['fps']['insole'], sig['fps']['imu'], sig['fps']['omc']
    out = {foot: (figures.PAIR_LABELS[foot], *(sig[f'{foot}_{k}'] for k in ('fit_display', 'fit', 'fit_ref')), fps_i)
           for foot in FEET}
    ref = S.NEWTON_REFS[0]
    out['Force'] = (f'force sum vs {NEWTON_LABELS[ref]}', res['Newton']['raw_released'], None,
                    sig['newton_refs'][ref], fps_o)
    for site in S.IMU_SITES:
        out[site] = (figures.PAIR_LABELS[site], sig[f'{site}_acc'], sig[f'{site}_acc_matched'], sig[f'{site}_ref_at0'],
                     fps_m)
    return out


def ncc_force_valid(sig, res):
    """Original force support on the Newton grid, at both placements (diagnostic only)."""
    t = sig['t_omc']
    before, after = np.ones((2, len(t)), bool)
    for foot in FEET:
        valid = np.isfinite(sig[f'{foot}_force']) & sig[f'{foot}_data']
        before &= sigproc.valid_on_grid(valid, sig[f'{foot}_t'], t)
        after &= warp_to(valid.astype(float), sig['fps']['insole'], res[foot], t) > 1 - 1e-9
    return before, after
