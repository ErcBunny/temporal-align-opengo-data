"""The signals of a KEDL take on the QTM clock (s from its frame 0): per foot the insole on its own frames at the
authors' placement with the OMC foot reference, the Xsens suit's segments on its frames with their OMC segments, and the
references of the two validations on the QTM frames (the treadmill's belts, the OMC de Leva centre of mass and
pelvis)."""

import numpy as np

from audit_core import geometry
from audit_core.geometry import rigid_rotation
from scipy.spatial.transform import Rotation

from audit_core import reporting, deleva, inertial, resampling, sigproc

from . import settings as S
from .settings import DELEVA_MARKERS, FEET, INSOLE_FPS, OMC_FPS, PELVIS_MARKERS, SIDE, XSENS_FPS, XSENS_SEGMENTS
from .data import read_authors, read_insole, read_mvnx, read_qtm


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def trusted(lost, fps=OMC_FPS):
    """The frames not within omc.dropout_margin_s of a frame in ``lost``."""
    return geometry.trusted(lost, fps, S.OMC_DROPOUT_MARGIN_S)


def marker_set(markers, names):
    """The markers ``names`` (frames, k, 3; m) with their missing frames interpolated, and the frames OMC is trusted in
    (trusted(): none of them missing nearby)."""
    return geometry.marker_set(markers, names, OMC_FPS, S.OMC_DROPOUT_MARGIN_S)


def foot_frame(points, side, *, min_sine=0.15, max_speed=None, return_source=False):
    """LM/CAL/MM/1MT/5MT -> M frame; use LM, then MM, else degenerate.

    Each candidate plane contains its ankle marker, 1MT and 5MT. CAL is
    projected onto it; origin M is the metatarsal midpoint, x points CAL_proj
    to M, z is dorsal, y = z cross x. source: 0 unavailable, 1 LM, 2 MM.
    """
    lm, cal, mm, m1, m5 = np.moveaxis(points, 1, 0)
    m = (m1+m5)/2
    dorsal = np.cross(m1-cal, m5-cal)*(1 if side == 'L' else -1)
    dorsal_size = np.linalg.norm(dorsal, axis=1)
    cal_ok = np.isfinite(cal).all(axis=1) & ~(cal == 0).all(axis=1)
    candidates = []
    for ankle in (lm, mm):
        z, good = geometry.triangle_normal(ankle, m1, m5, min_sine)
        direction = np.einsum('ni,ni->n', z, dorsal)
        good &= cal_ok & (dorsal_size > 1e-12) & (np.abs(direction) >= min_sine*dorsal_size)
        z *= np.sign(direction[:, None])
        cal_proj = cal-np.einsum('ni,ni->n', cal-ankle, z)[:, None]*z
        x = m-cal_proj
        length = np.linalg.norm(x, axis=1)
        good &= length > 1e-8
        rotation = np.full((len(points), 3, 3), np.nan)
        x = x[good]/length[good, None]
        rotation[good] = np.stack((x, np.cross(z[good], x), z[good]), axis=2)
        if max_speed is not None:
            good = geometry.stable_rotation_support(rotation, good, OMC_FPS, max_speed)
        candidates.append((rotation, good))
    source = np.where(candidates[0][1], 1, np.where(candidates[1][1], 2, 0))
    valid = source > 0
    rotation = np.full((len(points), 3, 3), np.nan)
    for i, (candidate, _) in enumerate(candidates, 1):
        rotation[source == i] = candidate[source == i]
    origin = np.where(valid[:, None], m, np.nan)
    result = (origin, rotation, valid)
    return (*result, source) if return_source else result


def omc_foot(markers, side):
    """LM-first, MM-fallback three-point foot references on the QTM grid.

    Acceleration uses M + R @ omc.foot_offset_m; z is dorsal and QTM has y up.
    Missing/degenerate poses, implausible steps and LM/MM switches receive the
    existing dropout guard. Filling never adds observations. Vector deglitching
    uses a rotation-equivariant geometric median for this foot reference only.
    """
    base = [f'{side}{m}' for m in ('CAL', '1MT', '5MT')]
    if not all(n in markers for n in base) or not any(f'{side}{m}' in markers for m in ('LM', 'MM')):
        return None
    missing = np.full_like(markers[base[0]], np.nan)
    points = np.stack([markers.get(f'{side}{m}', missing) for m in ('LM', 'CAL', 'MM', '1MT', '5MT')], axis=1)
    origin, rotation, observed, source = foot_frame(points, side, min_sine=S.FOOT_MIN_TRIANGLE_SINE,
        max_speed=S.FOOT_MAX_ANGULAR_SPEED, return_source=True)
    observed = geometry.stable_rotation_support(rotation, observed, OMC_FPS, S.FOOT_MAX_ANGULAR_SPEED)
    switches = (source[1:] != source[:-1]) & (source[1:] > 0) & (source[:-1] > 0)
    observed[:-1] &= ~switches
    observed[1:] &= ~switches
    point, rot, _ = geometry.marker_pose(origin, rotation, observed, S.FOOT_OFFSET_M, OMC_FPS)
    valid = trusted(~observed)
    if rot is None:
        valid[:] = False
        acc = angvel = np.full(len(point), np.nan)
    else:
        acc = np.linalg.norm(sigproc.omc_derivative(point, OMC_FPS) + [0, S.G, 0], axis=1)
        angvel = sigproc.omc_angular_speed(rot, OMC_FPS)
    return dict(acc=np.where(valid, acc, np.nan), angvel=np.where(valid, angvel, np.nan), valid=valid,
                origin='M', offset_m=list(S.FOOT_OFFSET_M), plane_source=source)


def belt_force(belt, n_frames):
    """A treadmill belt's vertical force (N) on the QTM frames: low-passed at signals.ncc_lowpass_hz (missing analog
    samples bridged), then the analog sample at each frame (the analog rate a whole multiple of the frame rate); and the
    trusted frames (not near a missing sample)."""
    step = int(round(belt['fps'] / OMC_FPS))
    if step < 1 or abs(step * OMC_FPS - belt['fps']) > 1e-6 * belt['fps']:
        raise ValueError(f'the belt\'s rate {belt["fps"]:g} Hz is not a whole multiple of {OMC_FPS:g} Hz')
    fz = sigproc.lowpass(sigproc.bridge_gaps(belt['fz']), belt['fps'])[::step][:n_frames]
    nan = ~np.isfinite(belt['fz'][:n_frames * step])
    lost = np.zeros(n_frames, bool)
    lost[:len(nan) // step] = nan[:len(nan) // step * step].reshape(-1, step).any(axis=1)
    return fz, trusted(lost)


def pelvis_reference(markers):
    """The Newton check's pelvis reference: g + a_z (m/s^2; y up) of the centre of the OMC pelvis markers
    (PELVIS_MARKERS), the shared OMC derivative, and the trusted frames. None without the markers."""
    if not all(n in markers for n in PELVIS_MARKERS):
        return None
    pts, valid = marker_set(markers, PELVIS_MARKERS)
    return S.G + sigproc.omc_derivative(pts.mean(axis=1), OMC_FPS)[:, 1], valid


def deleva_centre_of_mass(markers, sex, height_m, shoe_m):
    """The whole-body centre of mass (frames, 3; m) by de Leva's segmental method (deleva.DE_LEVA, ``sex``'s parameters)
    on the OMC markers (DELEVA_MARKERS), and the trusted frames; None without the markers. Landmarks: HEEL the heel
    marker CAL, TTIP CAL + the shoe length ``shoe_m`` along CAL -> the metatarsal heads' midpoint; AJC, KJC the malleoli
    (LM, MM) and femoral epicondyles' (LFE, MFE) midpoints; HJC by Bell et al. (1990) from RASI, LASI, SACR (from the
    ASIS midpoint 0.19 W posterior, 0.36 W lateral, 0.30 W inferior, W the inter-ASIS distance); MIDH the HJCs'
    midpoint; SUPR CLAV; XYPH and OMPH on MIDH -> SUPR at de Leva's trunk proportions (deleva.DE_LEVA_TRUNK_MM). No
    head or arm markers: VERT on the trunk axis (MIDH -> SUPR) above CLAV, at the subject's height ``height_m`` in the
    upright frames (the median offset over the frames CLAV is at least at its 90th height percentile), MIDG one de Leva
    head length below it (C7 is not used: it can be missing for much of a take); SJC 17% of the bi-acromial width
    below each ACR (Rab et al. 2002), EJC, WJC, MET3 hanging from it along the trunk axis by de Leva's mean lengths
    (deleva.DE_LEVA_LENGTH_MM): the arms move with the trunk, without swing."""
    if not all(n in markers for n in DELEVA_MARKERS):
        return None
    pts, valid = marker_set(markers, DELEVA_MARKERS)
    m = {name: pts[:, k] for k, name in enumerate(DELEVA_MARKERS)}
    mid = lambda a, b: (m[a] + m[b]) / 2
    # pelvis frame (Bell): lateral to the right, anterior, superior
    lat = unit(m['RASI'] - m['LASI'])
    asis = mid('RASI', 'LASI')
    ant = asis - m['SACR']
    ant = unit(ant - (ant * lat).sum(axis=1, keepdims=True) * lat)
    sup = np.cross(lat, ant)
    if np.median(sup[:, 1]) < 0:
        sup = -sup
    w = np.linalg.norm(m['RASI'] - m['LASI'], axis=1)[:, None]
    hjc = {s: asis + w * (-0.19 * ant + sign * 0.36 * lat - 0.30 * sup) for s, sign in (('R', 1), ('L', -1))}
    midh = (hjc['R'] + hjc['L']) / 2
    supr = m['CLAV']
    up = unit(supr - midh)
    up_, mid_, low_ = deleva.DE_LEVA_TRUNK_MM[sex]
    trunk = up_ + mid_ + low_
    upright = supr[:, 1] >= np.percentile(supr[:, 1], 90)
    to_top = float(np.median((height_m - supr[upright, 1]) / up[upright, 1]))
    lengths = {k: v / 1000 for k, v in deleva.DE_LEVA_LENGTH_MM[sex].items()}
    vert = supr + to_top * up
    shoulder = 0.17 * np.linalg.norm(m['RACR'] - m['LACR'], axis=1)[:, None]

    def at(name, side):
        if name == 'HEEL':
            return m[f'{side}CAL']
        if name == 'TTIP':
            return m[f'{side}CAL'] + shoe_m * unit(mid(f'{side}1MT', f'{side}5MT') - m[f'{side}CAL'])
        if name == 'AJC':
            return mid(f'{side}LM', f'{side}MM')
        if name == 'KJC':
            return mid(f'{side}LFE', f'{side}MFE')
        if name == 'HJC':
            return hjc[side]
        if name == 'MIDH':
            return midh
        if name == 'SUPR':
            return supr
        if name in ('XYPH', 'OMPH'):
            return midh + (low_ + (mid_ if name == 'XYPH' else 0)) / trunk * (supr - midh)
        if name == 'VERT':
            return vert
        if name == 'MIDG':
            return vert - lengths['head'] * up
        sjc = m[f'{side}ACR'] - shoulder * up
        hang = {'SJC': 0, 'EJC': lengths['upper_arm'], 'WJC': lengths['upper_arm'] + lengths['forearm'],
                'MET3': lengths['upper_arm'] + lengths['forearm'] + lengths['hand']}[name]
        return sjc - hang * up

    return deleva.centre_of_mass(at, sex, sides=('R', 'L'), single_side=None), valid


def newton_references(markers, auth, shoe_m):
    """The Newton check's references (NEWTON_REFS) present in the take: per reference g + a_z (m/s^2; y up; the shared
    OMC derivative) and the trusted frames."""
    out = {}
    com = deleva_centre_of_mass(markers, auth['sex'], auth['height_m'], shoe_m)
    if com is not None:
        out['com'] = (S.G + sigproc.omc_derivative(com[0], OMC_FPS)[:, 1], com[1])
    pelvis = pelvis_reference(markers)
    if pelvis is not None:
        out['pelvis'] = pelvis
    return out


def xsens_signals(mv, markers, auth):
    """The Xsens suit (data.read_mvnx() ``mv``) on its frames (240 Hz). Per segment of XSENS_SEGMENTS whose sensor and
    markers are present (each also with the suit's placement, for aligning it on its own): the suit's placement on the
    QTM clock (fps, delta, released: frame k at k / 240 - delta, delta the authors' DeltaT.Motion; for a trial they did
    not synchronize the subject's median, moved by fit.xsens_coarse_start()), the sensor's |angular velocity| (rad/s;
    its orientation's frame-to-frame rotation, sigproc.body_angular_velocity()) as recorded and as used for alignment
    (sigproc.matched(): the vector low-passed like one differentiation of the OMC acc, then its magnitude), the frames
    holding data (not within xsens.dropout_margin_s of a dropped frame: an all-zero quaternion, bridged by the nearest
    kept orientation), and the OMC segment's |angular velocity| (its rigid marker set's Kabsch rotation,
    sigproc.omc_angular_speed()) with its trusted frames."""
    n = len(mv['q'])
    m = int(round(S.XSENS_DROPOUT_MARGIN_S * XSENS_FPS))
    keep = lambda lost: ~(np.convolve(lost.astype(float), np.ones(2 * m + 1), 'same') > 0)
    out = dict(fps=XSENS_FPS, delta=auth['motion_s'], released=np.arange(n) / XSENS_FPS - auth['motion_s'],
               segments={}, n_frames=n, lost={})
    for label, sensor, names in XSENS_SEGMENTS:
        if sensor not in mv['sensors']:
            continue
        k = mv['sensors'].index(sensor)
        q = mv['q'][:, k].copy()
        lost = np.linalg.norm(q, axis=1) < 0.5
        observed = ~lost & np.isfinite(q).all(axis=1)
        out['lost'][label] = float(lost.mean())
        if lost.mean() > 0.5 or not all(nm in markers for nm in names):
            continue
        if lost.any():
            ok = np.flatnonzero(~lost)
            q[lost] = q[ok[np.clip(np.searchsorted(ok, np.flatnonzero(lost)), 0, len(ok) - 1)]]
        w = sigproc.body_angular_velocity(Rotation.from_quat(q[:, [1, 2, 3, 0]]), XSENS_FPS, robust=False)
        data = keep(lost)
        pts, valid = marker_set(markers, names)
        out['segments'][label] = dict(
            fps=XSENS_FPS, delta=auth['motion_s'], released=np.arange(n) / XSENS_FPS - auth['motion_s'],
            angvel=np.where(data, np.linalg.norm(w, axis=1), np.nan),
            angvel_m=np.where(data, np.linalg.norm(sigproc.matched(w, XSENS_FPS, 1, reference_fps=OMC_FPS), axis=1), np.nan), data=data,
            omc=sigproc.omc_angular_speed(rigid_rotation(pts), OMC_FPS), omc_valid=valid, observed=observed)
    return out


def imu_channels(acc, gyr, data):
    """|acc| (m/s^2) and |angular velocity| (rad/s) of an insole's frames as displayed (signals.imu_lowpass_hz, 0:
    as recorded) and as used for alignment ('_m': selected insole acc and matched gyro magnitudes);
    NaN where not ``data`` (bridged for the filters)."""
    original_acc, original_gyr = acc, gyr
    acc, gyr = sigproc.bridge_gaps(acc), sigproc.bridge_gaps(gyr)
    shown = ((lambda x: sigproc.lowpass(x, INSOLE_FPS, S.IMU_LOWPASS_HZ, S.IMU_LOWPASS_ORDER)) if S.IMU_LOWPASS_HZ > 0
             else (lambda x: x))
    out = dict(acc=np.linalg.norm(shown(acc), axis=1), angvel=np.linalg.norm(shown(gyr), axis=1),
               acc_m=inertial.insole_acc_magnitude(original_acc, original_gyr, INSOLE_FPS,
                   lambda a: sigproc.matched(a, INSOLE_FPS, reference_fps=OMC_FPS), acc_mask=data, gyr_mask=data),
               angvel_m=np.linalg.norm(sigproc.matched(gyr, INSOLE_FPS, 1, reference_fps=OMC_FPS), axis=1))
    return {k: np.where(data, v, np.nan) for k, v in out.items()}


def extract(files, prior=None):
    """The signals of one take. Per foot (FEET): the insole on its frames (frame k at its first time stamp + 10 k ms)
    at the authors' placement on the QTM clock (released: k / 100 - delta, delta their DeltaT.Force; for a trial they
    did not synchronize, ``prior``: its subject's median DeltaT, mass, shoe size, height and sex, moved by
    fit.coarse_start()), its channels (imu_channels()), which frames hold data, its total force (N; NaN where no
    sample), its OMC foot reference (omc_foot(); the pair is left out without it) and its belt's force (belt_force());
    the Xsens suit (xsens_signals(); None without the MVNX); the Newton check's references (newton_references()); the
    authors' DeltaT and the subject's data."""
    ins, qtm = read_insole(files['insole']), read_qtm(files['qtm'])
    auth = read_authors(files['authors']) if prior is None else dict(prior, from_prior=True)
    n = qtm['frames']
    shoe_m = auth['shoe_eu'] * 2 / 3 / 100          # Paris point: the shoe (last) length
    sig = dict(xsens=xsens_signals(read_mvnx(files['mvnx']), qtm['markers'], auth) if files['mvnx'].exists() else None,
               n_qtm=n, t_qtm=np.arange(n) / OMC_FPS, authors=auth, shoe_m=shoe_m, feet={},
               newton=newton_references(qtm['markers'], auth, shoe_m),
               insole_t0_ms={f: ins[SIDE[f]]['t0_ms'] for f in FEET},
               insole_step_ms={f: ins[SIDE[f]]['step_ms'] for f in FEET})
    for foot in FEET:
        s, side = ins[SIDE[foot]], SIDE[foot]
        belt, belt_ok = belt_force(qtm['belts'][side], n)
        sig['feet'][foot] = dict(
            fps=INSOLE_FPS, delta=auth['force_s'], released=np.arange(len(s['data'])) / INSOLE_FPS - auth['force_s'],
            data=s['data'], held=s['held'],
            observed=reporting.imu_observations(s['acc'], s['gyr'], s['held']), ch=imu_channels(s['acc'] * S.G, np.deg2rad(s['gyr']), s['data']),
            force=np.where(s['held'], s['force'], np.nan), belt=belt, belt_valid=belt_ok,
            omc=omc_foot(qtm['markers'], side))
    return sig

def on_qtm(t_q, times, y, segs):
    """A series ``y`` whose samples belong at the QTM times ``times`` (s), interpolated onto the QTM frames ``t_q``
    within each segment (frames [a, b) of y) only: NaN where no segment reaches or where the nearest sample is missing,
    the later segment where two do. For low-passed series (and as recorded, for display only)."""
    return resampling.on_grid(y, times, segs, t_q, missing='filled_neighbors')
