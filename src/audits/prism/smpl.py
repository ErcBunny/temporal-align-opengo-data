"""SMPL: joints and vertices from smpl_params, and the whole-body centre of mass (de Leva)."""

import functools
import pickle
from pathlib import Path

import numpy as np
import scipy.sparse

from audit_core import deleva


SMPL_FILES = {'male': 'basicmodel_m_lbs_10_207_0_v1.1.0.pkl', 'female': 'basicmodel_f_lbs_10_207_0_v1.1.0.pkl',
              'neutral': 'basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl'}
SMPL_JOINTS = ['pelvis', 'L_hip', 'R_hip', 'spine1', 'L_knee', 'R_knee', 'spine2', 'L_ankle', 'R_ankle', 'spine3',
               'L_foot', 'R_foot', 'neck', 'L_collar', 'R_collar', 'head', 'L_shoulder', 'R_shoulder', 'L_elbow',
               'R_elbow', 'L_wrist', 'R_wrist', 'L_hand', 'R_hand']
SMPL_J = {n: i for i, n in enumerate(SMPL_JOINTS)}


class _Chumpy:
    """Stands in for chumpy.Ch while unpickling: keeps the pickled state (the array is state['x'])."""
    def __setstate__(self, state):
        self.state = state


class _SmplUnpickler(pickle.Unpickler):
    """The pickled J_regressor names its class by a private module (scipy.sparse.csc), deprecated in SciPy
    and gone in SciPy 2: sparse classes are taken from the scipy.sparse namespace instead."""
    def find_class(self, module, name):
        if module.startswith('chumpy'):
            return _Chumpy
        if module.startswith('scipy.sparse'):
            return getattr(scipy.sparse, name)
        return super().find_class(module, name)


def smpl_available(model_dir, genders=('male', 'female')):
    """Whether the SMPL model files of ``genders`` are in ``model_dir``."""
    return all((Path(model_dir) / SMPL_FILES[g]).is_file() for g in genders)


@functools.lru_cache(maxsize=None)
def smpl_model(gender, model_dir, n_betas=10):
    """The SMPL model arrays for gender (male / female / neutral), shape space cut to n_betas."""
    with open(Path(model_dir) / SMPL_FILES[gender], 'rb') as f:
        d = _SmplUnpickler(f, encoding='latin1').load()
    shapedirs = d['shapedirs']
    shapedirs = np.asarray(shapedirs.state['x'] if isinstance(shapedirs, _Chumpy) else shapedirs)
    return {'v_template': np.asarray(d['v_template'], float), 'shapedirs': shapedirs[..., :n_betas].astype(float),
            'posedirs': np.asarray(d['posedirs'], float), 'J_regressor': d['J_regressor'].toarray(),
            'weights': np.asarray(d['weights'], float), 'parents': np.asarray(d['kintree_table'][0], int)}


def rodrigues(r):
    """Axis-angle (..., 3) to rotation matrices (..., 3, 3)."""
    theta = np.linalg.norm(r, axis=-1, keepdims=True)
    k = r / np.maximum(theta, 1e-12)
    kx, ky, kz = k[..., 0], k[..., 1], k[..., 2]
    zero = np.zeros_like(kx)
    K = np.stack([zero, -kz, ky, kz, zero, -kx, -ky, kx, zero], -1).reshape(*r.shape[:-1], 3, 3)
    s, c = np.sin(theta)[..., None], np.cos(theta)[..., None]
    return np.eye(3) + s * K + (1 - c) * K @ K


def smpl_forward(smpl_params, model_dir, vertex_idx=()):
    """SMPL for the F frames of smpl_params (poses (F, 72) axis-angle, betas (10,) or constant (F, 10), trans
    (F, 3), gender, optionally root_offset (3,); world frame: trans + root_offset). Returns the posed joints
    (F, 24, 3) and the posed vertices vertex_idx (F, len, 3)."""
    poses, betas = np.asarray(smpl_params['poses'], float), np.asarray(smpl_params['betas'], float)
    trans = np.asarray(smpl_params['trans'], float) + np.asarray(smpl_params.get('root_offset', 0), float)
    m = smpl_model(smpl_params['gender'], model_dir, betas.shape[-1])
    if betas.ndim == 2:
        if np.ptp(betas, axis=0).max() > 1e-6:
            raise ValueError('betas vary over the frames')
        betas = betas[0]
    v_shaped = m['v_template'] + m['shapedirs'] @ betas
    J = m['J_regressor'] @ v_shaped
    R = rodrigues(poses.reshape(len(poses), 24, 3))
    parents = m['parents']
    world = np.zeros((len(poses), 24, 4, 4))            # each joint's world transform
    world[:, :, 3, 3] = 1
    world[:, 0, :3, :3], world[:, 0, :3, 3] = R[:, 0], J[0]
    for j in range(1, 24):
        p = parents[j]
        world[:, j, :3, :3] = world[:, p, :3, :3] @ R[:, j]
        world[:, j, :3, 3] = world[:, p, :3, :3] @ (J[j] - J[p]) + world[:, p, :3, 3]
    joints = world[:, :, :3, 3] + trans[:, None]
    idx = np.asarray(vertex_idx, int)
    if not len(idx):
        return joints, np.zeros((len(poses), 0, 3))
    pose_feature = (R[:, 1:] - np.eye(3)).reshape(len(poses), -1)
    v_posed = v_shaped[idx] + np.einsum('vck,fk->fvc', m['posedirs'][idx], pose_feature)
    A = world.copy()
    A[:, :, :3, 3] -= np.einsum('fjab,jb->fja', world[:, :, :3, :3], J)
    T = np.einsum('vj,fjab->fvab', m['weights'][idx], A)
    verts = np.einsum('fvab,fvb->fva', T[..., :3, :3], v_posed) + T[..., :3, 3] + trans[:, None]
    return joints, verts


# SMPL vertices: top of the head, suprasternal notch (deepest point of the front midline between neck and
# chest in the template), heels and toe tips (left, right).
SMPL_V_VERT, SMPL_V_SUPR, SMPL_V_HEEL, SMPL_V_TTIP = 411, 3169, (3387, 6786), (3216, 6618)
# The trunk axis, from the top down: neck, spine3, spine2, spine1, pelvis joints, then the hip midpoint.
SMPL_TRUNK_AXIS = ('neck', 'spine3', 'spine2', 'spine1', 'pelvis')


def trunk_axis(joints):
    """The trunk axis polyline (..., 6, 3) from the SMPL joints (..., 24, 3)."""
    j = [joints[..., SMPL_J[n], :] for n in SMPL_TRUNK_AXIS]
    return np.stack(j + [(joints[..., SMPL_J['L_hip'], :] + joints[..., SMPL_J['R_hip'], :]) / 2], -2)


def on_axis(axis, s):
    """(bone, t) of the point at arc length s (from the top) along the rest trunk axis (6, 3)."""
    lengths = np.linalg.norm(np.diff(axis, axis=0), axis=1)
    cum = np.r_[0, np.cumsum(lengths)]
    b = int(np.clip(np.searchsorted(cum, s) - 1, 0, len(lengths) - 1))
    return b, (s - cum[b]) / lengths[b]


def centre_of_mass(smpl_params, model_dir):
    """The whole-body centre of mass (F, 3) for smpl_params (smpl_forward(); gender male or female), by de
    Leva's segmental method on the SMPL joints and a few vertices. Landmarks: the joint centres for SJC, EJC,
    WJC, HJC, KJC, AJC; MET3 = the SMPL hand joint; MIDG = the SMPL head joint; MIDH = the hip joints'
    midpoint; VERT, HEEL, TTIP = vertices; SUPR = the notch vertex taken at its height on the trunk axis (de
    Leva's CM positions are along the segments' longitudinal axes); XYPH, OMPH on that axis at de Leva's
    trunk length proportions from SUPR to MIDH. The trunk landmarks are fixed points of the axis bones,
    placed in the rest pose of the subject's shape."""
    gender, betas = smpl_params['gender'], np.asarray(smpl_params['betas'], float)
    m = smpl_model(gender, model_dir, betas.shape[-1])        # the same cache entry as smpl_forward()
    v_shaped = m['v_template'] + m['shapedirs'] @ (betas[0] if betas.ndim == 2 else betas)
    rest_axis = trunk_axis(m['J_regressor'] @ v_shaped)
    # SUPR: the axis point at the notch's height (y up in the rest pose)
    y, notch = rest_axis[:, 1], v_shaped[SMPL_V_SUPR, 1]
    b = int(np.searchsorted(-y, -notch) - 1)
    t = (y[b] - notch) / (y[b] - y[b + 1])
    lengths = np.linalg.norm(np.diff(rest_axis, axis=0), axis=1)
    s_supr = lengths[:b].sum() + t * lengths[b]
    span = lengths.sum() - s_supr
    up, mid, low = deleva.DE_LEVA_TRUNK_MM[gender]
    stations = {'SUPR': s_supr, 'XYPH': s_supr + span * up / (up + mid + low),
                'OMPH': s_supr + span * (up + mid) / (up + mid + low)}
    on_trunk = {k: on_axis(rest_axis, s) for k, s in stations.items()}

    joints, verts = smpl_forward(smpl_params, model_dir, (SMPL_V_VERT,) + SMPL_V_HEEL + SMPL_V_TTIP)
    axis = trunk_axis(joints)
    vert = dict(zip(('VERT', 'HEEL_L', 'HEEL_R', 'TTIP_L', 'TTIP_R'), np.moveaxis(verts, 1, 0)))
    joint = {'SJC': 'shoulder', 'EJC': 'elbow', 'WJC': 'wrist', 'MET3': 'hand', 'HJC': 'hip', 'KJC': 'knee',
             'AJC': 'ankle'}

    def at(name, side):
        if name in on_trunk:
            b, t = on_trunk[name]
            return axis[:, b] + t * (axis[:, b + 1] - axis[:, b])
        if name in joint:
            return joints[:, SMPL_J[f'{side}_{joint[name]}']]
        if name == 'MIDG':
            return joints[:, SMPL_J['head']]
        if name == 'MIDH':
            return axis[:, -1]
        return vert[name if name == 'VERT' else f'{name}_{side}']

    k = {'female': 2, 'male': 3}[gender]
    total, weight = 0.0, 0.0
    for segment, row in deleva.DE_LEVA.items():
        mass, cm = row[k]
        for side in (('L', 'R') if segment in deleva.DE_LEVA_BILATERAL else ('L',)):
            origin, other = at(row[0], side), at(row[1], side)
            total = total + mass * (origin + cm * (other - origin))
            weight += mass
    return total / weight
