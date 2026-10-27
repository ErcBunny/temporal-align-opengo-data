"""The PRISM files: finding the takes and reading one."""

import os
import pickle
import warnings

import numpy as np
from scipy.signal import butter, filtfilt

from . import settings as S


def iter_take_paths(data_dir, subject=None, take=None):
    """(subject, take, pickle path) of the takes under ``data_dir``, sorted; only ``subject`` /
    ``take`` if given."""
    for subj in sorted(os.listdir(data_dir)):
        if subject is not None and subj != subject:
            continue
        subj_dir = data_dir / subj
        if not subj_dir.is_dir():
            continue
        for fname in sorted(os.listdir(subj_dir)):
            if not fname.endswith('.pkl'):
                continue
            t = fname[:-len('.pkl')]
            if take is not None and t != take:
                continue
            yield subj, t, subj_dir / fname


def check_fps(data):
    """The frame rate the OMC derivatives were computed with, from the data: PRISM's imu_gt velocity is
    the central difference of the OMC_LP_HZ-filtered position times fps, so regressing the released
    velocity on that difference gives the fps (pelvis). Raises if it is off the fps in info by more
    than FPS_TOLERANCE (relative): the OMC acc would be on another time scale than the frames. The
    insole and Xsens streams carry no time column to check."""
    fps = data['info']['data_info']['fps']
    gt = data['imu_gt']['Pelvis']
    b, a = butter(S.OMC_LP_ORDER, S.OMC_LP_HZ / (fps / 2))
    pos = filtfilt(b, a, gt['pos_world'].astype(np.float64), axis=0)
    dpos, vel = (pos[2:] - pos[:-2]) / 2, gt['vel_world'][1:-1].astype(np.float64)
    est = float((vel * dpos).sum() / (dpos * dpos).sum())
    if abs(est / fps - 1) > S.FPS_TOLERANCE:
        raise ValueError(f'fps in info is {fps:g}, but the OMC velocity was computed with {est:.3f} fps')
    return est


def load_take(path):
    """One take's data. PRISM pickles reference numpy.core (NumPy 1.x); NumPy 2.x warns on load but
    reads them fine."""
    with open(path, 'rb') as f, warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='numpy.core.numeric is deprecated',
                                category=DeprecationWarning)
        return pickle.load(f)
