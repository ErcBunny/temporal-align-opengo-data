"""The KEDL files (Processed_data/Subj<nn>/): finding the takes and reading one: the insole text file (each foot on its
own clock), the QTM export (markers and the treadmill's belts), the Xsens MVNX (the sensors' orientations) and the
authors' synchronization (BioMechPro's Datastr)."""

import re
from pathlib import Path

import numpy as np
import scipy.io as sio

from . import settings as S
from .settings import INSOLE_FPS, INSOLE_SIDE_ID, NO_DELTA_TRIALS, OMC_FPS, TRIALS, XSENS_FPS


def take_files(data_dir, subj, trial):
    """A take's files. The insole file from Processed_data, else from Raw_data (its sibling; Subj05 has no
    Processed_data/Insole, Raw_data lacks three that Processed_data has; the others are byte-identical)."""
    root = Path(data_dir) / subj
    insole = root / 'Insole' / f'{trial}.txt'
    if not insole.exists():
        insole = next((p for p in sorted((Path(data_dir).parent / 'Raw_data' / subj).glob(f'Insole*/{trial}.txt'))),
                      insole)
    mvnx = root / 'Xsens' / f'{trial}.mvnx'
    if not mvnx.exists():                    # Subj05: mvc.mvnx
        mvnx = next((p for p in (root / 'Xsens').glob('*.mvnx') if p.name.lower() == mvnx.name.lower()), mvnx)
    return dict(insole=insole, qtm=root / 'Qualisys' / f'{trial}.mat', mvnx=mvnx, authors=root / f'{subj}_{trial}.mat')


def needed(trial):
    """The files a take needs: the insoles and the QTM export, and the authors' Datastr for a trial they synchronized
    (the Xsens MVNX is optional)."""
    return ('insole', 'qtm') if trial in NO_DELTA_TRIALS else ('insole', 'qtm', 'authors')


def iter_takes(data_dir, subject=None, trial=None, trials=TRIALS + NO_DELTA_TRIALS):
    """(subject, trial) of the takes (of ``trials``) with the files they need (needed()), in subject and trial
    order."""
    for p in sorted(Path(data_dir).glob('Subj*')):
        if subject is not None and p.name != subject:
            continue
        for t in trials:
            if trial is not None and t != trial:
                continue
            files = take_files(data_dir, p.name, t)
            if all(files[k].exists() for k in needed(t)):
                yield p.name, t


def incomplete_takes(data_dir):
    """'subject/trial: no ...' of the takes some needed file is missing for."""
    out = []
    for p in sorted(Path(data_dir).glob('Subj*')):
        for t in TRIALS + NO_DELTA_TRIALS:
            files = take_files(data_dir, p.name, t)
            missing = [k for k in needed(t) if not files[k].exists()]
            if missing:
                out.append(f'{p.name}/{t}: no {", ".join(missing)}')
    return out


def clipped(v, ceiling):
    """Per sample whether any axis of ``v`` (samples, axes) is within 0.5% of the sensor's ``ceiling``."""
    return (np.abs(v) >= 0.995 * ceiling).any(axis=1)


def widen(bad, fps):
    """``bad`` widened by CLIP_MARGIN_S either side."""
    m = int(round(S.CLIP_MARGIN_S * fps))
    return np.convolve(bad.astype(float), np.ones(2 * m + 1), 'same') > 0


def read_insole(path):
    """The insole text file (Moticon's per-sample stream; both feet in one file, a row per sample of one foot, its side
    in the second column, its own time stamp in ms in the first): per foot its samples on an even 100 Hz grid of its own
    clock from its first sample (frame k at its first time stamp + 10 k ms; each frame the sample nearest it within half
    a frame, none in a gap), as BioMechPro resamples it (S7_zpbutterInsole: Matlab's resample() on the time column from
    its first sample). Per side (L, R): acc (frames, 3; g), gyr (deg/s), force (N), ``data`` (the frames holding a
    sample and not within CLIP_MARGIN_S of a clipped acc, +/-16 g), the first time stamp (ms, its own clock) and the
    mean step (ms)."""
    a = np.loadtxt(path, skiprows=1)
    out = {}
    for foot, side_id in INSOLE_SIDE_ID.items():
        r = a[a[:, 1] == side_id]
        t = r[:, 0] - r[0, 0]
        if not (np.diff(t) > 0).all():
            raise ValueError(f'{path}: the {foot} time stamps do not increase')
        n = int(np.floor(t[-1] / (1000 / INSOLE_FPS))) + 1
        T = np.arange(n) * (1000 / INSOLE_FPS)
        j = np.clip(np.searchsorted(t, T), 1, len(t) - 1)
        j = np.where(np.abs(t[j - 1] - T) < np.abs(t[j] - T), j - 1, j)
        held = np.abs(t[j] - T) <= 500 / INSOLE_FPS
        acc, gyr, force = r[j, 18:21], r[j, 21:24], r[j, 24]
        bad = widen(clipped(r[:, 18:21], 16.0), INSOLE_FPS)[j]
        out[foot] = dict(acc=acc, gyr=gyr, force=force, data=held & ~bad, t0_ms=float(r[0, 0]),
                         step_ms=float(t[-1] / (len(t) - 1)), held=held)
    return out


def read_qtm(path):
    """The QTM export: markers {label: (frames, 3) m, NaN where missing; y up}, the frame count (the frame rate
    checked: 128 Hz), per belt (L, R) its vertical force (N, 2048 Hz: Force[2] of 'Force-plate Left' / 'Right') and the
    floor's height (m: the mean height of the belts' corners, ForcePlateLocation)."""
    m = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    m = m[next(k for k in m if not k.startswith('__'))]
    if abs(float(m.FrameRate) - OMC_FPS) > 1e-9:
        raise ValueError(f'{path}: frame rate {m.FrameRate}, not {OMC_FPS:g}')
    lab = m.Trajectories.Labeled
    markers = {str(k): lab.Data[i, :3].T / 1000 for i, k in enumerate(lab.Labels)}
    belts = {}
    for f in np.atleast_1d(m.Force):
        side = 'L' if 'Left' in f.ForcePlateName else 'R'
        belts[side] = dict(fz=np.asarray(f.Force[2], float), fps=float(f.Frequency))
    floor = float(np.mean([np.asarray(f.ForcePlateLocation)[:, 1] for f in np.atleast_1d(m.Force)])) / 1000
    return dict(markers=markers, frames=int(m.Frames), belts=belts, floor=floor)


MVNX_FRAME = re.compile(r'<frame time="\d+" index="(\d+)" type="normal"[^>]*>.*?'
                        r'<sensorOrientation>([^<]*)</sensorOrientation>', re.S)


def read_mvnx(path):
    """The MVNX: its sensors (labels) and per normal frame (240 Hz; checked numbered 0, 1, ...) each sensor's
    orientation (frames, sensors, 4; w, x, y, z)."""
    text = Path(path).read_text(encoding='utf-8')
    fps = float(re.search(r'<subject [^>]*frameRate="([\d.]+)"', text).group(1))
    if abs(fps - XSENS_FPS) > 1e-9:
        raise ValueError(f'{path}: frame rate {fps}, not {XSENS_FPS:g}')
    sensors = re.findall(r'<sensor label="([^"]+)"/>', text)
    frames = MVNX_FRAME.findall(text)
    index = np.array([int(f[0]) for f in frames])
    if not np.array_equal(index, np.arange(len(frames))):
        raise ValueError(f'{path}: the normal frames are not numbered 0, 1, 2, ...')
    q = np.fromstring(' '.join(f[1] for f in frames), dtype=np.float64, sep=' ').reshape(len(frames), len(sensors), 4)
    return dict(sensors=sensors, q=q)


def read_authors(path):
    """The authors' synchronization (BioMechPro's S12_Sychronize, Datastr.Resample.Sych.DeltaT): Motion (s; Xsens
    against the OMC, by joint angles), Force (s; both insoles against the treadmill, by the vertical force), the
    subject's mass (kg), shoe size (EU), height (m) and sex ('female' / 'male')."""
    d = sio.loadmat(path, squeeze_me=True, struct_as_record=False, variable_names=['Datastr'])['Datastr']
    dt = d.Resample.Sych.DeltaT
    return dict(motion_s=float(dt.Motion), force_s=float(dt.Force), mass_kg=float(d.Info.subjMass),
                shoe_eu=float(d.Info.subjShoesize), height_m=float(d.Info.subjHeight),
                sex={'M': 'male', 'F': 'female'}[str(d.Info.subjGender).strip().upper()[:1]])
