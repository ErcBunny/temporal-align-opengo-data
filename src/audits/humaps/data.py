"""The HUMAPS-4D files: finding the takes and reading one."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from scipy.spatial.transform import Rotation, Slerp

from audit_core import fitting, sigproc

from . import settings as S
from .settings import FEET, FOOT_COLUMNS, FOOT_SIDES, JOINT_NAMES, OMC_FPS


def grid_fps(times, path, column):
    """The frame rate of a uniform time column (the Delsys ACC_GYRO TIME): 1 / its median step. Raises if
    any step is off the median by more than omc.grid_tolerance_s (a dropped sample shows as a doubled
    step: the audit's whole-frame model assumes the grid)."""
    dt = np.diff(times)
    if len(dt) < 2:
        raise ValueError(f'{path}: the {column} column is too short')
    med = float(np.median(dt))
    dev = float(np.abs(dt - med).max())
    if dev > S.GRID_TOL_S:
        raise ValueError(f'{path}: the {column} column is not a uniform grid (median step {med * 1000:.4f} ms, '
                         f'max deviation {dev * 1000:.3f} ms > {S.GRID_TOL_S * 1000:g} ms)')
    return 1.0 / med


def load_skeleton(path):
    """The QTM skeleton: the frame time (s, frame 0 = the first row), the 24 joint positions (m) and
    ``lost`` (frames x joints): where QTM lost a joint, written as exactly (0, 0, 0), or a glitch moved
    it: off its path for at most OMC_GLITCH_FRAMES frames (more than OMC_GLITCH_M from the median of the
    2 * OMC_GLITCH_FRAMES + 1 frames around it: a jump out and back, which no smooth motion makes), or a
    jump of more than OMC_JUMP_M from one frame to the next (both frames; faster than any joint moves,
    e.g. a solution snapping back to the joint). The lost positions are interpolated linearly per joint
    (for the filters' sake: a jump swamps the differentiated acc). ``foot_rot``: per side (Left / Right) the
    foot's orientation (scipy Rotation, body to world; the global quaternions *Foot_QX..QW, scalar last),
    slerped across the frames the foot joint is lost (held at the ends). ``gaps``: the runs of frames with any
    joint lost, as (first frame, how many, the joints, 'zero' or 'glitch'). Checks that Frame is
    consecutive from 1 and Time is (Frame - 1) / 120."""
    df = pd.read_csv(path, sep='\t')
    df.columns = [c.strip() for c in df.columns]
    if df.columns[0] == '' or df.columns[0].startswith('Unnamed'):
        df = df.drop(columns=df.columns[0])
    missing = [c for c in JOINT_NAMES if f'{c}_X' not in df.columns]
    if missing:
        raise ValueError(f'{path}: missing joints {missing}')
    frame = df['Frame'].to_numpy(np.int64)
    if len(frame) < 2 or frame[0] != 1 or not (np.diff(frame) == 1).all():
        raise ValueError(f'{path}: Frame is not consecutive from 1')
    t = (frame - 1) / OMC_FPS
    if np.abs(df['Time'].to_numpy(float) - t).max() > 1e-4:
        raise ValueError(f'{path}: Time is not (Frame - 1) / {OMC_FPS:g}')
    pos = np.stack([df[[f'{name}_{ax}' for ax in 'XYZ']].to_numpy(np.float64) for name in JOINT_NAMES], axis=1) / 1000.0
    n, flat = len(pos), lambda x: x.reshape(len(x), -1)
    zero = (pos == 0).all(axis=2)
    if zero.any(axis=1).sum() > n / 2:
        raise ValueError(f'{path}: QTM lost the skeleton in {zero.any(axis=1).sum()} of {n} frames')
    filled = np.where(zero[..., None], np.nan, pos)
    filled = sigproc.bridge_gaps(flat(filled)).reshape(pos.shape)
    path_ = median_filter(flat(filled), size=(2 * S.OMC_GLITCH_FRAMES + 1, 1), mode='nearest').reshape(pos.shape)
    glitch = np.linalg.norm(filled - path_, axis=2) > S.OMC_GLITCH_M
    jump = np.linalg.norm(np.diff(filled, axis=0), axis=2) > S.OMC_JUMP_M
    glitch[:-1] |= jump
    glitch[1:] |= jump
    lost = zero | glitch
    pos = sigproc.bridge_gaps(flat(np.where(lost[..., None], np.nan, pos))).reshape(pos.shape)
    joints = {name: pos[:, k] for k, name in enumerate(JOINT_NAMES)}
    foot_rot = {}
    for side in FOOT_SIDES.values():
        ok = ~lost[:, JOINT_NAMES.index(f'{side}Foot')]
        q = df[[f'{side}Foot_Q{ax}' for ax in 'XYZW']].to_numpy(np.float64)
        foot_rot[side] = Slerp(t[ok], Rotation.from_quat(q[ok]))(np.clip(t, t[ok][0], t[ok][-1]))
    gaps = [(a, k, [JOINT_NAMES[j] for j in np.flatnonzero(lost[a:a + k].any(axis=0))],
             'zero' if zero[a:a + k].any() else 'glitch') for a, k in sigproc.runs(lost.any(axis=1))]
    return dict(t=t, joints=joints, foot_rot=foot_rot, lost=lost, gaps=gaps)


def load_imu(path, sites):
    """The Delsys IMU export: the ACC_GYRO TIME column (s; TIME[0] + frame * 6.75 ms) and per site the
    acc (g, includes gravity) and orientation-only gyro (deg/s) of configured sites."""
    wanted = {'ACC_GYRO TIME'} | {f'{s} ACC {ax} (G)' for s in sites for ax in 'XYZ'} | {
        f'{s} GYRO {ax} (deg/s)' for s in sites for ax in 'XYZ'}
    df = pd.read_csv(path, sep=';', usecols=lambda c: c.strip() in wanted)
    df.columns = [c.strip() for c in df.columns]
    time = df['ACC_GYRO TIME'].to_numpy(np.float64)
    fps = grid_fps(time, path, 'ACC_GYRO TIME')
    acc = {s: df[[f'{s} ACC {ax} (G)' for ax in 'XYZ']].to_numpy(np.float64) for s in sites}
    gyr = {s: df[[f'{s} GYRO {ax} (deg/s)' for ax in 'XYZ']].to_numpy(np.float64) for s in sites}
    return dict(time=time, fps=fps, acc=acc, gyr=gyr)


def load_insoles(path):
    """The Moticon insole export: its Time column (s) on a uniform 10 ms grid except that some takes
    drop a sample (the step jumps by more than one grid step), and per foot the acc (g, includes gravity), the gyro
    (deg/s) and the total force (N). The rows are placed on the grid (frame = round((Time - Time[0]) * fps)); the
    frames no row lands on have NaN and ``data`` False, so every fit and metric leaves them out (they
    are interpolated for the filters' and the drawing's sake, never counted)."""
    df = pd.read_csv(path, sep=';')
    time = df['Time'].to_numpy(np.float64)
    fps = 1.0 / float(np.median(np.diff(time)))
    frame = np.rint((time - time[0]) * fps).astype(np.int64)
    if len(frame) < 2 or not (np.diff(frame) > 0).all():
        raise ValueError(f'{path}: the Time column is not increasing')
    if np.abs(time - (time[0] + frame / fps)).max() > S.GRID_TOL_S:
        raise ValueError(f'{path}: the Time column is not on a uniform {1e3 / fps:g} ms grid')
    n = int(frame[-1]) + 1
    data = np.zeros(n, bool)
    data[frame] = True
    gaps = [(int(frame[i - 1]) + 1, int(frame[i] - frame[i - 1] - 1))
            for i in range(1, len(frame)) if frame[i] > frame[i - 1] + 1]

    def place(x):
        out = np.full((n,) + x.shape[1:], np.nan)
        out[frame] = x
        return out

    feet = {}
    for foot, column in FOOT_COLUMNS.items():
        feet[foot] = dict(acc=place(df[[f'{column} acceleration {ax}[g]' for ax in 'XYZ']].to_numpy(np.float64)),
                          gyr=place(df[[f'{column} angular {ax}[dps]' for ax in 'XYZ']].to_numpy(np.float64)),
                          force=place(df[f'{column} total force[N]'].to_numpy(np.float64)))
    return dict(time=np.arange(n) / fps, time0=float(time[0]), fps=fps, feet=feet, data=data, gaps=gaps)


def load_measures(path):
    """The subject's weight (kg), height (m) and gender (male / female, for the de Leva parameters)."""
    m = pd.read_csv(path, sep=';').iloc[0]
    gender = str(m['Gender']).strip().lower()
    if gender not in ('male', 'female'):
        raise ValueError(f'{path}: Gender {m["Gender"]!r} is not Male or Female')
    weight, height = float(m['Weight']), float(m['Height'])
    if not 20 < weight < 200:
        raise ValueError(f'{path}: Weight {weight} not in kg')
    if not 1.2 < height < 2.5:
        raise ValueError(f'{path}: Height {height} not in m')
    return dict(weight_kg=weight, height_m=height, gender=gender)


def load_take(files):
    """One take: the skeleton, the IMU sites in IMU_SITES, the insoles, the measures; the frame rates
    derived from the time columns (the insole 100.0, the IMU 148.148..., the OMC 120.0)."""
    insoles = load_insoles(files['insoles'])
    imu = load_imu(files['imu'], S.IMU_SITES)
    skeleton = load_skeleton(files['skeleton'])
    return dict(skeleton=skeleton, imu=imu, insoles=insoles, measures=load_measures(files['measures']),
                fps=dict(insole=insoles['fps'], imu=imu['fps'], omc=OMC_FPS),
                time0=dict(insole=insoles['time0'], imu=float(imu['time'][0]), omc=0.0))


def iter_takes(data_dir, subject=None, take=None):
    """(subject, take, file paths) of the takes under ``data_dir``, sorted; only ``subject`` / ``take``
    if given. A take needs the insole, IMU and skeleton files and the subject's measures."""
    data_dir = Path(data_dir)
    for seq_dir in sorted((data_dir / 'Pressure').glob('S*/Sequence_*')):
        subj, t = seq_dir.parent.name, seq_dir.name
        if subject is not None and subj != subject:
            continue
        if take is not None and t != take:
            continue
        files = dict(insoles=seq_dir / 'insoles.csv',
                     imu=data_dir / 'IMU' / subj / t / 'imu.csv',
                     skeleton=data_dir / 'Motion_Capture/Skeleton' / subj / t / 'skeleton.csv',
                     measures=data_dir / 'Measures' / subj / 'measures.txt')
        if all(p.is_file() for p in files.values()):
            yield subj, t, files


SENSOR_FILES = {'insoles': 'insoles.csv', 'imu': 'imu.csv', 'skeleton': 'skeleton.csv'}


def duplicate_files(takes):
    """The groups of byte-identical sensor files across the takes (a release error: the file belongs to
    one recording, the others have it in place of their own), as (kind, ['subj/take', ...]); kind is a
    key of SENSOR_FILES. Only files of equal size are hashed."""
    groups = []
    for kind in SENSOR_FILES:
        by_size = {}
        for subj, t, files in takes:
            by_size.setdefault(files[kind].stat().st_size, []).append((f'{subj}/{t}', files[kind]))
        for group in by_size.values():
            by_hash = {}
            for name, path in group if len(group) > 1 else ():
                by_hash.setdefault(hashlib.md5(path.read_bytes()).hexdigest(), []).append(name)
            groups += [(kind, names) for names in by_hash.values() if len(names) > 1]
    return groups


def file_results(kind):
    """The results that rest on a sensor file (a SENSOR_FILES key): its pairs, and 'Newton' (the force sum
    against the OMC references)."""
    return {'insoles': FEET + ['Newton'], 'imu': list(S.IMU_SITES), 'skeleton': fitting.pairs() + ['Newton']}[kind]


def withhold_duplicates(results, groups):
    """Sets each result's summary['withheld'], {pair or 'Newton': reason}: of the takes sharing a file
    (duplicate_files()), the one whose pairs on it fit its own skeleton best (median corrected NCC, at
    least quality.min_ncc) owns the file; the other takes' results on it compare another recording with
    their own and are withheld. With no such take among those run, all of them are withheld."""
    from audit_core.reporting import decision
    by_name = {name: summary for _, name, summary in results}
    for summary in by_name.values():
        summary['withheld'] = {}
    for kind, names in groups:
        fit = lambda name: float(np.median([decision(by_name[name][p])[1] for p in file_results(kind) if p != 'Newton']))
        done = [name for name in names if name in by_name]
        owner = max(done, key=fit) if done else None
        if owner is not None and not fit(owner) >= S.QUALITY_MIN_NCC:
            owner = None
        for name in done:
            if name == owner:
                continue
            reason = (f"{SENSOR_FILES[kind]} is a copy of {owner}'s (it fits that take's skeleton, not this one's)"
                      if owner else f"{SENSOR_FILES[kind]} is identical to "
                      f"{', '.join(n for n in names if n != name)}'s and does not fit this take's skeleton")
            for p in file_results(kind):
                by_name[name]['withheld'].setdefault(p, reason)
