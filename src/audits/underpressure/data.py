"""The UnderPressure files: finding the takes and reading one."""

import csv
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .settings import INSOLE_FRAMERATES


def take_files(data_dir, subj, take):
    """The insole text export, sync points and MVNX of one take."""
    insoles = data_dir / f'{subj}-insoles' / subj
    return dict(txt=insoles / 'moticon.txt' / f'{take}.txt', sync=insoles / 'sync.csv' / f'{take}.csv',
                mvnx=data_dir / f'{subj}-mocap-mvnx' / subj / 'xsens.mvnx' / f'{take}.mvnx')


def subjects_in(data_dir):
    """The subjects with an insole directory, in their numeric order (S1, S2, ..., S10)."""
    subs = [p.name[:-len('-insoles')] for p in data_dir.glob('*-insoles') if p.is_dir()]
    return sorted(subs, key=lambda s: int(re.sub(r'\D', '', s) or 0))


def iter_takes(data_dir, subject=None, take=None):
    """(subject, take) of the takes with all three files, sorted; only ``subject`` / ``take`` if given."""
    for subj in subjects_in(data_dir):
        if subject is not None and subj != subject:
            continue
        txt_dir = data_dir / f'{subj}-insoles' / subj / 'moticon.txt'
        for path in sorted(txt_dir.glob('*.txt')):
            t = path.stem
            if take is not None and t != take:
                continue
            if all(p.exists() for p in take_files(data_dir, subj, t).values()):
                yield subj, t


def incomplete_takes(data_dir):
    """'subject/take: missing ...' of the takes some file is missing for (in any of the three folders)."""
    out = []
    for subj in subjects_in(data_dir):
        f = take_files(data_dir, subj, 'x')
        stems = {kind: {p.stem for p in f[kind].parent.glob('*' + f[kind].suffix)} for kind in f}
        for t in sorted(set.union(*stems.values())):
            missing = [kind for kind in f if t not in stems[kind]]
            if missing:
                out.append(f'{subj}/{t}: no {", ".join(missing)}')
    return out


def read_subjects(path):
    """subjects.csv: per subject id its row (all values as strings)."""
    with open(path, newline='') as f:
        return {row['Id']: row for row in csv.DictReader(f)}


def read_sync(path):
    """sync.csv: per stream (mocap, left_insole, right_insole) its (start, stop) frame, as parsing.SyncCSV."""
    with open(path, newline='') as f:
        return {row['obj']: (int(row['start']), int(row['stop'])) for row in csv.DictReader(f)}


def fill_missing(x):
    """parsing.MoticonTXT._fill_missing_values for one column: NaN rows filled by linear interpolation
    between the valid neighbours, the ends held at the first / last valid value."""
    ok = np.isfinite(x)
    if ok.all():
        return x
    i = np.arange(len(x))
    return np.interp(i, i[ok], x[ok])


def read_insole(path, with_frame=False):
    """The Moticon text export on its repaired time axis: the frame rate the mean time step snapped to
    INSOLE_FRAMERATES, as the official parser; each row put on that grid by its time stamp, so the rows
    missing from the file (the time jumping by more than one step) come back as empty frames; the empty
    cells, those frames included, filled by linear interpolation (fill_missing()). Returns per side
    (left, right) the acc (n, 3) in g, the gyro (n, 3) in deg/s, the total force (n,) in N and which frames
    had empty force cells (filled) and which held all six original IMU components (imu_data);
    the frame rate; the frame of each row of the file (row_of: to take the authors' sync rows to the
    frames); which frames are rows of the file (data: the others only keep the axis continuous); and the
    gaps as (row of the file after it, its frame, frames put back). With ``with_frame`` also returns the
    parsed export table, so callers needing its native columns do not read the file twice."""
    with open(path, encoding='utf-8') as f:
        header = next(line for line in f if line.startswith('# time'))[2:].rstrip('\r\n').split('\t')
    df = pd.read_csv(path, sep='\t', comment='#', header=None, names=header + ['_trailing'], index_col=False,
                     skip_blank_lines=True)
    time = df['time'].to_numpy(np.float64)
    step = float(np.diff(time).mean())
    fps = min(INSOLE_FRAMERATES, key=lambda fr: abs(1 / step - fr))
    row_of = np.round((time - time[0]) * fps).astype(int)
    steps = np.diff(row_of)
    if (steps < 1).any():
        raise ValueError(f'{path}: time stamps not increasing by at least one {1000 / fps:g} ms step')
    n = int(row_of[-1]) + 1
    data = np.zeros(n, bool)
    data[row_of] = True
    gaps = [(int(r) + 1, int(row_of[r + 1]), int(steps[r]) - 1) for r in np.flatnonzero(steps > 1)]
    out = dict(fps=fps, row_of=row_of, data=data, gaps=gaps)
    def column(names):
        x = np.full((n, len(names)), np.nan)
        x[row_of] = df[names].to_numpy(np.float64)
        return np.column_stack([fill_missing(c) for c in x.T]), np.isfinite(x).all(axis=1)

    for side in ('left', 'right'):
        force = np.full(n, np.nan)
        force[row_of] = df[f'{side} total force[N]'].to_numpy(np.float64)
        acc, acc_ok = column([f'{side} acceleration {c}[g]' for c in 'XYZ'])
        gyr, gyr_ok = column([f'{side} angular {c}[dps]' for c in 'XYZ'])
        out[side] = dict(acc=acc, gyr=gyr, imu_data=acc_ok & gyr_ok, acc_data=acc_ok, gyr_data=gyr_ok,
                         force=fill_missing(force), filled=~np.isfinite(force))
    return (out, df) if with_frame else out


MVNX_FRAME = re.compile(r'<frame time="(\d+)" index="(\d*)" type="([^"]+)">\s*<orientation>([^<]*)</orientation>'
                        r'\s*<position>([^<]*)</position>')


def read_mvnx(path):
    """The MVNX: frame rate, segment labels, per normal frame the orientations (n, 23, 4; w, x, y, z)
    and origins (n, 23, 3; m, z up), and per (segment, point) its body-frame offset (pos_b, m). Frame 0
    is the first normal frame; the official parser (parsing.MVNX) drops the three frames before it
    (identity, tpose, tpose-isb), which is checked."""
    text = Path(path).read_text(encoding='utf-8')
    fps = float(re.search(r'<subject [^>]*frameRate="([\d.]+)"', text).group(1))
    frames = MVNX_FRAME.findall(text)
    head = [f[2] for f in frames[:3]]
    normal = frames[3:]
    if head != ['identity', 'tpose', 'tpose-isb'] or any(f[2] != 'normal' for f in normal):
        raise ValueError(f'{path}: unexpected frame types {head} + {sorted({f[2] for f in normal})}')
    index = np.array([int(f[1]) for f in normal])
    if not np.array_equal(index, np.arange(len(normal))):
        raise ValueError(f'{path}: the normal frames are not numbered 0, 1, 2, ...')
    segments = re.findall(r'<segment label="([^"]+)" id="\d+">', text)
    # numbers parsed in C (np.fromstring with a separator), not as a list of Python strings
    numbers = lambda s: np.fromstring(s, dtype=np.float64, sep=' ')
    q = numbers(' '.join(f[3] for f in normal)).reshape(len(normal), len(segments), 4)
    pos = numbers(' '.join(f[4] for f in normal)).reshape(len(normal), len(segments), 3)
    points = {}
    for seg, body in re.findall(r'<segment label="([^"]+)" id="\d+">(.*?)</segment>', text, re.S):
        for label, v in re.findall(r'<point label="([^"]+)">\s*<pos_b>([^<]*)</pos_b>', body):
            points[(seg, label)] = numbers(v)
    return dict(fps=fps, segments=segments, q=q, pos=pos, points=points)
