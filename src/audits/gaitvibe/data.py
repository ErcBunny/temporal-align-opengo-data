"""The GaitVibe Stage 2 OpenGo insole text sessions (Dong, Rose & Noh 2026): reading one and its timing.

A session is one condition's text export of one participant: `Stage 2_ Kinematic and Kinetic Gait Analysis/P<k>/
Pressure Insole/<condition>.txt` (74 exports, 19 participants). The export is an OpenGo text export like
ImbalanSense's: OpenGo puts both insoles on one 10 ms timeline by their own absolute time stamps; a row where a foot
has no data has that foot's columns empty, and some files omit whole time rows (16 files, 196 rows in all).

read() places each foot's six channels (settings.CHANNELS) on the 10 ms grid of the time column (a frame the file
misses is NaN), trims to the span both feet have data, bridges gaps up to max_gap frames and fills the longer ones for
the arrays' sake, marking them in `bad` (kept out of every score window). From each foot's first and last frame:
start_off = right start - left start, span_diff = right span - left span, end_off = start_off + span_diff (ms), and
the timing class (TIMING, at 40 ms). If OpenGo's placement were wrong and the feet's first samples were simultaneous
(head), the residual shift would be +start_off; if their last ones (tail), +end_off.

info['file'] is the export's path relative to the dataset root (reconstruct.py and the pages locate the file with it);
info['t0_s'] is the trimmed first frame's time on the export's timeline (s), info['trim_frame'] the frame the trimmed
arrays start at."""

from pathlib import Path

import numpy as np
import pandas as pd

from audits.imbalansense.corpus import TXT_SIDE, bridge, txt_columns
from audits.imbalansense.data import TIMING, timing_class

# The dataset's Stage 2 directory, under paths.gaitvibe.
STAGE2 = 'Stage 2_ Kinematic and Kinetic Gait Analysis'
FEET = ('L_Foot', 'R_Foot')
# The condition ids (the file stem, spaces -> '_'), in the order the sessions are listed and scored.
CONDITIONS = ['walk', 'toe_walk', 'flex_knee', 'foot_drag', 'flex_knee_1', 'flex_knee_2']
# The exports' grid (ms): their time column is a 10 ms grid (a missing row is a missing time point).
GRID_MS = 10
FRAMES_PER_S = 1000 / GRID_MS


def condition_of(path):
    """The condition id of an export: its file stem, spaces to underscores ('toe walk' -> 'toe_walk')."""
    return path.stem.replace(' ', '_')


def subject_of(path):
    """The participant id of an export (its directory, e.g. 'P3')."""
    return path.parent.parent.name


def take_of(path):
    """'P1/walk': the parent participant and the condition file (the sessions' ids everywhere)."""
    return f'{subject_of(path)}/{condition_of(path)}'


def insole_files(root):
    """The dataset's insole text exports under ``root`` (paths.gaitvibe), by participant and condition (CONDITIONS)."""
    files = sorted((Path(root) / STAGE2).glob('P*/Pressure Insole/*.txt'))
    if not files:
        raise SystemExit(f'{Path(root) / STAGE2}: no P*/Pressure Insole/*.txt (paths.gaitvibe)')
    return sorted(files, key=lambda p: (int(subject_of(p)[1:]), CONDITIONS.index(condition_of(p))))


def parse(path):
    """The export's table and its '#' lines: the '# time' header names the tab-separated columns."""
    with open(path, encoding='utf-8') as f:
        lines = [line for line in f if line.startswith('#')]
    header = next(line for line in lines if line.startswith('# time'))[2:].rstrip('\r\n').split('\t')
    df = pd.read_csv(path, sep='\t', comment='#', header=None, index_col=False)
    df = df.iloc[:, :len(header)]
    df.columns = header[:df.shape[1]]
    return df, lines


def root_of(path):
    """The dataset root above an export (.../<P<k>>/Pressure Insole/<file>.txt -> .../GaitVibe)."""
    return path.parents[3]


def read(path, max_gap):
    """(L, R, bad, info) of one export: both feet's six channels on the export's 10 ms grid, trimmed to the span both
    have data; bad: the frames a long gap leaves without data."""
    path = Path(path)
    return read_export(path, max_gap, dict(take=take_of(path), subject=subject_of(path), condition=condition_of(path),
                                          file=path.relative_to(root_of(path)).as_posix()))


def read_export(path, max_gap, metadata, channel_columns=txt_columns):
    """Common OpenGo reader; metadata supplies take, subject, condition and the dataset-relative file."""
    path = Path(path)
    df, lines = parse(path)
    lines = [line for line in lines if not line.startswith('# time')]
    t = df['time'].to_numpy(np.float64)
    steps = np.diff(t) * FRAMES_PER_S
    if len(t) < 2 or not (steps > 0).all() or np.max(np.abs(steps - np.rint(steps))) > 1e-3:
        raise SystemExit(f'{path}: the time column is not an increasing grid of {GRID_MS} ms steps')
    frame = np.rint(t * FRAMES_PER_S).astype(int) - int(np.rint(t[0] * FRAMES_PER_S))
    n = int(frame[-1]) + 1
    x = {}
    for foot in FEET:
        a = np.full((n, len(channel_columns(TXT_SIDE[foot]))), np.nan)
        a[frame] = df[channel_columns(TXT_SIDE[foot])].to_numpy(np.float64)
        x[foot] = a
    has = {f: np.isfinite(x[f]).all(axis=1) for f in FEET}
    idx = {f: np.flatnonzero(has[f]) for f in FEET}
    if not all(len(i) for i in idx.values()):
        raise SystemExit(f'{path}: a foot has no data at all')
    first = {f: idx[f][0] for f in FEET}
    last = {f: idx[f][-1] for f in FEET}
    start_off = GRID_MS * (first['R_Foot'] - first['L_Foot'])
    span_diff = GRID_MS * ((last['R_Foot'] - first['R_Foot']) - (last['L_Foot'] - first['L_Foot']))
    a, b = max(first.values()), min(last.values()) + 1
    L, R = bridge(x['L_Foot'][a:b], max_gap), bridge(x['R_Foot'][a:b], max_gap)
    bad = ~(np.isfinite(L).all(axis=1) & np.isfinite(R).all(axis=1))
    if bad.any():                           # long gaps: filled for the arrays' sake, kept out of the windows
        i, ok = np.flatnonzero(bad), np.flatnonzero(~bad)
        if not len(ok):
            raise SystemExit(f'{path}: no frame with both feet')
        for v in (L, R):
            for c in range(v.shape[1]):
                v[i, c] = np.interp(i, ok, v[ok, c])
    info = dict(
        **metadata, rows=int(len(df)), omitted_rows=int(n - len(frame)),
        duration_s=float(len(L) * GRID_MS / 1000), t0_s=float(frame[a] * GRID_MS / 1000),
        start_off_ms=float(start_off), span_diff_ms=float(span_diff), end_off_ms=float(start_off + span_diff),
        timing=timing_class(start_off, span_diff),
        gap_rows_l=int((~has['L_Foot'][first['L_Foot']:last['L_Foot'] + 1]).sum()),
        gap_rows_r=int((~has['R_Foot'][first['R_Foot']:last['R_Foot'] + 1]).sum()),
        long_gap_rows=int(bad.sum()), trim_frame=int(a),
        measurement=lines[0][2:].rstrip('\r\n') if lines else '', comment=lines[1][2:].rstrip('\r\n') if len(lines) > 1 else '')
    return L, R, bad, info
