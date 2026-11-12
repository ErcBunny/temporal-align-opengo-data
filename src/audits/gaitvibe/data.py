"""The GaitVibe Stage 2 OpenGo insole text sessions (Dong, Rose & Noh 2026): reading one and its timing.

A session is one condition's text export of one participant: `Stage 2_ Kinematic and Kinetic Gait Analysis/P<k>/
Pressure Insole/<condition>.txt` (one export per participant and condition). The export is an OpenGo text export like
ImbalanSense's: OpenGo puts both insoles on one 10 ms timeline by their own absolute time stamps; a row where a foot
has no data has that foot's columns empty, and some files omit whole time rows.

read() places each foot's six channels (settings.CHANNELS) on the 10 ms grid of the time column (a frame the file
misses is NaN), trims to the span both feet have data, bridges gaps up to max_gap frames and fills the longer ones for
the arrays' sake, marking them in `bad` (frames, two feet). A shift excludes only windows reading its missing
samples. From each foot's first and last frame:
start_off = right start - left start, span_diff = right span - left span, end_off = start_off + span_diff (ms), and
the timing class (TIMING, at 40 ms). If OpenGo's placement were wrong and the feet's first samples were simultaneous
(head), the residual shift would be +start_off; if their last ones (tail), +end_off.

info['file'] is the export's path relative to the dataset root (the pages and src/reconstruct.py locate the file with it);
info['t0_s'] is the trimmed first frame's time on the export's timeline (s), info['trim_frame'] the frame the trimmed
arrays start at."""

from pathlib import Path

from audit_core import opengo as _opengo
from audit_core.opengo import read_export

# Keep the shared reader's grid/parser interface and the report's timing labels.
FEET = _opengo.FEET
FRAMES_PER_S = _opengo.FRAMES_PER_S
GRID_MS = _opengo.GRID_MS
TIMING = _opengo.TIMING
parse = _opengo.parse

# The dataset's Stage 2 directory, under paths.gaitvibe.
STAGE2 = 'Stage 2_ Kinematic and Kinetic Gait Analysis'
# The condition ids (the file stem, spaces -> '_'), in the order the sessions are listed and scored.
CONDITIONS = ['walk', 'toe_walk', 'flex_knee', 'foot_drag', 'flex_knee_1', 'flex_knee_2']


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


def root_of(path):
    """The dataset root above an export (.../<P<k>>/Pressure Insole/<file>.txt -> .../GaitVibe)."""
    return path.parents[3]


def read(path, max_gap):
    """(L, R, bad, info) of one export: both feet's six channels on the export's 10 ms grid, trimmed to the span both
    have data; bad: a per-foot (frames, 2) mask of the frames a long gap leaves without data."""
    path = Path(path)
    return read_export(path, max_gap, dict(take=take_of(path), subject=subject_of(path), condition=condition_of(path),
                                          file=path.relative_to(root_of(path)).as_posix()))
