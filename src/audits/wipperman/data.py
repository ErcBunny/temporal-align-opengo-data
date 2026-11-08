"""Wipperman's raw OpenGo exports, preserving their real 10 ms time grid.

HC_<participant>/<repeat>_<speed> and OA_<participant>/<visit> are separate sessions; HC and OA identifiers
must never collide. Processed vGRF CSVs are stance-normalized curves, not a timing reference. Exports missing
one foot are inventoried separately instead of inventing input channels for the trained L/R model.
"""

from pathlib import Path

import numpy as np

from audit_core import opengo as _opengo
from audit_core.opengo import parse, read_export, txt_columns as model_columns

# Timing labels remain available to report.py through the dataset reader.
TIMING = _opengo.TIMING

RAW = Path('data/Moticon_timeseries/raw')
CONDITIONS = [f'{k:02d}_{speed}' for k in range(16) for speed in ('f', 'n', 's')] + ['D1', 'D85']


def txt_columns(side):
    """Older OpenGo exports label CoP as [%] but already store fractions (-0.5..0.5), without scaling."""
    return [col.replace('[-0.5...+0.5]', '[%]') for col in model_columns(side)]


def subject_of(path):
    parts = Path(path).stem.split('_')
    return '_'.join(parts[2:4])


def condition_of(path):
    return '_'.join(Path(path).stem.split('_')[4:])


def take_of(path):
    return f'{subject_of(path)}/{condition_of(path)}'


def inventory(root):
    """(bilateral paths, excluded records): all raw text exports, sorted by cohort, subject and recording."""
    paths = sorted((Path(root) / RAW).glob('digital_insole_*.txt'))
    if not paths:
        raise SystemExit(f'{Path(root) / RAW}: no digital_insole_*.txt (paths.wipperman)')
    included, excluded = [], []
    for path in paths:
        with path.open(encoding='utf-8') as f:
            header = next(line for line in f if line.startswith('# time'))[2:].strip().split('\t')
        missing = [side for side in ('left', 'right') if not set(txt_columns(side)) <= set(header)]
        if not missing:
            df, _ = parse(path)
            missing = [side for side in ('left', 'right')
                       if not np.isfinite(df[txt_columns(side)].to_numpy(float)).all(axis=1).any()]
        if missing:
            excluded.append(dict(take=take_of(path), file=path.relative_to(root).as_posix(),
                                 reason='no valid ' + ' and '.join(missing) + ' insole samples',
                                 correction_ms=None, correction_rows=None))
        else:
            included.append(path)
    return included, excluded


def insole_files(root):
    return inventory(root)[0]


def read(path, max_gap):
    path = Path(path)
    return read_export(path, max_gap, dict(take=take_of(path), subject=subject_of(path), condition=condition_of(path),
                                          file=(RAW / path.name).as_posix()), channel_columns=txt_columns)
