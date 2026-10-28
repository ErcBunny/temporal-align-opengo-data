"""The GaitVibe Stage 2 insole text exports as audits.gaitvibe.data reads them: python src/tests/test_gaitvibe.py.

The reader's contract on the shipped dataset (it needs no alignment file): the 74 sessions of the 19 participants as
insole_files() lists them; each read's two feet on the export's one 10 ms grid, trimmed to the span both feet have
data; every info field self-consistent with an independent row-by-row parse of the export (frame positions, start/end
offsets, gaps, omitted rows, the shipped timing class); the arrays filled (no NaN) and bad exactly the frames a long
gap leaves without data; and the dataset's known facts (condition counts, 196 omitted rows in 16 files, 1029 long-gap
frames in 24 files, the P13/toe walk and P1/walk spot checks)."""

import os
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

import numpy as np
import pandas as pd

from audits.gaitvibe.data import insole_files, read, take_of
from audits.imbalansense.corpus import bridge, txt_columns
from audits.imbalansense.data import TIMING, timing_class

DATA = ROOT / 'data/public/GaitVibe'
MAX_GAP = 5                     # the audit's data.max_gap_frames: longer gaps are kept out of every window
SUBJECTS = [f'P{k}' for k in (*range(1, 8), *range(10, 22))]
CONDITION_COUNTS = Counter(walk=19, toe_walk=18, flex_knee=17, foot_drag=18, flex_knee_1=1, flex_knee_2=1)
TIMING_COUNTS = Counter({'both ends agree': 23, 'ends agree': 22, 'neither agrees': 19, 'starts agree': 8,
                         'shifted, same length': 2})
OMITTED = (196, 16)             # missing rows in all, files with any
LONG_GAPS = (1029, 24)          # long-gap frames in all, files with any
DURATION_H = 4.13               # the sessions' duration in all (h)
INFO_KEYS = {'take', 'subject', 'condition', 'file', 'rows', 'omitted_rows', 'duration_s', 't0_s', 'start_off_ms',
             'span_diff_ms', 'end_off_ms', 'timing', 'gap_rows_l', 'gap_rows_r', 'long_gap_rows', 'trim_frame',
             'measurement', 'comment'}


def parse(path):
    """The export's table, its '#' lines and the frame of each row on the export's 10 ms grid, parsed independently
    of the audit's reader."""
    with open(path, encoding='utf-8') as f:
        lines = [line.rstrip('\r\n') for line in f if line.startswith('#')]
    header = next(line for line in lines if line.startswith('# time'))[2:].split('\t')
    df = pd.read_csv(path, sep='\t', comment='#', header=None, index_col=False).iloc[:, :len(header)]
    df.columns = header[:df.shape[1]]
    t = df['time'].to_numpy(np.float64)
    return df, lines, np.rint((t - t[0]) * 100).astype(int)


def expected(df, frame):
    """What read() must say about the export, from its rows alone: both feet's frames, the trim, the offsets and gaps.
    Returns the info's fields (but take/subject/condition/file/measurement/comment) and the two trimmed arrays."""
    x = {side: np.full((int(frame[-1]) + 1, 6), np.nan) for side in ('left', 'right')}
    for side in x:
        x[side][frame] = df[txt_columns(side)].to_numpy(np.float64)
    has = {side: np.isfinite(v).all(axis=1) for side, v in x.items()}
    first = {side: int(np.flatnonzero(h)[0]) for side, h in has.items()}
    last = {side: int(np.flatnonzero(h)[-1]) for side, h in has.items()}
    a, b = max(first.values()), min(last.values()) + 1
    start = 10 * (first['right'] - first['left'])
    span = 10 * ((last['right'] - first['right']) - (last['left'] - first['left']))
    out = dict(trim_frame=a, t0_s=frame[a] * 0.01, duration_s=(b - a) * 0.01,
               start_off_ms=start, span_diff_ms=span, end_off_ms=start + span, rows=len(df),
               omitted_rows=int(frame[-1]) + 1 - len(df),
               gap_rows_l=int((~has['left'][first['left']:last['left'] + 1]).sum()),
               gap_rows_r=int((~has['right'][first['right']:last['right'] + 1]).sum()))
    bridged = {side: bridge(x[side][a:b], MAX_GAP) for side in ('left', 'right')}
    out['long_gap_rows'] = int((~(np.isfinite(bridged['left']).all(axis=1)
                                  & np.isfinite(bridged['right']).all(axis=1))).sum())
    return out, x['left'][a:b], x['right'][a:b]


def test_reader_invariants():
    """Every session: insole_files()'s list and order, read()'s shapes, finite arrays, bad count, info self-consistent
    with an independent parse, and the dataset-wide counts."""
    files = insole_files(DATA)
    assert len(files) == 74, len(files)
    takes = [take_of(f) for f in files]
    assert len(set(takes)) == 74, 'duplicate session ids'
    assert takes[:4] == ['P1/walk', 'P1/toe_walk', 'P1/flex_knee', 'P1/foot_drag'], takes[:4]
    assert takes[4:9] == ['P2/walk', 'P2/toe_walk', 'P2/foot_drag', 'P2/flex_knee_1', 'P2/flex_knee_2'], takes[4:9]
    assert [t for t in takes if t.startswith('P7/')] == ['P7/walk'], 'P7 has only walk'
    subjects = Counter(t.split('/')[0] for t in takes)
    assert list(subjects) == SUBJECTS, list(subjects)
    assert subjects['P2'] == 5 and subjects['P7'] == 1 and set(subjects.values()) == {4, 5, 1}, subjects
    assert Counter(t.split('/')[1] for t in takes) == CONDITION_COUNTS, Counter(t.split('/')[1] for t in takes)
    assert sum(CONDITION_COUNTS.values()) == 74
    timing, omitted, long_gaps, duration = Counter(), [0, 0], [0, 0], 0.0
    for f in files:
        take = take_of(f)
        L, R, bad, info = read(f, MAX_GAP)
        assert set(info) == INFO_KEYS, (take, set(info) ^ INFO_KEYS)
        assert (info['take'], info['subject'], info['condition']) == (take, *take.split('/')), take
        assert Path(info['file']).as_posix() == info['file'] and (DATA / info['file']).resolve() == f.resolve()
        assert L.dtype == np.float64 and R.dtype == np.float64
        assert L.ndim == 2 and L.shape == R.shape and L.shape[1] == 6, (take, L.shape, R.shape)
        assert bad.shape == (len(L),) and bad.dtype == np.bool_, take
        assert np.isfinite(L).all() and np.isfinite(R).all(), f'{take}: the reader left NaN in an array'
        df, lines, frame = parse(f)
        want, want_l, want_r = expected(df, frame)
        assert L.shape == R.shape == want_l.shape, (take, L.shape, R.shape, want_l.shape)
        for key, value in want.items():
            assert abs(float(info[key]) - float(value)) < 1e-9, (take, key, info[key], value)
        assert int(bad.sum()) == info['long_gap_rows'], (take, int(bad.sum()), info['long_gap_rows'])
        for side, got, mine in (('left', L, want_l), ('right', R, want_r)):
            present = np.isfinite(mine).all(axis=1) & ~bad   # the reader bridges/overwrites the long gaps' frames
            assert np.array_equal(got[present], mine[present]), (take, side)
        assert '# ' + info['measurement'] == lines[0] and '# ' + info['comment'] == lines[1], take
        assert info['timing'] == timing_class(info['start_off_ms'], info['span_diff_ms'], 40)
        assert info['timing'] in TIMING, (take, info['timing'])
        # the counts the windows and the report lean on: non-negative, a long gap is a gap on either foot, and a
        # session is never much shorter than its export
        assert 0 <= info['gap_rows_l'] <= info['rows'] and 0 <= info['gap_rows_r'] <= info['rows'], take
        assert 0 <= info['long_gap_rows'] <= info['gap_rows_l'] + info['gap_rows_r'], take
        assert 0 <= info['omitted_rows'] < info['rows'] and 0 <= info['trim_frame'], take
        assert 86.0 < info['duration_s'] < 387.0, (take, info['duration_s'])  # the exports last 86-386 s
        timing[info['timing']] += 1
        omitted[0] += info['omitted_rows']
        omitted[1] += info['omitted_rows'] > 0
        long_gaps[0] += info['long_gap_rows']
        long_gaps[1] += info['long_gap_rows'] > 0
        duration += info['duration_s']
    assert timing == TIMING_COUNTS, timing
    assert tuple(omitted) == OMITTED, omitted
    assert tuple(long_gaps) == LONG_GAPS, long_gaps
    assert abs(duration / 3600 - DURATION_H) < 0.01, duration / 3600
    print(f'gaitvibe: {len(files)} sessions, {len(SUBJECTS)} participants, {duration / 3600:.2f} h; conditions '
          f'{dict(sorted(CONDITION_COUNTS.items()))}; timing {dict(timing)}; {omitted[0]} omitted rows in '
          f'{omitted[1]} files, {long_gaps[0]} long-gap frames in {long_gaps[1]} files')


def test_spot_facts():
    """Two shipped facts the audit's report names: P13/toe walk's feet are 1.4 s apart at the start, P1/walk lasts
    259.32 s."""
    by_take = {take_of(f): f for f in insole_files(DATA)}
    _, _, _, info = read(by_take['P13/toe_walk'], MAX_GAP)
    assert info['start_off_ms'] == -1400 and info['end_off_ms'] == -1060, info
    _, _, _, info = read(by_take['P1/walk'], MAX_GAP)
    assert abs(info['duration_s'] - 259.32) < 1e-6, info['duration_s']
    print('gaitvibe: P13/toe walk starts -1400 ms (ends -1060); P1/walk lasts 259.32 s')


if __name__ == '__main__':
    for test in (test_reader_invariants, test_spot_facts):
        test()
