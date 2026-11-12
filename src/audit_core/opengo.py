"""OpenGo text-format helpers shared by dataset adapters.

Frame repair and trimming retain the raw-export reader's existing grid and
metadata conventions. Dataset inventories and column-label variants stay in
those datasets; row-based readers can use parse() without adopting grid repair.
"""

from pathlib import Path

import numpy as np
import pandas as pd

CHANNELS = ['total_force', 'acc_x', 'acc_y', 'acc_z', 'cop_x', 'cop_y']
FEET = ('L_Foot', 'R_Foot')
TXT_SIDE = {'L_Foot': 'left', 'R_Foot': 'right'}
GRID_MS = 10
GRID_VERSION = 2
FRAMES_PER_S = 1000 / GRID_MS
TIMING = ['both ends agree', 'starts agree', 'ends agree', 'shifted, same length', 'neither agrees']


def txt_columns(side):
    return ([f'{side} total force[N]'] + [f'{side} acceleration {a}[g]' for a in 'XYZ']
            + [f'{side} center of pressure {a}[-0.5...+0.5]' for a in 'XY'])


def bridge(x, max_gap):
    """Interior NaN runs of at most ``max_gap`` frames (any channel) filled linearly."""
    bad = ~np.isfinite(x).all(axis=1)
    if not bad.any():
        return x
    x = x.copy()
    d = np.diff(np.concatenate([[0], bad.astype(int), [0]]))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    for a, b in zip(starts, ends):
        if a > 0 and b < len(x) and b - a <= max_gap:
            w = (np.arange(a, b) - (a - 1)) / (b - (a - 1))
            x[a:b] = x[a - 1] + w[:, None] * (x[b] - x[a - 1])
    return x


def timing_class(start_off, span_diff, t=40):
    """The recording's timing class (TIMING) by its feet's first and last samples."""
    end = start_off + span_diff
    s0, e0, es = abs(start_off) <= t, abs(end) <= t, abs(span_diff) <= t
    return TIMING[0] if s0 and e0 else TIMING[1] if s0 else TIMING[2] if e0 else TIMING[3] if es else TIMING[4]


def parse(path):
    """The export's table and its '#' lines: the '# time' header names the tab-separated columns."""
    with open(path, encoding='utf-8') as f:
        lines = [line for line in f if line.startswith('#')]
    header = next(line for line in lines if line.startswith('# time'))[2:].rstrip('\r\n').split('\t')
    df = pd.read_csv(path, sep='\t', comment='#', header=None, index_col=False)
    df = df.iloc[:, :len(header)]
    df.columns = header[:df.shape[1]]
    return df, lines


def column_kinds(path):
    """Declare the known OpenGo schema; calculated per-foot step events follow that foot.

    OpenGo's Software Documentation, Analyze / Calculated Events, identifies
    gait-report steps as detected events, with dimensionless event values.
    Only these explicitly known event columns are classified here.
    """
    with open(path, encoding='utf-8') as stream:
        header = next(line for line in stream if line.startswith('# time'))[2:].rstrip('\r\n').split('\t')
    declared = {'time': 'global_annotation', 'left steps[]': 'event_code_tied_to_stream',
                'right steps[]': 'event_code_tied_to_stream'}
    return {name: declared.get(name, 'sampled') for name in header}


def read_export(path, max_gap, metadata, channel_columns=txt_columns):
    """Common OpenGo reader; metadata supplies take, subject, condition and the dataset-relative file."""
    path = Path(path)
    df, lines = parse(path)
    lines = [line for line in lines if not line.startswith('# time')]
    t = df['time'].to_numpy(np.float64)
    steps = np.diff(t) * FRAMES_PER_S
    if len(t) < 2 or not (steps > 0).all() or np.max(np.abs(steps - np.rint(steps))) > 1e-3:
        raise SystemExit(f'{path}: the time column is not an increasing grid of {GRID_MS} ms steps')
    frame = np.rint((t-t[0])*FRAMES_PER_S).astype(int)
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
    bad_sides = np.column_stack([~np.isfinite(v).all(axis=1) for v in (L, R)])
    bad = bad_sides.any(axis=1)
    # Keep foot identity: a missing right sample must neither replace a real
    # left sample nor make that left sample unavailable at another right shift.
    for side, v in enumerate((L, R)):
        missing = bad_sides[:, side]
        if missing.any():
            i, ok = np.flatnonzero(missing), np.flatnonzero(~missing)
            if not len(ok):
                raise SystemExit(f'{path}: a foot has no usable sample in the shared time extent')
            for c in range(v.shape[1]):
                v[i, c] = np.interp(i, ok, v[ok, c])
    info = dict(
        **metadata, rows=int(len(df)), omitted_rows=int(n - len(frame)),
        duration_s=float(len(L)*GRID_MS/1000), t0_s=float(t[0]+a*GRID_MS/1000), grid_version=GRID_VERSION,
        start_off_ms=float(start_off), span_diff_ms=float(span_diff), end_off_ms=float(start_off + span_diff),
        timing=timing_class(start_off, span_diff),
        gap_rows_l=int((~has['L_Foot'][first['L_Foot']:last['L_Foot'] + 1]).sum()),
        gap_rows_r=int((~has['R_Foot'][first['R_Foot']:last['R_Foot'] + 1]).sum()),
        long_gap_rows=int(bad.sum()), trim_frame=int(a),
        measurement=lines[0][2:].rstrip('\r\n') if lines else '', comment=lines[1][2:].rstrip('\r\n') if len(lines) > 1 else '')
    return L, R, bad_sides, info
