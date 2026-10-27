"""The ImbalanSense recordings (Liu et al. 2026; OpenGo text exports of ~20 s walks): reading one and its timing class.

A recording: the export's rows (10 ms, OpenGo's absolute timeline: each foot placed by its own time stamps), trimmed to
the span both feet have data; gaps up to corpus.max_gap_frames bridged, longer ones (both feet) kept out of every
window. From each foot's first and last row: start_off = right start - left start, span_diff = right span - left span,
end_off = start_off + span_diff (ms). Its timing class (TIMING, at 40 ms): 'both ends agree' (|start_off| and
|end_off| <= 40), 'starts agree' (only |start_off|), 'ends agree' (only |end_off|), 'shifted, same length' (neither,
but |span_diff| <= 40: the whole recording shifted), 'neither agrees'. If OpenGo's placement were wrong and the feet's
first samples were simultaneous (head), the residual shift would be +start_off (R[i + s] against L[i]); if their last
ones (tail), +end_off."""

import numpy as np
import pandas as pd

from .corpus import FEET, TXT_SIDE, bridge, txt_columns


def read(path, max_gap):
    """(L, R, bad, timing) of one export."""
    with open(path, encoding='utf-8') as f:
        lines = [line for line in f if line.startswith('#')]
    header = next(line for line in lines if line.startswith('# time'))[2:].rstrip('\r\n').split('\t')
    df = pd.read_csv(path, sep='\t', comment='#', header=None, index_col=False)
    df = df.iloc[:, :len(header)]
    df.columns = header[:df.shape[1]]
    x = {f: df[txt_columns(TXT_SIDE[f])].to_numpy(np.float64) for f in FEET}
    t = df['time'].to_numpy(np.float64)
    has = {f: np.isfinite(x[f]).all(axis=1) for f in FEET}
    idx = {f: np.flatnonzero(has[f]) for f in FEET}
    first = {f: t[idx[f][0]] for f in FEET}
    last = {f: t[idx[f][-1]] for f in FEET}
    start_off = 1000 * (first['R_Foot'] - first['L_Foot'])
    span_diff = 1000 * ((last['R_Foot'] - first['R_Foot']) - (last['L_Foot'] - first['L_Foot']))
    a, b = max(idx[f][0] for f in FEET), min(idx[f][-1] for f in FEET) + 1
    L, R = bridge(x['L_Foot'][a:b], max_gap), bridge(x['R_Foot'][a:b], max_gap)
    bad = ~(np.isfinite(L).all(axis=1) & np.isfinite(R).all(axis=1))
    if bad.any():                                    # long gaps: filled for the arrays' sake, kept out of windows
        i, ok = np.flatnonzero(bad), np.flatnonzero(~bad)
        for v in (L, R):
            for c in range(v.shape[1]):
                v[i, c] = np.interp(i, ok, v[ok, c])
    lgap = int((~has['L_Foot'][idx['L_Foot'][0]:idx['L_Foot'][-1]]).sum())
    rgap = int((~has['R_Foot'][idx['R_Foot'][0]:idx['R_Foot'][-1]]).sum())
    return L, R, bad, dict(start_off_ms=start_off, span_diff_ms=span_diff, end_off_ms=start_off + span_diff,
                           overlap_s=(b - a) / 100, gap_rows_l=lgap, gap_rows_r=rgap, t0_s=float(t[a]))


TIMING = ['both ends agree', 'starts agree', 'ends agree', 'shifted, same length', 'neither agrees']


def timing_class(start_off, span_diff, t=40):
    """The recording's timing class (TIMING) by its feet's first and last samples."""
    end = start_off + span_diff
    s0, e0, es = abs(start_off) <= t, abs(end) <= t, abs(span_diff) <= t
    return TIMING[0] if s0 and e0 else TIMING[1] if s0 else TIMING[2] if e0 else TIMING[3] if es else TIMING[4]
