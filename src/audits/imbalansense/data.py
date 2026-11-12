"""The ImbalanSense recordings (Liu et al. 2026; OpenGo text exports of short walks): reading one and its timing class.

A recording: the export's rows (10 ms, OpenGo's absolute timeline: each foot placed by its own time stamps), trimmed to
the span both feet have data; gaps up to corpus.max_gap_frames bridged, longer ones marked separately per foot.
Each shift excludes windows reading those missing samples. From each foot's first and last row:
start_off = right start - left start, span_diff = right span - left span,
end_off = start_off + span_diff (ms). Its timing class (TIMING, at 40 ms): 'both ends agree' (|start_off| and
|end_off| <= 40), 'starts agree' (only |start_off|), 'ends agree' (only |end_off|), 'shifted, same length' (neither,
but |span_diff| <= 40: the whole recording shifted), 'neither agrees'. If OpenGo's placement were wrong and the feet's
first samples were simultaneous (head), the residual shift would be +start_off (R[i + s] against L[i]); if their last
ones (tail), +end_off."""

from audit_core import opengo as _opengo
from audit_core.opengo import FEET, TXT_SIDE, bridge, parse, txt_columns

# Reader and reconstruction helpers used by reports and checks.
TIMING = _opengo.TIMING
timing_class = _opengo.timing_class


def read(path, max_gap):
    """(L, R, bad, timing) of one export."""
    from audit_core.opengo import read_export
    left, right, bad, info = read_export(path, max_gap, {})
    info['overlap_s'] = len(left)/100.
    return left, right, bad, info
