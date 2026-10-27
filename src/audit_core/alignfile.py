"""The alignment file every audit writes: all it takes to build the aligned data (the correction model, per
take and pair the segments with their offsets and rates, the breakpoints and the metrics), what it covers and its
caveats; and, next to it, the standalone script that applies it (src/reconstruct.py)."""

import json
import shutil
from pathlib import Path

import numpy as np
import yaml

from .fitting import breakpoint_steps, quality_flags

RECONSTRUCT = Path(__file__).resolve().parents[1] / 'reconstruct.py'
RECONSTRUCTION = ('reconstruct.py, next to this file: a standalone example (Python with NumPy and pandas; h5py for '
                  'hgom) that rebuilds the corrected data of a take from the original files of the dataset and this '
                  'file alone, for every dataset audited. Read its docstring first: it states, per dataset, which '
                  'files it reads, how it puts their samples on frames and how it applies the correction.')
COVERAGE = ('every stream of the dataset and what the audit did with it: corrected (on the reference clock by this '
            'file), reference (it is the time base), checked (compared with the reference, not corrected) or not '
            'corrected (as released); why, in note.')
CAVEATS = ('what to look at before using a result: per kind, how many takes (and which), what it means and what to '
           'do about it.')
SOURCES = ('the original data this file applies to: the dataset and its paper, how to get it, where to put it for '
           "reconstruct.py (DATA_DIR and the layout it expects), and the authors' code: what it is and whether it is "
           'needed (it is not, to rebuild the corrected data).')


def source(dataset, get, data_dir, authors_code):
    """The alignment file's sources (SOURCES): ``dataset`` (citation, DOI or page), ``get`` (access, license, which
    files), ``data_dir`` (what to pass to reconstruct.py as DATA_DIR and its layout), ``authors_code``."""
    return dict(about=SOURCES, dataset=dataset, get=get, data_dir=data_dir, authors_code=authors_code)

FLAGS = ("per pair, what to look at before using its correction (the settings' quality section): low NCC (the corrected "
         'NCC below quality.min_ncc), small margin (ncc_peak_margin below quality.min_margin or none), rate at grid end '
         "(an active segment's rate plateau reaches an end of its grid), offset near search edge (an offset within "
         'quality.shift_edge_s of breakpoints.max_shift_s); empty: none.')


def num(x):
    """A float for JSON; None for a missing or non-finite value."""
    return float(x) if x is not None and np.isfinite(x) else None


def span(p):
    """A plateau (min, max, at grid end) for JSON; None for none (an inactive segment)."""
    return None if p is None else dict(min=num(p[0]), max=num(p[1]), at_grid_end=bool(p[2]))


def ncc(v):
    """(as released, corrected) for JSON."""
    return dict(released=num(v[0]), corrected=num(v[1]))


def channel_nccs_json(s):
    """A foot's per-channel NCCs (sigproc.channel_nccs()) for the alignment file: {'ncc_channels': {channel:
    {released, corrected}}}, or {} for a pair without them."""
    if 'ncc_channels' not in s:
        return {}
    return dict(ncc_channels={c: dict(released=num(a), corrected=num(b))
                              for c, (a, b) in s['ncc_channels'].items()})


def segments_json(s):
    """The segments of a pair's correction (correct()): frames, centre, offset and rate with their plateaus and
    the peak ellipse."""
    return [dict(start_frame=int(a), end_frame=int(b), centre_s=num(c), active=bool(on), offset_ms=num(d),
                 offset_plateau_ms=span(op), rate_ppm=num(r), rate_plateau_ppm=span(rp), rate_plateau_width_ppm=num(rw),
                 peak_ellipse=None if e is None else dict(area_ms_ppm=num(e['area']), tilt=num(e['tilt'])))
            for (a, b), c, on, d, op, r, rp, rw, e in zip(s['segs'], s['centres'], s['active'], s['offsets'],
                                                          s['offset_spans'], s['rates'], s['rate_spans'],
                                                          s['rate_widths'], s['ellipses'])]


def pair_json(s, fps):
    """A pair's correction and metrics (the summary of correct() with 'ncc', 'margin', 'rms'): its segments, its
    breakpoints (frame, time, step), the NCC as released / corrected, the NCC peak margin, the residual RMS
    and, for a foot, each channel's NCC."""
    breakpoints = [dict(frame=int(a), time_s=a / fps, step_ms=num(step))
                   for (a, _), step in zip(s['segs'][1:], breakpoint_steps(s))]
    return dict(segments=segments_json(s), breakpoints=breakpoints, ncc=ncc(s['ncc']), ncc_peak_margin=num(s['margin']),
                rms=ncc(s['rms']), **channel_nccs_json(s))


def pair_flags(s):
    """A pair's quality flags (fitting.quality_flags(); FLAGS) for the alignment file."""
    return list(quality_flags(s))


def model(reference, sensor='sensor', covered='the take'):
    """The parts of the correction model every audit shares: how a segment's offset and rate put a ``sensor``
    sample on the ``reference`` clock, and what the segments' fields are. ``covered``: what the segments
    cover."""
    return {
        'correction': f"t' = t - offset_ms / 1000 - rate_ppm * 1e-6 * (t - centre_s): a sample of the {sensor} stream "
                      f"at frame i (t = i / fps) of segment j (start_frame <= i < end_frame) belongs at {reference} "
                      "time t'. offset_ms, centre_s and rate_ppm are those of its segment (rate_ppm 0 where it is "
                      f'null: an inactive segment). Positive offset_ms: the {sensor} is late.',
        'segments': f'the frames between breakpoints, in order, covering {covered}; a pair without breakpoints has one '
                    'segment.',
        'resampling': f"to put a stream on the {reference} frames, interpolate each segment's samples at their "
                      f'corrected times, within that segment only (never across a breakpoint). {reference} frames no '
                      'segment reaches have no data (a negative step loses that time; do not fill it in); where two '
                      'segments reach the same frames (a positive step) the later one is used; samples whose corrected '
                      'time falls outside the take are dropped.',
        'step_ms': "the jump of the corrected offset at a breakpoint (time_s), each side's line taken there: "
                   'offset[j+1] + rate[j+1] * 1e-3 * (time_s - centre[j+1]) - (offset[j] + rate[j] * 1e-3 * (time_s - '
                   f'centre[j])); negative = the {sensor} lost that much time.',
        'centre_s': f"the time the segment's offset holds at, the mean time weighted by the squared {reference} "
                    'derivative: there a change of the rate leaves the best offset in place when '
                    f'{sensor} and {reference} have the same waveform.',
        'plateaus': "per segment the peak of its fit: rate_plateau_ppm, the rates whose best NCC is within "
                    "correction.rate_plateau_tolerance of the segment's best, and offset_plateau_ms, the offsets whose "
                    'best NCC over the rates is (both null: an inactive segment); at_grid_end: the plateau reaches an '
                    'end of its search grid, so it is wider.',
        'peak_ellipse': 'per segment, a quadratic fitted to its NCC near the peak (within '
                        'correction.ellipse_fit_drop): area_ms_ppm, the area (ms x ppm) of its contour at '
                        'correction.rate_plateau_tolerance below its top; tilt, the correlation of offset and rate '
                        '(how far a change of the rate moves the best offset).',
        'rate_ppm': 'per segment, the rate of maximum NCC of the segment, always used: each segment is fitted on its '
                    'own (a breakpoint can hide a small step or come with a change of the rate, so one rate for the '
                    "take need not fit its segments); rate_plateau_width_ppm: the width of its plateau, its "
                    "uncertainty (a short segment's is wide); null rate and width: an inactive segment.",
        'active': 'false: the segment has too little motion to fit; it keeps its breakpoint-search shift as offset '
                  'and has no rate.',
    }


def finite(x):
    """``x`` (nested dicts, lists, tuples) with every non-finite float as None (null: standard JSON has no NaN)."""
    if isinstance(x, dict):
        return {k: finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [finite(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    return x


def stream(name, status, note):
    """A stream of the dataset in the alignment file's coverage (COVERAGE): ``status`` corrected, reference,
    checked or not corrected."""
    assert status in ('corrected', 'reference', 'checked', 'not corrected'), status
    return dict(stream=name, status=status, note=note)


def caveat(what, takes, meaning, advice):
    """A kind of caveat in the alignment file (CAVEATS): the takes (or pairs, recordings) it applies to, what it
    means and what to do; None where it applies to none (left out)."""
    takes = sorted(takes)
    return dict(what=what, n=len(takes), takes=takes, meaning=meaning, advice=advice) if takes else None


FLAG_CAVEATS = {
    'low NCC': ('the corrected sensor and reference agree poorly over the take (a poor reference, e.g. markers lost, '
                'or the sensor misbehaving): the correction is uncertain.',
                "check the take's page; leave it out of timing-sensitive analyses."),
    'small margin': ('another lag fits almost as well as the one taken, typically a gait cycle away: in periodic '
                     'movement (steady walking, running) the match repeats every cycle. The correction searches '
                     "around the released placement, so it is right where that placement is off by much less than "
                     'a cycle (tens of ms in the audited datasets), which is the usual case.',
                     'use it; for event timing prefer the takes without this flag, or check the page.'),
    'rate at grid end': ('a segment\'s fitted clock rate reaches the end of its search grid: the true rate may lie '
                         'beyond, so the drift over the segment is uncertain.',
                         'trust the offset near the segment centre (centre_s) more than far from it.'),
    'offset near search edge': ('an offset lies near the end of the range the breakpoint search covers: the right one '
                                'may lie beyond it.',
                                "check the take's page before using it."),
}


def flag_caveats(pairs, meanings=None):
    """One caveat (caveat()) per quality flag (FLAGS) from ``pairs``: (label, its flags) per pair; ``meanings``:
    {flag: (meaning, advice)} for the audit's own flags (FLAG_CAVEATS for the shared ones)."""
    meanings = dict(FLAG_CAVEATS, **(meanings or {}))
    out = []
    for flag, (meaning, advice) in meanings.items():
        out.append(caveat(f'flag: {flag}', [label for label, flags in pairs if flag in (flags or ())], meaning,
                          advice))
    return out


def segment_caveats(pairs):
    """The caveats of the corrections themselves from ``pairs``: (label, pair_json()) per corrected pair: the pairs
    with breakpoints, and those with an inactive segment."""
    return [
        caveat('breakpoints', [label for label, p in pairs if p.get('breakpoints')],
               'the sensor lost (negative step) or gained time at a breakpoint: each segment has its own correction; '
               'a negative step leaves the corrected stream with no data over that time.',
               'resample within each segment only, never across a breakpoint; leave the gap empty.'),
        caveat('inactive segments', [label for label, p in pairs
                                     if any(not s['active'] for s in p.get('segments') or ())],
               'a segment with too little motion to fit (standing or sitting still): it keeps the breakpoint '
               "search's offset and has no rate.",
               'its timing is less precise; where nothing moves this rarely matters.'),
    ]


def write(path, config, sources, coverage, caveats, **doc):
    """The alignment file at ``path``: ``doc`` (description, model, ..., takes) with its original data (``sources``:
    source()), what it covers (``coverage``: stream()), its caveats (caveat(); None left out) and the settings of the
    run (``config``, the YAML file) before the takes; non-finite numbers as null (finite()). reconstruct.py is copied
    next to it."""
    with open(config) as f:
        settings = yaml.safe_load(f)
    takes = doc.pop('takes')
    head = dict(description=doc.pop('description'), sources=sources, reconstruction=RECONSTRUCTION,
                coverage=dict(about=COVERAGE, streams=coverage),
                caveats=dict(about=CAVEATS, items=[c for c in caveats if c]))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(finite(dict(head, **doc, settings=settings, takes=takes)), indent=1,
                               ensure_ascii=False, allow_nan=False))
    shutil.copyfile(RECONSTRUCT, path.parent / 'reconstruct.py')
