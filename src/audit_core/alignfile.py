"""The alignment file every audit writes: all it takes to build the aligned data (the correction model, per
take and pair the segments with their offsets and rates, the breakpoints and the metrics), what it covers and its
caveats. The standalone script that applies it stays at src/reconstruct.py in the repository; alignment
directories do not receive a copy."""

import json
import re
from pathlib import Path

import numpy as np
import yaml

from .fitting import breakpoint_steps, quality_flags
from .inertial import acceleration_metadata

RECONSTRUCTION = ('the repository\'s src/reconstruct.py: a standalone example (Python with NumPy and pandas; h5py for '
                  'hgom) that rebuilds the corrected data of a take from the original files of the dataset and this '
                  'file alone, for every dataset audited. It is not copied into the alignment directory. Read its '
                  'docstring first: it states, per dataset, which files it reads, how it puts their samples on frames '
                  'and how it applies the correction.')
COVERAGE = ('every stream of the dataset and what the audit did with it: corrected (on the reference clock by this '
            'file), reference (it is the time base), checked (compared with the reference, not corrected) or not '
            'corrected (as released); why, in note.')
CAVEATS = ('what to look at before using a result: per kind, how many takes (and which), what it means and what to '
           'do about it.')
SOURCES = ('the original data this file applies to: the dataset and its paper, how to get it, where to put it for '
           "src/reconstruct.py (DATA_DIR and the layout it expects), and the authors' code: what it is and whether it "
           'is needed (it is not, to rebuild the corrected data).')


def source(dataset, get, data_dir, authors_code):
    """The alignment file's sources (SOURCES): ``dataset`` (citation, DOI or page), ``get`` (access, license, which
    files), ``data_dir`` (what to pass to src/reconstruct.py as DATA_DIR and its layout), ``authors_code``."""
    return dict(about=SOURCES, dataset=dataset, get=get, data_dir=data_dir, authors_code=authors_code)

FLAGS = ("per pair, what to look at before using its correction (the shared quality and motion-evidence settings): "
         'low NCC (the corrected NCC below quality.min_ncc), small margin (ncc_peak_margin below quality.min_margin '
         "or none), rate at grid end (an active segment's rate plateau reaches an end of its grid), offset at grid "
         'end (an offset plateau reaches the correction offset grid end, so the fit may be truncated), rate grid '
         'unresolved (too few rate plateau points when another adaptive halving would cross '
         'correction.rate_refinement.min_step_ppm), rate refinement undefined (fine-grid NCC undefined for '
         'common cells, a refinement midpoint or a sub-grid; a valid frozen-support grid is retained), weak motion (physical motion on the selected original channels '
         'is weak or brief; a finite segment remains applied, but a breakpoint adjacent to it is not retained), '
         'breakpoint location uncertain (fixed-line NCC '
         'supports more than one frame interval or cannot locate the cut); empty: none.')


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
    segments = [dict(start_frame=int(a), end_frame=int(b), centre_s=num(c), active=bool(on), offset_ms=num(d),
                 offset_plateau_ms=span(op), rate_ppm=num(r), rate_plateau_ppm=span(rp), rate_plateau_width_ppm=num(rw),
                 peak_ellipse=None if e is None else dict(area_ms_ppm=num(e['area']), tilt=num(e['tilt'])))
            for (a, b), c, on, d, op, r, rp, rw, e in zip(s['segs'], s['centres'], s['active'], s['offsets'],
                                                          s['offset_spans'], s['rates'], s['rate_spans'],
                                                          s['rate_widths'], s['ellipses'])]
    for j, segment in enumerate(segments):
        segment['motion_evidence'] = s['motion_evidence'][j] if j < len(s.get('motion_evidence', [])) else {}
        segment['applied'] = True
        segment['entering_offset_ms'] = num(s.get('entering_offsets', s['offsets'])[j])
        segment['fallback'] = None if s['active'][j] else (
            'retain entering coarse shift and no fitted local rate, composed with the dataset starting placement')
        if 'fit_status' in s:
            segment['fit_status'] = s['fit_status'][j]
        if 'rate_search' in s:
            segment['rate_search'] = s['rate_search'][j]
        history = s.get('search', {}).get('support', [])
        segment['fine_samples'] = (s['fine_samples'][j] if 'fine_samples' in s else
                                   history[j][-1]['samples'] if history and history[j] else None)
    return segments


def pair_json(s, fps):
    """A pair's correction and metrics (the summary of correct() with 'ncc', 'margin', 'rms'): its segments, its
    breakpoints (frame, time, step), the NCC as released / corrected, the NCC peak margin, the residual RMS
    and, for a foot, each channel's NCC."""
    breakpoints = [dict(frame=int(a), time_s=a / fps, step_ms=num(step),
                       location=s.get('breakpoint_locations', [])[k] if k < len(s.get('breakpoint_locations', [])) else None)
                   for k, ((a, _), step) in enumerate(zip(s['segs'][1:], breakpoint_steps(s)))]
    return dict(segments=segments_json(s), breakpoints=breakpoints, ncc=ncc(s['ncc']), ncc_peak_margin=num(s['margin']),
                rms=ncc(s['rms']), normalization=s.get('normalization'),
                motion_evidence=s.get('motion_evidence', []), **channel_nccs_json(s))


def pair_flags(s):
    """A pair's quality flags (fitting.quality_flags(); FLAGS) for the alignment file."""
    return list(quality_flags(s))


def model(reference, sensor='sensor', covered='the take'):
    """The parts of the correction model every audit shares: how a segment's offset and rate put a ``sensor``
    sample on the ``reference`` clock, and what the segments' fields are. ``covered``: what the segments
    cover."""
    from .fitting import SELECTION_POLICY
    return {
        'model_selection': SELECTION_POLICY,
        'reference_interpolation': 'Search, candidate selection, peak margin and pair reports query the same '
            'native-grid not-a-knot cubic coefficients. Reference origin and affine clock transformations '
            'are explicit. Original finite/quality masks define construction runs; recording edges and '
            'query eligibility only restrict queries, never rebuild coefficients. Coarse integer proposals '
            'may use an explicit sensor-grid view. No cubic queries cross gaps or extrapolate; isolated '
            'observations support their exact timestamp only. CPU and CUDA evaluate these coefficients in float64.',
        'breakpoint_search': 'Integer-lag NCC proposals use real pairs with independent sensor/reference '
                             'validity and filter-edge exclusion only. Each candidate freezes samples valid '
                             'for its whole-lag nomination and piecewise nomination; gain is one minus '
                             'piecewise SSE divided by the minimum constant-lag SSE among lags covering '
                             'every common sample. Each side must satisfy breakpoints.min_common_s; a cut is '
                             'nominated only where each side has breakpoints.local_support_fraction of that '
                             'support in the adjacent min_common_s-long window, so a sampling gap does not '
                             'place it. Side '
                             'NCC is checked on those common samples. Different cuts can have different '
                             'common samples. Public reporting support is defined in model.metrics.',
        'fine_search': 'Coarse real-pair NCC nominates a box containing all near-top proposals. Fine cells, '
                       'the refined parameters, plateaus and ellipse use one fixed sensor sample set valid '
                       'throughout the box. Every query interval must remain in one valid reference run; '
                       'cubic interpolation never crosses a gap. Widening recomputes support and the whole box. '
                       'Estimation excludes filter edges only; public reporting support is defined in model.metrics. '
                       'Both coarse real-pair counts and fine common counts must satisfy breakpoints.min_common_s.',
        'rate_search': 'Per segment, adaptive rate-grid diagnostics. initial_step_ppm is the configured fine step; '
                       'final_step_ppm is the actual last grid spacing; refinements counts halvings. plateau_points '
                       'counts contiguous rate rows around the selected profile maximum within '
                       'correction.rate_plateau_tolerance. Status is resolved (at least rate_refinement.min_points), '
                       'minimum step reached (another halving would fall below min_step_ppm while too few points '
                       'remain), undefined common cells (some initial frozen-support fine cells were undefined; the '
                       'best finite cell is retained), undefined midpoint NCC (retain the last finite grid), '
                       'undefined subgrid NCC (use the best jointly evaluated rate/offset grid point), disabled, or '
                       'not fitted. '
                       'Resolved describes sampling density, not containment within the global rate range; '
                       'rate at grid end is independent. min_step_ppm can prevent the first halving if it exceeds '
                       'half the initial step; use enabled=false to disable adaptive refinement explicitly. '
                       'failures lists unsuccessful evaluations: stage (common, midpoint or subgrid), attempted_step_ppm '
                       '(null for a common-grid or subgrid failure), undefined_cells (null for a floating-point exception), and reason '
                       '(nonfinite NCC or floating-point error). Sparse plateaus refine the bounding interval of all '
                       'near-top rate proposals plus one adjacent existing row at either end. Existing rows are reused and only '
                       'midpoints scored. support_rates_ppm and support_offsets_ms bound the original expanded '
                       'fine box whose common samples stay frozen during these local refinements; these bounds '
                       'may be wider than the final plotted box. Inactive segments have no completed search. '
                       'An unresolved rate grid or undefined refinement has no saved peak ellipse. '
                       'Undefined coarse NCC or an all-undefined initial common-support grid still leaves no valid '
                       'fine fit to retain. '
                       'This resolves nominated peaks; '
                       'it does not rule out peaks missed by the initial grids.',
        'correction': f"t' = t - offset_ms / 1000 - rate_ppm * 1e-6 * (t - centre_s): a sample of the {sensor} stream "
                      f"at frame i (t = i / fps) of segment j (start_frame <= i < end_frame) belongs at {reference} "
                      "time t'. offset_ms, centre_s and rate_ppm are those of its segment (rate_ppm 0 where it is "
                      f'null: an inactive segment). Positive offset_ms: the {sensor} is late.',
        'segments': f'the frames between breakpoints, in order, covering {covered}; a pair without breakpoints has one '
                    'segment.',
        'fit_status': 'per segment: fitted (a finite fine candidate, including weak/ambiguous/boundary peaks); '
                      'cannot_normalize (a selected channel has no observations or exact zero variance); '
                      'undefined coarse NCC (no coarse cell meets the real-pair requirement); '
                      'insufficient common samples (fewer than max(2, ceil(breakpoints.min_common_s * fps))); '
                      'undefined common NCC (the initial common-support fine grid has no finite cell). '
                      'Finite cells remain candidates when other common cells are undefined, with no ellipse '
                      'and rate_search failures. Weak physical motion is recorded in motion_evidence/flags and drops '
                      'adjacent breakpoints during selection. '
                      'Only fitted segments have a fitted local rate. A failed fine stage retains its entering '
                      'coarse shift, composed with the dataset starting placement.',
        'fine_samples': 'per segment, the number of sensor samples in the last attempted frozen fine-search '
                        'support. Null if no fine box was attempted. A count is retained even if that box '
                        'aborted for insufficient samples or defined NCC; it is not necessarily a '
                        'completed fit. Expanding a box replaces its support and this final count.',
        'resampling': f"to put a stream on the {reference} frames, interpolate each segment's samples at their "
                      f'corrected times, within that segment only (never across a breakpoint). {reference} frames no '
                      'segment reaches have no data (a negative step loses that time; do not fill it in); where two '
                      'segments reach the same frames (a positive step) the later one is used; samples whose corrected '
                      'time falls outside the take are dropped.',
        'step_ms': "the jump of the corrected offset at a breakpoint (time_s), each side's line taken there: "
                   'offset[j+1] + rate[j+1] * 1e-3 * (time_s - centre[j+1]) - (offset[j] + rate[j] * 1e-3 * (time_s - '
                   f'centre[j])); negative = the {sensor} lost that much time.',
        'centre_s': f"the time the segment's offset holds at, the mean time weighted by the squared {reference} "
                    'derivative, computed within valid continuous runs only (invalid frames and isolated '
                    'samples carry zero weight): there a change of the rate leaves the best offset in place when '
                    f'{sensor} and {reference} have the same waveform.',
        'ncc_peak_margin': 'the smallest segment peak margin over the whole-frame lags within '
                           'correction.margin_range_s: the best NCC minus the best NCC at least '
                           'correction.margin_exclude_ms away. Each segment uses one fixed set of finite '
                           'sensor samples whose entire lag-query interval stays within one valid reference '
                           'run; cubic interpolation never crosses a reference gap. Null when no segment has '
                           'enough common samples or a defined peak and competing NCC.',
        'plateaus': "per segment the connected plateau of the selected peak: rate_plateau_ppm, the rates whose best NCC is within "
                    "correction.rate_plateau_tolerance of the segment's best, and offset_plateau_ms, the offsets whose "
                    'best NCC over the rates is (both null: an inactive segment); at_grid_end: the plateau reaches an '
                    'end of its search grid, so it is wider.',
        'peak_ellipse': 'per segment, a quadratic fitted to its NCC near the peak (within '
                        'max(correction.ellipse_fit_drop, correction.rate_plateau_tolerance), the same mask '
                        'used for connectivity): area_ms_ppm, the area (ms x ppm) of its contour at '
                        'correction.rate_plateau_tolerance below its top; tilt, the correlation of offset and rate '
                        '(how far a change of the rate moves the best offset); null when no single ellipse describes the peak, '
                        'including disconnected near-optimal basins, fewer than 10 near-top grid cells or '
                        'a quadratic without a valid peak. Inactive segments have no completed fine search '
                        'and no ellipse.',
        'rate_ppm': 'per segment, the rate of maximum NCC of the segment, always used: each segment is fitted on its '
                    'own (a breakpoint can hide a small step or come with a change of the rate, so one rate for the '
                    "take need not fit its segments); rate_plateau_width_ppm: the width of its plateau, its "
                    "uncertainty (a short segment's is wide); null rate and width: an inactive segment.",
        'active': 'false: uncomputable normalization, samples or NCC (see fit_status); keeps its search shift as offset '
                  'and has no rate.',
        'motion_evidence': 'per pair and segment, physical motion on selected original channels: active_s, basis and '
                           'the correction.motion_thresholds used; weak motion does not discard a finite segment, '
                           'but a breakpoint adjacent to it is not retained.',
        'segment_application': 'per segment: applied is true for every saved segment; false is not emitted. An '
                               'inactive segment keeps entering_offset_ms (the local entering coarse shift), has no '
                               'fitted local rate, and records fallback, composed with the dataset starting '
                               'placement.',
        'location': 'per breakpoint (breakpoints[].location): fixed-line NCC support for its frame interval with '
                    'status frame resolved, uncertain, insufficient common support or undefined common NCC (see the '
                    'breakpoint location uncertain flag); advisory.',
        'normalization': 'per pair, the frozen original-observation mean/std/count, cohort runs and source grids; all '
                         'candidates reuse the same transform.',
        'selection_support': 'learned L/R audits, where present: the sibling selection artifact and its version '
                             'referenced by each take window_support.',
        'window_support': 'learned L/R audits, where present: the selection_support artifact, per-recording feature '
                          'windows and comparison status; diagnostics, not timing truth.',
        'review_verdict': 'where present, a manual review verdict (for example a known-wrong negative control); it '
                          'does not change the saved maps.',
        'summary_cohort': 'where reporting is present: the takes included in reporting_summary and those excluded '
                          'as manual negative controls.',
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
    'breakpoint location uncertain': ('with adjacent affine lines held fixed, several frame boundaries have NCC '
        'within correction.rate_plateau_tolerance of the best on identical original observations, or support is insufficient. '
        'This is a cut sensitivity diagnostic, not a confidence interval; the finite selected map remains applied.',
        'inspect the breakpoint location plateaus and local waveforms before timing-sensitive use near the cut. '
        'Diagnostic frame numbers plus frame_origin give native sensor frame numbers.'),
    'weak motion': ('physical motion on original observed channels is weak or brief; a finite fitted segment '
                    'is retained with its uncertainty, but a breakpoint adjacent to it is not retained.',
                    'inspect the offset/rate joint search and independent validation before precise timing use.'),
    'rate grid unresolved': ('a rate plateau still has too few sampled points at the configured refinement limit.',
                             'inspect the search and rate_search diagnostics before using its plateau; '
                             'a smaller minimum step can resolve the nominated peak further.'),
    'rate refinement undefined': ('frozen-support fine-grid NCC was undefined for some common cells, a refinement '
                                  'midpoint or a sub-grid; the best valid grid cell and its support are retained, '
                                  'with no peak ellipse.',
                                  'inspect rate_search.failures and the sampled peak; the correction remains active '
                                  'but its rate/offset or plateau may be less precisely resolved.'),
    'low NCC': ('the corrected sensor and reference agree poorly over the take (a poor reference, e.g. markers lost, '
                'or the sensor misbehaving): the correction is uncertain.',
                "check the take's page; leave it out of timing-sensitive analyses."),
    'small margin': ('another lag fits almost as well as the one taken, typically a gait cycle away: in periodic '
                     'movement (steady walking, running) the match repeats every cycle. The correction searches '
                     "around the released placement, so it is right where that placement is off by much less than "
                     'a cycle, which is the usual case.',
                     'use it; for event timing prefer the takes without this flag, or check the page.'),
    'rate at grid end': ('a segment\'s fitted clock rate reaches the end of its search grid: the true rate may lie '
                         'beyond, so the drift over the segment is uncertain.',
                         'trust the offset near the segment centre (centre_s) more than far from it.'),
    'offset at grid end': ('a segment\'s offset plateau reaches the correction offset grid end: its peak or '
                           'uncertainty may extend outside the grid, so the fit may be truncated.',
                           'check the search page and reference quality before using the correction; a wider '
                           'search can also introduce a different periodic peak.'),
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
               'a segment without computable normalization, samples or NCC (see fit_status): no fitted rate; '
               "its offset uses the fallback defined in this audit's model.",
               'its timing is less precise; where nothing moves this rarely matters.'),
    ]


def write(path, config, sources, coverage, caveats, **doc):
    """The alignment file at ``path``: ``doc`` (description, model, ..., takes) with its original data (``sources``:
    source()), what it covers (``coverage``: stream()), its caveats (caveat(); None left out) and the settings of the
    run (``config``, the YAML file) before the takes; non-finite numbers as null (finite()). The standalone
    src/reconstruct.py stays in the repository and is not copied next to the alignment file."""
    with open(config, encoding='utf-8') as f:
        settings = yaml.safe_load(f)
    method = settings.get('methods', {}).get('insole_acc_signal')
    if method is not None:
        doc['model'] = dict(doc['model'], measured_acc_signal=acceleration_metadata(method))
    if 'ncc_delta' in settings:
        doc['model'] = dict(doc['model'], ncc_delta=(
            'Windowed timing diagnostic only. ncc_delta.max_gap_s bounds interpolation of internal missing '
            'runs (missing frames / diagnostic fps). Original sensor and reference validity is retained. '
            'Larger gaps and missing recording ends remain unsupported; no diagnostic low-pass crosses them. '
            'A window touching unsupported samples has undefined delta and its line breaks. Gray shading '
            'marks the union of unavailable window-centre intervals across the plotted comparisons. '
            'This diagnostic does not alter '
            'fitting, reported NCC/RMS, validation scores or reconstruction maps.'))
    takes = doc.pop('takes')
    doc['model'] = dict(doc.get('model', {}), preprocessing=preprocessing(settings))
    if settings.get('audit') in ('imbalansense', 'gaitvibe', 'wipperman'):
        support_name = settings['audit']+'_selection.json'
        support_path = path.parent/support_name
        if support_path.is_file():
            support = json.loads(support_path.read_text())
            doc['selection_support'] = dict(artifact=support_name, version=support['version'])
            for name, take in takes.items():
                evidence = support['takes'].get(name)
                if evidence is None:
                    continue
                selected = evidence.get('selection') or {}
                fields = ('n_windows', 'feature_window_samples', 'feature_protocol', 'feature_status',
                          'used_span_ms', 'feature_shift', 'feature_half_width')
                features = evidence.get('features', {}).get('ours', {})
                take['window_support'] = dict(artifact=support_name, recording=name,
                    selection={key: selected.get(key) for key in ('comparison_status', 'selection_n_windows',
                        'selection_window_samples', 'score_source', 'score_gain_status', 'baseline_unavailable',
                        'final_comparison_status', 'incomparable_candidate_count',
                        'rescue_prefilter_score', 'rescue_prefilter_status')},
                    features={when: {key: features[when].get(key) for key in fields} if when in features else None
                              for when in ('before', 'after')})
    settings = portable_settings(settings)
    if 'reporting' in settings:
        from . import reporting
        if any(not {'reporting', 'decision_metrics'} <= take.keys() for take in takes.values()):
            raise ValueError('Every take must carry canonical reporting and decision_metrics')
        doc['reporting_summary'] = reporting.aggregate(takes)
        included, excluded = reporting.summary_cohort(takes)
        doc['summary_cohort'] = dict(total_takes=len(takes), included_takes=len(included),
                                     excluded_takes=excluded)
        doc['model'] = dict(doc.get('model', {}),
                            signal_metrics=doc.get('model', {}).get('metrics', ''),
                            metrics=reporting.DESCRIPTION)
        if 'flags' in doc['model']:
            doc['model']['flags'] += ' NCC thresholds use preserved decision_metrics, not report NCC.'
        # Only take-level metadata is canonical; dataset serializers may retain
        # nested runtime summaries, which must not duplicate support in releases.
        def without_metadata(value):
            if isinstance(value, dict):
                return {k: without_metadata(v) for k, v in value.items()
                        if k not in ('reporting', 'decision_metrics')}
            if isinstance(value, list):
                return [without_metadata(v) for v in value]
            return value
        takes = {name: dict(without_metadata(take), reporting=take['reporting'],
                            decision_metrics=take['decision_metrics']) for name, take in takes.items()}
    head = dict(description=doc.pop('description'), sources=sources, reconstruction=RECONSTRUCTION,
                coverage=dict(about=COVERAGE, streams=coverage),
                caveats=dict(about=CAVEATS, items=[c for c in caveats if c]))
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(finite(dict(head, **doc, settings=settings, takes=takes)), indent=1,
                            ensure_ascii=False, allow_nan=False)
    # The interval-list schema avoids one line per endpoint.
    serialized = re.sub(r'("support_runs": )\[(?:\s*\[\s*\d+,\s*\d+\s*\],?)*\s*\]',
                        lambda m: m[1] + json.dumps(json.loads(m[0][len(m[1]):]), separators=(',', ':')),
                        serialized)
    path.write_text(serialized, encoding='utf-8')


def portable_settings(settings):
    """Audit configuration keeps numerical settings and configurable path placeholders.

    DATA_DIR is the dataset's own root as described in the release sources;
    ALIGNMENT_DIR is where its alignment files are kept.
    """
    import copy
    settings = copy.deepcopy(settings)
    placeholders = dict(dir='DATA_DIR', subjects='SUBJECTS_FILE', smpl_dir='SMPL_DIR', cache_dir='CACHE_DIR')
    for key, placeholder in placeholders.items():
        if key in settings.get('data', {}):
            settings['data'][key] = placeholder
    for key in ('dir', 'alignment_dir'):
        if key in settings.get('output', {}):
            settings['output'][key] = '.'
    paths = settings.get('paths', {})
    for key in list(paths):
        paths[key] = ('.' if key == 'out' else 'model' if key == 'model'
                      else 'CORPUS_DIR' if key == 'corpus' else 'DATA_DIR')
    for source in settings.get('corpus', {}).get('datasets', {}).values():
        if 'data' in source:
            source['data'] = 'DATA_DIR'
        if 'alignment' in source:
            source['alignment'] = f'ALIGNMENT_DIR/{Path(source["alignment"]).name}'
    def check(value):
        if isinstance(value, dict):
            for v in value.values():
                check(v)
        elif isinstance(value, list):
            for v in value:
                check(v)
        elif isinstance(value, str) and (Path(value).is_absolute() or re.match(r'^[A-Za-z]:[\\/]', value)):
            raise ValueError('Unclassified absolute path in release settings')
    check(settings)
    return settings


def add_reporting(takes, results):
    """Carry canonical take-level comparisons through dataset-specific serializers."""
    written = set()
    for row in results:
        summary = row[-1]
        if not isinstance(summary, dict):
            continue
        for name in row[:-1]:
            if isinstance(name, str) and name in takes:
                for key in ('reporting', 'decision_metrics'):
                    if key in summary:
                        takes[name][key] = summary[key]
                written.add(name)
    if written != takes.keys():
        raise ValueError('Reporting summaries do not match serialized takes')
    return len(written)


def preprocessing(settings):
    """Describe construction roles, shared defaults and effective run settings."""
    from . import policy
    if settings.get('audit') in ('imbalansense', 'gaitvibe', 'wipperman'):
        return dict(parameter_policy=policy.describe(settings),
            observation='Separate left/right masks after permitted internal interpolation; '
                        'long/edge gap fills never enter a scored model window.',
            normalization='Frozen six-channel training mean/std from norm.npz; no recording-specific reference normalization.',
            interpolation='OpenGo timestamps repaired on the 10 ms grid. Permitted short internal gaps are linearly bridged; '
                          'corrections use integer right-stream shifts. No native cubic reference objective.',
            difference_kernel='No reference differentiation or derivative-matching kernel.',
            filter_passes='Raw six-channel model inputs with frozen normalization; no reference-analysis low-pass.',
            gaps='Each coarse shift retains its own valid windows. An invalid window/shift cell does not veto another shift. '
                 'Only the specific maps in a final comparison are rescored on common windows.',
            motion='Window qualification uses force standard deviation and loading onsets. '
                   'It does not use the reference family physical acc/angular-speed thresholds.',
            diagnostic_features='Wide diagnostic plots may average different valid rows at different shifts. '
                'Frozen-head features use the same valid rows throughout only their actual narrow read slice. '
                'No qualified feature rows means unavailable probability, not an invented score.')
    sections = ('methods', 'smoothing', 'omc', 'xsens', 'physilog', 'signals')
    return dict(parameter_policy=policy.describe(settings),
        source_policies={key: settings[key] for key in sections if key in settings},
        observation='Original finite observations and declared source quality masks; processing fills never add support.',
        normalization='Frozen per-selected-channel native observation mean/std/count and cohort runs.',
        interpolation='Native reference cubic coefficients; query eligibility does not change construction knots.',
        difference_kernel='Empirical [1,4,1]/6 derivative matching uses the native reference frame step.',
        filter_passes='Measured-to-measured: one pass per vector channel, no derivative kernel. '
                      'Position-derived: two acceleration / one angular-speed passes, with matching sensor kernel. '
                      'Each pass is one zero-phase Butterworth filtfilt; vectors are filtered before norms. '
                      'Effective run settings and justified exceptions are recorded in parameter_policy.',
        gaps='Bridge for processing where declared by the source; retain original observations for scoring. '
             'Orientation estimation retains its full-recording initialization policy.',
        motion='Selected physical channels on original continuous runs, acc in m/s^2 and angular speed in rad/s; '
               'weak motion flags finite segments, which remain applied, but does not support adjacent breakpoints.')
