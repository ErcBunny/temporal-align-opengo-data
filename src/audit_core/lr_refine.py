"""Bounded adaptive L/R timing refinement for a pre-trained alignment-score curve.

Only model scores select a correction. Classifier probabilities are diagnostics, never the search objective.
The initial 0/head/tail hypotheses remain the anchors; expansion is bounded by gait period and score gain.
"""

import numpy as np

REFINEMENT_COLUMNS = ['initial_correction_ms', 'refinement_ms', 'refinement_limit_ms', 'refinement_status',
                      'score_gain', 'stride_ms', 'search_boundary', 'periodic_rejected', 'rescue_status',
                      'rescue_correction_ms', 'rescue_score', 'rescue_vote_fraction', 'rescue_windows']

ALIGNMENT_MODEL = {
    'candidates': 'start at +/-refine_ms around 0 (as exported), +start_off_ms (head) and +end_off_ms (tail). '
                  'Grow only while the edge score is still rising, up to max_refine_ms and stride_fraction '
                  'of the estimated stride (never below the initial radius). Accept a changed correction only '
                  'with raw score gain >= min_score_gain; reject changes near whole/half strides '
                  '(alias_tolerance_ms). Probabilities do not select corrections. Candidate names identify '
                  'peaks within 20 ms of the winner. No global wide-sweep maximum.',
    'weak_peak_fallback': 'if the selected raw score is below weak_score_max, search complete neighbourhoods '
                          'of the original 0/head/tail anchors, including across valleys, bounded by '
                          'rescue_max_ms and rescue_stride_fraction of a known stride (at least refine_ms). '
                          'Require score >= rescue_min_score, reject whole/half-stride jumps and still-rising '
                          'boundaries, then require at least rescue_min_windows and rescue_vote_fraction '
                          'support: each supporting window has score >= rescue_min_score at the proposal and '
                          'best residual within rescue_vote_tolerance_ms. No probability-based selection.',
    'refinement': 'initial_correction_ms is the fixed-radius choice; correction_ms is the final choice. '
                  'refinement_ms is the selected radius; refinement_limit_ms is its period-dependent cap. '
                  'refinement_status records initial, expanded, small_gain, periodic_ambiguity, refinement_limit '
                  'or weak_peak_recovered. score_gain compares final and initial scores. stride_ms bounds '
                  'search, not timing truth; search_boundary marks a still-rising retained edge and '
                  'periodic_rejected a rejected alias proposal. rescue_status, rescue_correction_ms, '
                  'rescue_score, rescue_vote_fraction and rescue_windows describe fallback confirmation. '
                  'Windows may overlap and are not independent timing truth.',
}


def refinement_spec():
    """The same required refinement settings for all learned L/R audits."""
    return dict(refine_ms=int, max_refine_ms=int, min_score_gain=float, stride_fraction=float,
                alias_tolerance_ms=float, weak_score_max=float, rescue_max_ms=int,
                rescue_stride_fraction=float, rescue_min_score=float, rescue_min_windows=int,
                rescue_vote_fraction=float, rescue_vote_tolerance_ms=float)


def check_refinement(opt, grid_ms):
    """Validate the grid and bounds shared by the three trained-score audits."""
    if grid_ms != 10:
        raise SystemExit('config: data.grid_ms must be 10 (OpenGo grid and trained model)')
    if not (0 < opt['refine_ms'] <= opt['max_refine_ms'] and opt['min_score_gain'] >= 0
            and 0 < opt['stride_fraction'] < 0.5 and opt['alias_tolerance_ms'] >= 0
            and opt['refine_ms'] % grid_ms == opt['max_refine_ms'] % grid_ms == 0):
        raise SystemExit('config: invalid adaptive refinement bounds')
    if not (0 <= opt['weak_score_max'] < opt['rescue_min_score'] <= 1
            and opt['rescue_max_ms'] >= opt['max_refine_ms'] and opt['rescue_max_ms'] % grid_ms == 0
            and 0 < opt['rescue_stride_fraction'] < 0.5 and opt['rescue_min_windows'] >= 1
            and 0 < opt['rescue_vote_fraction'] <= 1 and opt['rescue_vote_tolerance_ms'] >= 0):
        raise SystemExit('config: invalid weak-peak fallback bounds')


def description(opt):
    """Settings-derived method text for reports and index notes."""
    return (f'Bounded adaptive search around 0/head/tail: initial radius ±{opt["refine_ms"]} ms; '
            f'expand rising boundaries up to {opt["max_refine_ms"]} ms and '
            f'{100 * opt["stride_fraction"]:g}% of the estimated stride, never below the initial radius. '
            f'Require raw score gain ≥{opt["min_score_gain"]:g}; reject whole/half-stride changes within '
            f'{opt["alias_tolerance_ms"]:g} ms. If the selected score is <{opt["weak_score_max"]:g}, '
            f'search across valleys within {opt["rescue_max_ms"]} ms and '
            f'{100 * opt["rescue_stride_fraction"]:g}% of a known stride; require score '
            f'≥{opt["rescue_min_score"]:g} and support from ≥{100 * opt["rescue_vote_fraction"]:g}% '
            f'of ≥{opt["rescue_min_windows"]} windows (residual ≤{opt["rescue_vote_tolerance_ms"]:g} ms). '
            'Selection uses model scores, not P(desync); no global wide-sweep maximization. '
            'After-correction scores are consistency checks, not independent timing validation.')


def diagnostics(row):
    """JSON-safe refinement fields, including a recording without a usable candidate."""
    from .alignfile import num
    result = {}
    for key in REFINEMENT_COLUMNS:
        value = row[key]
        if value is None or (not isinstance(value, str) and not np.isfinite(value)):
            result[key] = None
        elif key in ('search_boundary', 'periodic_rejected'):
            result[key] = bool(value)
        elif key in ('refinement_status', 'rescue_status'):
            result[key] = str(value)
        elif key == 'rescue_windows':
            result[key] = int(value)
        else:
            result[key] = num(value)
    return result


def caveats(takes):
    """Search diagnostics with identical meanings in every L/R alignment release."""
    from .alignfile import caveat
    return [
        caveat('adaptive expansion', [k for k, t in takes.items() if t['correction_ms'] is not None
                                      and t['correction_ms'] != t['initial_correction_ms']],
               'a bounded score-supported refinement changed the fixed-radius choice; this is not independent '
               'timing ground truth.', 'compare the initial/final markers and refinement diagnostics.'),
        caveat('weak local peak recovered', [k for k, t in takes.items()
                                              if t['refinement_status'] == 'weak_peak_recovered'],
               'a weak local peak was replaced by a stronger bounded alternative after per-window confirmation.',
               'inspect rescue diagnostics; overlapping windows are not independent clocks.'),
        caveat('rising search boundary', [k for k, t in takes.items() if t['search_boundary']],
               'the retained search edge is still rising; expansion was limited or had insufficient score gain.',
               'inspect the curve and refinement_status before using precise timing.'),
        caveat('periodic alternative rejected', [k for k, t in takes.items() if t['periodic_rejected']],
               'a proposed change was near a whole/half stride from the initial choice.',
               'inspect the retained correction and periodic ambiguity.'),
    ]


def near_periodic_shift(delta_ms, stride, tolerance_ms):
    """Whether a nonzero change is near a whole/half stride; same convention as the L/R training negatives."""
    if stride is None:
        return False
    half_ms = 500 * stride
    multiple = max(1, round(abs(delta_ms) / half_ms))
    return abs(abs(delta_ms) - multiple * half_ms) < tolerance_ms


def adaptive_correction(around, timing, grid_ms, options, period_ms, confirm=None):
    """Highest candidate score with a bounded, adaptive neighbourhood; no probability-based selection.

    Start at refine_ms around each of 0/head/tail. If the maximum is on an edge and the score continues
    rising just outside it, double the radius up to min(max_refine_ms, stride_fraction * period_ms).
    Keep the original choice unless the score gain reaches min_score_gain. Reject a change near a whole
    or half stride from the original choice. Very weak internal peaks may use a separately bounded full
    neighbourhood search, with a strong-score floor and mandatory per-window confirmation callback.
    Return diagnostics as well as the selected shift in rows.
    """
    initial = options['refine_ms'] // grid_ms
    cap_ms = options['max_refine_ms']
    if period_ms is not None:
        cap_ms = min(cap_ms, options['stride_fraction'] * period_ms)
    cap = max(initial, int(cap_ms // grid_ms))

    def peak(anchor, radius):
        got = around(anchor)
        if got is None:
            return None
        curve, center, half = got
        at = anchor - center + half
        lo, hi = max(0, at - radius), min(len(curve), at + radius + 1)
        if hi <= lo or not np.isfinite(curve[lo:hi]).all():
            return None
        values = curve[lo:hi]
        highest = float(np.max(values))
        # A flat peak retains the point nearest its anchor, instead of drifting to an arbitrary edge.
        tied = np.flatnonzero(np.isclose(values, highest, rtol=0, atol=1e-12)) + lo
        j = int(tied[np.argmin(np.abs(tied - at))])
        rising = False
        for edge, outside in ((lo, lo - 1), (hi - 1, hi)):
            if j == edge:
                rising |= (outside < 0 or outside >= len(curve) or not np.isfinite(curve[outside])
                           or curve[outside] > curve[j] + 1e-12)
        return dict(rows=int(center + j - half), score=float(curve[j]), radius=radius, boundary=bool(rising))

    base, extended = {}, {}
    for name, ms in (('as exported', 0), ('head', timing['start_off_ms']), ('tail', timing['end_off_ms'])):
        anchor = int(round(ms / grid_ms))
        selected = peak(anchor, initial)
        if selected is None:
            continue
        base[name] = selected
        radius = initial
        while selected['boundary'] and radius < cap:
            radius = min(cap, 2 * radius)
            wider = peak(anchor, radius)
            if wider is None:
                break
            selected = wider
        extended[name] = selected
    if not base:
        return None
    old = max(base.values(), key=lambda p: p['score'])
    proposal = max(extended.values(), key=lambda p: p['score'])
    changed = proposal['rows'] != old['rows']
    gain = proposal['score'] - old['score']
    periodic = changed and near_periodic_shift((proposal['rows'] - old['rows']) * grid_ms,
                                None if period_ms is None else period_ms / 1000,
                                options['alias_tolerance_ms'])
    accepted = changed and gain >= options['min_score_gain'] and not periodic
    selected, candidates = (proposal, extended) if accepted else (old, base)
    status = ('expanded' if accepted else 'periodic_ambiguity' if periodic else
              'small_gain' if changed else 'initial')
    if selected['boundary'] and selected['radius'] == cap:
        status = 'refinement_limit'
    rescue_status, rescue_rows, rescue_score = 'not_needed', None, None
    vote_fraction, vote_windows = None, 0
    if selected['score'] < options.get('weak_score_max', -np.inf):
        rescue_status = 'no_period' if period_ms is None else 'no_strong_peak'
        if period_ms is not None:
            rescue_cap = max(initial, int(min(options['rescue_max_ms'],
                                             options['rescue_stride_fraction'] * period_ms) // grid_ms))
            alternatives = {}
            for name, ms in (('as exported', 0), ('head', timing['start_off_ms']), ('tail', timing['end_off_ms'])):
                candidate = peak(int(round(ms / grid_ms)), rescue_cap)
                if candidate is not None:
                    alternatives[name] = candidate
            if alternatives:
                rescue = max(alternatives.values(), key=lambda p: p['score'])
                rescue_rows, rescue_score = rescue['rows'], rescue['score']
                alias = near_periodic_shift((rescue_rows - old['rows']) * grid_ms,
                                            period_ms / 1000, options['alias_tolerance_ms'])
                if rescue['score'] >= options['rescue_min_score']:
                    if alias:
                        rescue_status, periodic = 'periodic_ambiguity', True
                    elif rescue['boundary']:
                        rescue_status = 'search_boundary'
                    elif confirm is None:
                        rescue_status = 'unverified'
                    else:
                        check = confirm(rescue_rows)
                        vote_fraction, vote_windows = check['fraction'], check['n_windows']
                        rescue_status = check['reason']
                        if check['accepted']:
                            selected, candidates, cap = rescue, alternatives, rescue_cap
                            status = 'weak_peak_recovered'
    names = ' = '.join(name for name, p in candidates.items()
                       if abs(p['rows'] - selected['rows']) * grid_ms <= 20)
    return dict(correction_rows=selected['rows'], correction_ms=selected['rows'] * grid_ms, candidate=names,
                initial_correction_ms=old['rows'] * grid_ms, refinement_ms=selected['radius'] * grid_ms,
                refinement_limit_ms=cap * grid_ms, refinement_status=status,
                score_gain=float(selected['score'] - old['score']), stride_ms=period_ms,
                search_boundary=selected['boundary'], periodic_rejected=bool(periodic),
                rescue_status=rescue_status, rescue_correction_ms=None if rescue_rows is None else rescue_rows * grid_ms,
                rescue_score=rescue_score, rescue_vote_fraction=vote_fraction, rescue_windows=vote_windows)
