"""Bounded adaptive L/R timing refinement for a pre-trained alignment-score curve.

Only model scores select a correction. Classifier probabilities are diagnostics, never the search objective.
The initial 0/head/tail hypotheses remain the anchors; expansion is bounded by gait period and score gain.
"""

import numpy as np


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
