"""L/R timing selection for a pre-trained alignment-score curve.

Supports the default common-support selection around valid 0/head/tail anchors (selection_mode: simple)
and the legacy bounded adaptive refinement (selection_mode: legacy). Only model scores select a
correction; classifier probabilities are diagnostics, never the search objective.
"""

import numpy as np

from .configspec import one_of

DEFAULTS = dict(selection_mode='simple', common_support_radius_ms=300,
    refine_ms=50, max_refine_ms=200, min_score_gain=.02, stride_fraction=.25,
    alias_tolerance_ms=40, weak_score_max=.1, rescue_max_ms=300, rescue_stride_fraction=.3,
    rescue_min_score=.5, rescue_min_windows=3, rescue_vote_fraction=.75, rescue_vote_tolerance_ms=30)

REFINEMENT_COLUMNS = ['initial_correction_ms', 'refinement_ms', 'refinement_limit_ms', 'refinement_status',
                      'score_gain', 'stride_ms', 'search_boundary', 'periodic_rejected', 'rescue_status',
                      'rescue_correction_ms', 'rescue_score', 'rescue_vote_fraction', 'rescue_windows',
                      'comparison_status', 'score_gain_status', 'selection_n_windows',
                      'selection_window_samples', 'score_source', 'baseline_unavailable',
                      'final_comparison_status', 'incomparable_candidate_count',
                      'rescue_prefilter_score', 'rescue_prefilter_status']

ALIGNMENT_MODEL = {
    'candidates': 'Consider three candidate anchors: 0 (as exported), +start_off_ms (head) and +end_off_ms (tail), '
                  'each with +/-common_support_radius_ms. Filter out any candidate anchor whose neighbourhood '
                  'yields no usable common-support windows, then score all remaining shift candidates on their '
                  'shared common windows (using the longest feasible window length down to data.min_window) and '
                  'select the shift maximising the mean alignment score (ties broken nearest zero). Probabilities '
                  'do not select corrections. Candidate names identify anchor peaks within 20 ms of the winner. '
                  'No global wide-sweep maximum.',
    'refinement': 'Under selection_mode=simple, correction_ms and initial_correction_ms both record the '
                  'common-support maximiser, refinement_ms and refinement_limit_ms record common_support_radius_ms, '
                  'and refinement_status is common_support. score_gain compares the selected shift against zero '
                  'on the common windows when zero lies in the search set. selection_n_windows and '
                  'selection_window_samples record the common-support cohort; diagnostic feature n_windows is '
                  'separate. Full evidence is in the selection-support artifact. Windows may overlap and are not '
                  'independent timing truth.',
}

LEGACY_ALIGNMENT_MODEL = {
    'candidates': 'Nominate on each shift own valid windows at +/-refine_ms around 0 (as exported), '
                  '+start_off_ms (head) and +end_off_ms (tail). No search-range common crop. '
                  'Starting from the exported map when computable, accept initial nominations in anchor order '
                  'only with positive score gain after both specific maps are rescored on common windows. '
                  'Grow only while the edge score is still rising, up to max_refine_ms and stride_fraction '
                  'of the estimated stride (never below the initial radius). Accept a changed correction only '
                  'with raw score gain >= min_score_gain; reject changes near whole/half strides '
                  '(alias_tolerance_ms). Probabilities do not select corrections. Candidate names identify '
                  'peaks within 20 ms of the winner. No global wide-sweep maximum.',
    'weak_peak_fallback': 'if the selected own-support raw score is below weak_score_max, nominate in complete neighbourhoods '
                          'of the original 0/head/tail anchors, including across valleys, bounded by '
                          'rescue_max_ms and rescue_stride_fraction of a known stride (at least refine_ms). '
                          'Recheck current weakness and proposal strength on their common windows. '
                          'Require score >= rescue_min_score, reject whole/half-stride jumps and still-rising '
                          'boundaries, then require at least rescue_min_windows and rescue_vote_fraction '
                          'support: each supporting window has score >= rescue_min_score at the proposal and '
                          'best residual within rescue_vote_tolerance_ms. No probability-based selection.',
    'refinement': 'initial_correction_ms is the pairwise-qualified fixed-radius choice; correction_ms is the final choice. '
                  'refinement_ms is the selected radius; refinement_limit_ms is its period-dependent cap. '
                  'refinement_status records initial, expanded, small_gain, periodic_ambiguity, refinement_limit '
                  'or weak_peak_recovered. score_gain compares final and initial scores. stride_ms bounds '
                  'search, not timing truth; search_boundary marks a still-rising retained edge and '
                  'periodic_rejected a rejected alias proposal. rescue_status, rescue_correction_ms, '
                  'rescue_score, rescue_vote_fraction and rescue_windows describe fallback confirmation. '
                  'comparison_status and score_gain_status record computability; selection_n_windows and '
                  'selection_window_samples describe the recorded common comparison. Diagnostic feature n_windows '
                  'is separate. Full per-shift and comparison evidence is in the selection-support artifact. '
                  'Windows may overlap and are not independent timing truth.',
}


def alignment_model(opt=None):
    """Return the alignment-file model metadata matching the configured selection_mode."""
    if opt is None or opt.get('selection_mode', 'simple') == 'simple':
        return ALIGNMENT_MODEL
    return LEGACY_ALIGNMENT_MODEL


def refinement_spec():
    """The same required refinement settings for all learned L/R audits."""
    return dict(selection_mode=one_of('simple', 'legacy'), common_support_radius_ms=int,
                refine_ms=int, max_refine_ms=int, min_score_gain=float, stride_fraction=float,
                alias_tolerance_ms=float, weak_score_max=float, rescue_max_ms=int,
                rescue_stride_fraction=float, rescue_min_score=float, rescue_min_windows=int,
                rescue_vote_fraction=float, rescue_vote_tolerance_ms=float)


def check_refinement(opt, grid_ms):
    """Validate the grid and bounds shared by the trained-score audits."""
    if grid_ms != 10:
        raise SystemExit('config: data.grid_ms must be 10 (OpenGo grid and trained model)')
    if opt.get('selection_mode') not in ('simple', 'legacy'):
        raise SystemExit('config: selection_mode must be simple or legacy')
    if opt['common_support_radius_ms'] <= 0 or opt['common_support_radius_ms'] % grid_ms != 0:
        raise SystemExit('config: invalid common_support_radius_ms')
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
    if opt.get('selection_mode', 'simple') == 'simple':
        return (f'Common-support search around valid 0/head/tail anchors: radius ±{opt["common_support_radius_ms"]} ms '
                'around each anchor whose neighbourhood admits usable common-support windows; all remaining shift '
                'candidates are scored on their shared common windows (using the longest feasible window length '
                'down to data.min_window) and the highest mean alignment score is selected. Selection uses model '
                'scores, not P(desync); no global wide-sweep maximization. After-correction scores are consistency '
                'checks, not independent timing validation.')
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
            'Coarse shifts retain their own valid windows; only specific final candidate comparisons use common windows. '
            'After-correction scores are consistency checks, not independent timing validation.')


def diagnostics(row):
    """JSON-safe refinement fields, including a recording without a usable candidate."""
    from .alignfile import num
    result = {}
    for key in REFINEMENT_COLUMNS:
        value = row.get(key)
        if value is None or (not isinstance(value, str) and not np.isfinite(value)):
            result[key] = None
        elif key in ('search_boundary', 'periodic_rejected', 'baseline_unavailable'):
            result[key] = bool(value)
        elif isinstance(value, str):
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
        caveat('incomparable candidate support', [k for k, t in takes.items()
                if 'incomparable' in str(t.get('comparison_status', ''))],
               'one or more proposed changes lacked a computable common-window comparison and were not accepted '
               'in those comparisons; other supported proposals may have been accepted. '
               'final_comparison_status records the final-versus-initial comparison.',
               'inspect the selection-support artifact; coarse proposals keep their own valid edge windows.'),
        caveat('limited comparison windows', [k for k, t in takes.items() if t.get('selection_n_windows') == 1],
               'the recorded comparison uses one valid model window; the finite candidate remains applied.',
               'inspect the actual window support; one window is not independent timing ground truth.'),
        caveat('exported baseline unavailable', [k for k, t in takes.items() if t.get('baseline_unavailable')],
               'the exported zero-shift model was uncomputable; the first computable anchor entered the comparison.',
               'inspect the candidate and observation support before interpreting the map.'),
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


def adaptive_correction(around, timing, grid_ms, options, period_ms, confirm=None, *, compare=None):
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
        if hi <= lo or not np.isfinite(curve[lo:hi]).any():
            return None
        values = curve[lo:hi]
        highest = float(np.nanmax(values))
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
    comparisons = []
    def common(first, second, stage):
        # Pure mathematical curve callers already supply one common objective.
        # Actual recording selection always supplies the observation-aware callback.
        result = (compare(first['rows'], second['rows'], stage=stage) if compare is not None else
                  dict(status='ok', scores=[first['score'], second['score']],
                       gain=second['score']-first['score'], n_windows=None, window_samples=None))
        comparisons.append(result)
        return result

    zero = peak(0, 0)
    baseline_unavailable = zero is None
    old = zero if zero is not None else next(iter(base.values()))
    old = dict(old, radius=initial)
    for name, proposal in base.items():
        if proposal['rows'] == old['rows']:
            old = proposal
            continue
        check = common(old, proposal, 'initial:'+name)
        check['accepted'] = check['status'] == 'ok' and check['gain'] > 0
        if check['accepted']:
            old = proposal

    selected, candidates = old, base
    periodic, attempted = False, False
    for name, proposal in extended.items():
        if proposal['rows'] == old['rows']:
            continue
        attempted = True
        alias = near_periodic_shift((proposal['rows']-old['rows'])*grid_ms,
                    None if period_ms is None else period_ms/1000, options['alias_tolerance_ms'])
        qualification = common(old, proposal, 'expansion qualification:'+name)
        periodic |= (alias and qualification['status'] == 'ok'
                     and qualification['gain'] >= options['min_score_gain'])
        qualified = (qualification['status'] == 'ok'
                     and qualification['gain'] >= options['min_score_gain'] and not alias)
        qualification['qualified'] = bool(qualified)
        if not qualified:
            continue
        challenge = common(selected, proposal, 'expansion selection:'+name)
        challenge['accepted'] = challenge['status'] == 'ok' and challenge['gain'] > 0
        if challenge['accepted']:
            selected, candidates = proposal, extended
    status = ('expanded' if selected['rows'] != old['rows'] else 'periodic_ambiguity' if periodic else
              'small_gain' if attempted else 'initial')
    if selected['boundary'] and selected['radius'] == cap:
        status = 'refinement_limit'
    rescue_status, rescue_rows, rescue_score = 'not_needed', None, None
    vote_fraction, vote_windows = None, 0
    prefilter_score = selected['score']
    prefilter_weak = prefilter_score < options.get('weak_score_max', -np.inf)
    if prefilter_weak:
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
                check_common = common(selected, rescue, 'rescue')
                rescue_score = check_common['scores'][1] if check_common['status'] == 'ok' else None
                if check_common['status'] != 'ok':
                    rescue_status = 'insufficient_common_support'
                elif check_common['scores'][0] >= options['weak_score_max']:
                    rescue_status = 'not_weak_on_common_support'
                elif check_common['scores'][1] >= options['rescue_min_score']:
                    rescue_score = check_common['scores'][1]
                    if alias:
                        rescue_status, periodic = 'periodic_ambiguity', True
                    elif rescue['boundary']:
                        rescue_status = 'search_boundary'
                    elif confirm is None:
                        rescue_status = 'unverified'
                    else:
                        check = (confirm(rescue_rows, check_common) if compare is not None else confirm(rescue_rows))
                        vote_fraction, vote_windows = check['fraction'], check['n_windows']
                        rescue_status = check['reason']
                        if check['accepted']:
                            check_common['accepted'] = True
                            selected, candidates, cap = rescue, alternatives, rescue_cap
                            status = 'weak_peak_recovered'
    names = ' = '.join(name for name, p in candidates.items()
                       if abs(p['rows'] - selected['rows']) * grid_ms <= 20)
    final_gain = common(old, selected, 'final versus initial')
    incomplete = any(c['status'] != 'ok' for c in comparisons)
    return dict(correction_rows=selected['rows'], correction_ms=selected['rows'] * grid_ms, candidate=names,
                initial_correction_ms=old['rows'] * grid_ms, refinement_ms=selected['radius'] * grid_ms,
                refinement_limit_ms=cap * grid_ms, refinement_status=status,
                score_gain=final_gain['gain'] if final_gain['status'] == 'ok' else None, stride_ms=period_ms,
                search_boundary=selected['boundary'], periodic_rejected=bool(periodic),
                rescue_status=rescue_status, rescue_correction_ms=None if rescue_rows is None else rescue_rows * grid_ms,
                rescue_score=rescue_score, rescue_vote_fraction=vote_fraction, rescue_windows=vote_windows,
                comparison_status='incomparable candidates retained' if incomplete else 'ok',
                score_gain_status=final_gain['status'], selection_n_windows=final_gain.get('n_windows'),
                selection_window_samples=final_gain.get('window_samples'),
                score_source='pairwise common windows' if compare is not None else 'supplied common objective',
                baseline_unavailable=bool(baseline_unavailable),
                final_comparison_status=final_gain['status'],
                incomparable_candidate_count=sum(c['status'] != 'ok' for c in comparisons),
                rescue_prefilter_score=prefilter_score,
                rescue_prefilter_status='own-support weak nomination' if prefilter_weak else 'own-support not weak')


def common_support_correction(score_common, timing, grid_ms, options, period_ms=None, *, has_support=None):
    """Filter 0/head/tail anchors to those whose r-neighbourhood has non-empty common support,
    then maximise the mean alignment score on the common support across all remaining shifts."""
    radius_ms = options['common_support_radius_ms']
    radius = radius_ms // grid_ms
    candidates = (('as exported', 0), ('head', timing['start_off_ms']), ('tail', timing['end_off_ms']))
    valid_anchors = []
    for name, ms in candidates:
        anchor = int(round(ms / grid_ms))
        shifts_a = anchor + np.arange(-radius, radius + 1, dtype=np.intp)
        if has_support is not None:
            ok = bool(has_support(shifts_a))
        else:
            probe = score_common(shifts_a)
            ok = probe['status'] == 'ok' and bool(np.isfinite(probe['scores']).all())
        if ok:
            valid_anchors.append((name, anchor))
    if not valid_anchors:
        return None
    omega = np.array(sorted({int(s) for _, anchor in valid_anchors for s in range(anchor - radius, anchor + radius + 1)}),
                     dtype=np.intp)
    eval_res = score_common(omega)
    if eval_res is None or eval_res.get('status') != 'ok':
        return None
    means = np.asarray(eval_res['scores'], dtype=float)
    if len(means) != len(omega) or not np.isfinite(means).all():
        return None
    highest = float(np.max(means))
    tied = np.flatnonzero(np.isclose(means, highest, rtol=0, atol=1e-12))
    j = int(tied[np.argmin(np.abs(omega[tied]))])
    selected_rows = int(omega[j])
    selected_score = float(means[j])
    anchor_peaks = {}
    for name, anchor in valid_anchors:
        mask = (omega >= anchor - radius) & (omega <= anchor + radius)
        sub_omega = omega[mask]
        sub_means = means[mask]
        sub_hi = float(np.max(sub_means))
        sub_tied = np.flatnonzero(np.isclose(sub_means, sub_hi, rtol=0, atol=1e-12))
        anchor_peaks[name] = int(sub_omega[sub_tied[np.argmin(np.abs(sub_omega[sub_tied] - anchor))]])
    names = ' = '.join(name for name, p_rows in anchor_peaks.items() if abs(p_rows - selected_rows) * grid_ms <= 20)
    omega_idx = {int(s): idx for idx, s in enumerate(omega)}
    has_zero = 0 in omega_idx
    score_gain = float(selected_score - means[omega_idx[0]]) if has_zero else None
    gain_status = 'ok' if has_zero else 'baseline_unavailable'
    return dict(correction_rows=selected_rows, correction_ms=selected_rows * grid_ms, candidate=names,
                initial_correction_ms=selected_rows * grid_ms, refinement_ms=radius_ms,
                refinement_limit_ms=radius_ms, refinement_status='common_support',
                score_gain=score_gain, stride_ms=period_ms,
                search_boundary=False, periodic_rejected=False,
                rescue_status='not_needed', rescue_correction_ms=None,
                rescue_score=None, rescue_vote_fraction=None, rescue_windows=0,
                comparison_status='ok',
                score_gain_status=gain_status, selection_n_windows=eval_res.get('n_windows'),
                selection_window_samples=eval_res.get('window_samples'),
                score_source=eval_res.get('score_source', 'global common windows'),
                baseline_unavailable=not has_zero,
                final_comparison_status=gain_status,
                incomparable_candidate_count=0,
                rescue_prefilter_score=selected_score,
                rescue_prefilter_status='not_applicable')
