"""Reference-pair orchestration with explicit dataset decision support.

The estimator, identifiability, and merge/misfit rules live in fitting. Model
selection compares candidates on the intersection of their original decision masks.
Reporting support and each candidate's estimation samples remain independent.
After both members of a complementary pair are selected, reaccept_groups() may
re-open a rejected search candidate near an unpaired confirmed breakpoint of the
other member; the confirmed cut is the evidence, so the selection gates are not
re-run.
"""

from typing import NamedTuple

import numpy as np

from . import fitting, sigproc, params as P


class PairEvaluation(NamedTuple):
    correction: dict
    ncc: float
    times: np.ndarray
    reference: np.ndarray
    use: np.ndarray


class Selection(NamedTuple):
    tests: list
    breakpoints: list
    shifts: list
    best: PairEvaluation
    check: dict | None
    merged_breakpoints: list
    candidate_shifts: list | None = None
    clock: object = None
    refit: object = None
    compare: object = None
    finalize: object = None
    fps: float | None = None
    whole_shift: object = None


def evaluator(sensor, reference, fps, decision_use, *, use=None, ref_use=None,
              rates=None, sl=None, decision_valid=None, sensor_motion=None, prepared_reference=None,
              motion=None, locations=True):
    """A candidate-fit callback, retaining each candidate's existing decision mask.

    ``use`` and ``ref_use`` are independent estimation masks. ``decision_use``
    is the dataset's filter-edge-protected scoring window; optional ``decision_valid(times)``
    supplies additional validity on its native reference clock. A supplied
    ``prepared_reference`` already carries its construction and query masks;
    ``ref_use`` then applies to proposals and decision support, not to a new
    reference. Optional sensor_motion records physical evidence independently of normalization.
    """
    prepared = (sigproc.CubicReference.from_samples(reference, fps, ref_use).guard(edge_s=P.EDGE_S)
                if prepared_reference is None else prepared_reference)

    def fit(breakpoints, shifts):
        options = {} if sensor_motion is None else dict(sensor_motion=sensor_motion)
        corr = fitting.correct(sensor, reference, breakpoints, shifts, fps,
                               sl=sl, rates=rates, use=use, ref_use=ref_use,
                               reference=prepared, motion=motion, locations=locations, **options)
        tau = fitting.corrected_times(len(sensor), fps, corr)
        ref_at = prepared.at(tau)
        keep = decision_use & np.isfinite(ref_at).all(axis=1)
        keep &= prepared.query_valid(tau)
        if decision_valid is not None:
            keep &= decision_valid(tau)
        return PairEvaluation(corr, sigproc.ncc0(sensor[keep], ref_at[keep]), tau, ref_at, keep)
    return fit


def compare_candidates(sensor, fps, first, second, *, native_frame_origin=0):
    """Score both time mappings on identical original decision samples."""
    finite = lambda x: np.isfinite(x) if np.ndim(x) == 1 else np.isfinite(x).all(axis=1)
    common = first[4] & second[4] & finite(sensor) & finite(first[3]) & finite(second[3])
    count = int(common.sum())
    minimum = max(2, int(np.ceil(P.CP_MIN_COMMON_S * fps)))
    scores = [float('nan'), float('nan')]
    status = 'insufficient common support'
    if count >= minimum:
        with np.errstate(divide='ignore', invalid='ignore'):
            scores = [float(sigproc.ncc0(sensor[common], candidate[3][common]))
                      for candidate in (first, second)]
        status = 'ok' if np.isfinite(scores).all() else 'undefined common NCC'
    return dict(status=status, n_frames=len(sensor), fps=float(fps),
                native_frame_origin=int(native_frame_origin), minimum_frames=minimum,
                support_frames=count, support_duration_s=count / fps,
                support_runs=[[int(a), int(a + n)] for a, n in sigproc.runs(common)],
                candidate_frames=[int(first[4].sum()), int(second[4].sum())],
                own_support_ncc=[float(first[1]), float(second[1])], ncc=scores)


def select_candidates(tests, breakpoints, shifts, fit, *, sensor, fps, native_frame_origin=0,
                      compare=None, candidate_shifts=None, whole_shift=None):
    """Merge drift candidates, drop unidentified boundaries, and compare one-vs-many on common decision support.

    ``whole_shift(a, b)`` re-searches the constant integer lag of frames ``a:b``
    by real-pair NCC for every merged or one-segment refit; without it those
    refits keep the longer adjacent segment's fitted line at the merged centre.
    """
    if compare is None:
        compare = lambda first, second: compare_candidates(sensor, fps, first, second,
                                                           native_frame_origin=native_frame_origin)
    comparisons = []
    breakpoints, shifts, best = fitting.merge_drift(tests, breakpoints, shifts, fit,
                                                  compare=compare, comparisons=comparisons,
                                                  whole_shift=whole_shift)
    # merged_breakpoints keeps its drift-merge meaning; identifiability vetoes
    # are recorded separately in selection_comparisons.
    merged = list(breakpoints)
    breakpoints, shifts, best = fitting.identifiability_gate(tests, breakpoints, shifts, best, fit,
                                                          compare=compare, comparisons=comparisons,
                                                          whole_shift=whole_shift)
    breakpoints, shifts, best, check = fitting.misfit_check(tests, breakpoints, shifts, best, fit,
                                                         compare=compare, comparisons=comparisons,
                                                         whole_shift=whole_shift)
    if comparisons:
        best = PairEvaluation(dict(best[0], selection_comparisons=comparisons), *best[1:])
    return Selection(tests, breakpoints, shifts, best, check, merged,
                     candidate_shifts=candidate_shifts, whole_shift=whole_shift)


def fit_pair(sensor, reference, fps, decision_use, *, use=None, ref_use=None,
             rates=None, search_sl=None, fit_sl=None, decision_valid=None,
             sensor_motion=None, prepared_reference=None, motion=None,
             proposals=None, native_frame_origin=0, clock=None):
    """Shared reference-pair estimation and final candidate comparison.

    Dataset adapters supply clock conversions and original validity masks.
    Coarse proposals keep each candidate's own support. Identifiability vetoes
    use each fitted candidate's own diagnostics; only concrete map comparisons
    use their common decision samples. Every merged or one-segment fallback is
    anchored by a constant integer-lag NCC search over its interval.
    ``proposals`` permits an adapter to retain proposals for clock-specific output;
    a fourth item supplies the candidates' side lags. ``clock`` maps this pair's
    search time to the common time of its complementary pair (default identity).
    """
    fit = evaluator(sensor, reference, fps, decision_use, use=use, ref_use=ref_use,
                    rates=rates, sl=fit_sl, decision_valid=decision_valid,
                    sensor_motion=sensor_motion, prepared_reference=prepared_reference, motion=motion,
                    locations=False)
    details = []
    if proposals is None:
        proposals = fitting.find_breakpoints(sensor, reference, fps, sl=search_sl,
                                              use=use, ref_use=ref_use, details=details)
    else:
        proposals = tuple(proposals)
        if len(proposals) == 4:
            *proposals, details = proposals
        else:
            details = None
    compare = lambda first, second: compare_candidates(sensor, fps, first, second,
                                                       native_frame_origin=native_frame_origin)
    # Adapters supplying their own proposals may provide only the fit window.
    search_window = (search_sl if search_sl is not None else
                     fit_sl if fit_sl is not None else sigproc.breakpoint_scored(len(sensor), fps))

    def whole_shift(a, b):
        """The constant integer lag (ms) of frames ``a:b`` by real-pair NCC."""
        lo = max(int(a), int(search_window.start), 0)
        hi = min(int(b), int(search_window.stop), len(sensor))
        if hi - lo < 2:
            lo, hi = max(int(a), 0), min(int(b), len(sensor))
        if hi - lo < 2:
            return 0.
        return fitting.best_constant_shift(sensor, reference, fps, sl=slice(lo, hi),
                                           use=use, ref_use=ref_use)

    selected = select_candidates(*proposals, fit, sensor=sensor, fps=fps,
                                 native_frame_origin=native_frame_origin, compare=compare,
                                 candidate_shifts=details, whole_shift=whole_shift)

    def finalize(selection):
        selection.best.correction['breakpoint_locations'] = fitting.breakpoint_locations(
            sensor, reference, fps, selection.best.correction, sl=fit_sl, use=use,
            ref_use=ref_use, reference=prepared_reference)
        return selection

    selected = selected._replace(clock=clock, refit=fit, compare=compare, finalize=finalize,
                                 fps=float(fps))
    return finalize(selected)


def reaccept_groups(selections, *, groups, window_s):
    """Re-open rejected candidates beside an unpaired confirmed breakpoint of a paired member.

    ``selections`` maps a pair name to its Selection. Each group is a complementary
    pair (for example the left and right foot). In both directions, every confirmed
    breakpoint without a confirmed partner within ``window_s`` on the other member
    looks at the other member's final rejected tests in that window; the one with
    the largest residual removed is re-accepted. A pair without retained candidate
    shifts or refit callables is left unchanged. Returns a new mapping; inputs are
    not mutated.
    """
    out = dict(selections)
    window_s = float(window_s)
    if window_s <= 0:
        return out
    for group in groups:
        group = tuple(group)
        if len(group) != 2:
            raise ValueError('a reaccept group pairs exactly two names')
        for target, companion in (group, group[::-1]):
            if target not in out or companion not in out:
                continue
            selected, other = out[target], out[companion]
            if (selected.refit is None or selected.candidate_shifts is None
                    or selected.finalize is None or selected.fps is None):
                continue
            clock = selected.clock or (lambda t: t)
            companion_clock = other.clock or (lambda t: t)
            own = [clock(float(t)) for t, *_ in selected.breakpoints]
            forced, used = [], set()
            for ctime in (companion_clock(float(t)) for t, *_ in other.breakpoints):
                if any(abs(ctime - t) <= window_s for t in own):
                    continue
                options = []
                for i, (_, _, _, tb, gain, ok) in enumerate(selected.tests):
                    if gain is None or tb is None:
                        continue
                    gain = float(gain)
                    if ok or i in used or not np.isfinite(gain):
                        continue
                    distance = abs(clock(float(tb)) - ctime)
                    if distance <= window_s:
                        options.append((gain, distance, i))
                if not options:
                    continue
                _, _, i = min(options, key=lambda o: (-o[0], o[1], o[2]))
                used.add(i)
                forced.append(dict(test=i, companion_time_s=ctime, companion=companion))
                own.append(clock(float(selected.tests[i][3])))
            if not forced:
                continue
            comparisons = list(selected.best.correction.get('selection_comparisons', []))
            tests = [list(test) for test in selected.tests]
            tests, bps, shifts, best, check = fitting.reaccept(
                tests, selected.breakpoints, selected.shifts,
                selected.candidate_shifts, forced, selected.refit, selected.fps,
                compare=selected.compare, comparisons=comparisons,
                whole_shift=selected.whole_shift)
            if best is None:
                continue
            accepted = {float(c['candidate_time_s']) for c in comparisons if c.get('stage') == 'reaccept'}
            merged = [m for m in selected.merged_breakpoints
                      if not any(abs(float(m[0]) - t) < 0.5 / selected.fps for t in accepted)]
            selected = selected._replace(tests=tests, breakpoints=bps, shifts=shifts,
                                         best=best, check=check, merged_breakpoints=merged)
            out[target] = selected.finalize(selected)
    return out


def pair_result(selection, sensor, reference, fps, before_use, *, margin_use=None,
                ref_use=None, margin_sl=None, to_time=None, prepared_reference=None,
                normalization=None):
    """Common per-pair diagnostics, without changing either decision cohort."""
    corr, _, tau, ref_at, use = selection.best
    before_use = before_use & sigproc.decision_reference_support(reference, fps, ref_use)
    if to_time is None:
        t = np.arange(len(sensor)) / fps
        to_time = lambda values: np.interp(values, t, tau)
    return dict(corr, normalization=normalization, tests=selection.tests, breakpoints=selection.breakpoints, tau=tau, ref_at=ref_at,
                ncc=(sigproc.ncc0(sensor[before_use], reference[before_use]),
                     sigproc.ncc0(sensor[use], ref_at[use])),
                rms=(sigproc.rms(sensor[before_use], reference[before_use]),
                     sigproc.rms(sensor[use], ref_at[use])),
                margin=fitting.peak_margin(sensor, reference, corr, fps, sl=margin_sl,
                                           use=margin_use, ref_use=ref_use, reference=prepared_reference),
                check=fitting.residual_breakpoints(sensor, ref_at, use, fps, to_time))


def sensor_pair_masks(s, fps):
    """A sensor signal group's shared pair inputs: sensor, reference, decision and before masks."""
    sensor, reference = s['fitted'], s['fit_ref']
    scored = np.zeros(len(sensor), bool)
    scored[sigproc.scored(len(sensor), fps)] = True
    scored &= s['valid']
    before = scored & s['ref_valid']
    return sensor, reference, scored, before


def sensor_pair_selection(s, fps, *, clock=None):
    """The shared sensor-signal group's selection, before its result is built."""
    sensor, reference, scored, _ = sensor_pair_masks(s, fps)
    return fit_pair(sensor, reference, fps, scored, use=s['valid'], ref_use=s['ref_valid'],
                    prepared_reference=s.get('prepared_reference'), motion=s.get('motion'),
                    clock=clock)


def sensor_pair_result(s, fps, selection):
    """A sensor-signal group's diagnostics from an existing selection."""
    sensor, reference, scored, before = sensor_pair_masks(s, fps)
    prepared = s.get('prepared_reference')
    result = pair_result(selection, sensor, reference, fps, before,
                         margin_use=scored, ref_use=s['ref_valid'], prepared_reference=prepared,
                         normalization=s.get('normalization'))
    if 'raw_references' in s:
        result['ncc_channels'] = sigproc.channel_nccs(
            s['aligned'], s['raw_references'], selection.best.times, fps, before, selection.best.use)
    else:
        result['ncc_channels'] = sigproc.channel_nccs(
            s['aligned'], s['reference'], selection.best.times, fps, before, selection.best.use,
            ref_use=s['ref_valid'])
    return result


def fit_sensor_pair(s, fps):
    """Fit a per-foot pair on sensor frames with independent reference validity."""
    return sensor_pair_result(s, fps, sensor_pair_selection(s, fps))