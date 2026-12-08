"""Reference-pair orchestration with explicit dataset decision support.

The estimator, identifiability, and merge/misfit rules live in fitting. Model
selection compares candidates on the intersection of their original decision masks.
Reporting support and each candidate's estimation samples remain independent.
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
    best: tuple
    check: dict | None
    merged_breakpoints: list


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


def select_candidates(tests, breakpoints, shifts, fit, *, sensor, fps, native_frame_origin=0):
    """Merge drift candidates, drop unidentified boundaries, and compare one-vs-many on common decision support."""
    comparisons = []
    compare = lambda first, second: compare_candidates(sensor, fps, first, second,
                                                       native_frame_origin=native_frame_origin)
    breakpoints, shifts, best = fitting.merge_drift(tests, breakpoints, shifts, fit,
                                                  compare=compare, comparisons=comparisons)
    # merged_breakpoints keeps its drift-merge meaning; identifiability vetoes
    # are recorded separately in selection_comparisons.
    merged = list(breakpoints)
    breakpoints, shifts, best = fitting.identifiability_gate(tests, breakpoints, shifts, best, fit,
                                                          compare=compare, comparisons=comparisons)
    breakpoints, shifts, best, check = fitting.misfit_check(tests, breakpoints, shifts, best, fit,
                                                         compare=compare, comparisons=comparisons)
    if comparisons:
        best = PairEvaluation(dict(best[0], selection_comparisons=comparisons), *best[1:])
    return Selection(tests, breakpoints, shifts, best, check, merged)


def fit_pair(sensor, reference, fps, decision_use, *, use=None, ref_use=None,
             rates=None, search_sl=None, fit_sl=None, decision_valid=None,
             sensor_motion=None, prepared_reference=None, motion=None,
             proposals=None, native_frame_origin=0):
    """Shared reference-pair estimation and final candidate comparison.

    Dataset adapters supply clock conversions and original validity masks.
    Coarse proposals keep each candidate's own support. Identifiability vetoes
    use each fitted candidate's own diagnostics; only concrete map comparisons
    use their common decision samples.
    ``proposals`` permits an adapter to retain proposals for clock-specific output.
    """
    fit = evaluator(sensor, reference, fps, decision_use, use=use, ref_use=ref_use,
                    rates=rates, sl=fit_sl, decision_valid=decision_valid,
                    sensor_motion=sensor_motion, prepared_reference=prepared_reference, motion=motion,
                    locations=False)
    if proposals is None:
        proposals = fitting.find_breakpoints(sensor, reference, fps, sl=search_sl,
                                              use=use, ref_use=ref_use)
    selected = select_candidates(*proposals, fit, sensor=sensor, fps=fps,
                                 native_frame_origin=native_frame_origin)
    selected.best.correction['breakpoint_locations'] = fitting.breakpoint_locations(
        sensor, reference, fps, selected.best.correction, sl=fit_sl, use=use,
        ref_use=ref_use, reference=prepared_reference)
    return selected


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


def fit_sensor_pair(s, fps):
    """Fit a per-foot pair on sensor frames with independent reference validity."""
    sensor, reference = s['fitted'], s['fit_ref']
    scored = np.zeros(len(sensor), bool)
    scored[sigproc.scored(len(sensor), fps)] = True
    scored &= s['valid']
    before = scored & s['ref_valid']
    prepared = s.get('prepared_reference')
    selected = fit_pair(sensor, reference, fps, scored, use=s['valid'], ref_use=s['ref_valid'],
                        prepared_reference=prepared, motion=s.get('motion'))
    result = pair_result(selected, sensor, reference, fps, before,
                         margin_use=scored, ref_use=s['ref_valid'], prepared_reference=prepared,
                         normalization=s.get('normalization'))
    if 'raw_references' in s:
        result['ncc_channels'] = sigproc.channel_nccs(
            s['aligned'], s['raw_references'], selected.best.times, fps, before, selected.best.use)
    else:
        result['ncc_channels'] = sigproc.channel_nccs(
            s['aligned'], s['reference'], selected.best.times, fps, before, selected.best.use,
            ref_use=s['ref_valid'])
    return result
