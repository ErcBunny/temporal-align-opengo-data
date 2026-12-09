"""Candidate selection compares actual sample identities, with conservative undefined support."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

from audit_core import alignfile, fitting, pipeline, sigproc
from audit_core import params as P


@pytest.fixture(autouse=True)
def settings():
    with P.scope(dict(CP_MIN_COMMON_S=1., MERGE_MAX_STEP_MS=10., MERGE_MAX_NCC_LOSS=.002,
                      MIN_MISFIT_REMOVED=.1)):
        yield


def evaluation(sensor, reference, use, split, *, weak=(), rate_end=(), inactive=()):
    n, fps = len(sensor), 100.
    edges = [0, n // 2, n] if split else [0, n]
    segs = list(zip(edges[:-1], edges[1:]))
    corr = dict(segs=segs, centres=[(a + b - 1) / (2 * fps) for a, b in segs],
                offsets=[0.] * len(segs), rates=[0.] * len(segs), cut_times=[n / (2 * fps)] if split else [],
                active=[k not in inactive for k in range(len(segs))],
                motion_evidence=[dict(status='weak motion' if k in weak else 'ok')
                                 for k in range(len(segs))],
                rate_spans=[(0., 1., k in rate_end) for k in range(len(segs))])
    with np.errstate(divide='ignore', invalid='ignore'):
        ncc = sigproc.ncc0(sensor[use], reference[use])
    return pipeline.PairEvaluation(corr, ncc,
                                   np.arange(n) / fps, reference, use)


def test_misfit_rejects_sample_deletion_disguised_as_improvement():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(1000, 2))
    single_ref = x.copy()
    single_ref[700:] += rng.normal(size=(300, 2))
    segmented_ref = x + rng.normal(scale=.1, size=x.shape)
    full, short = np.ones(len(x), bool), np.arange(len(x)) < 700
    one = evaluation(x, single_ref, full, False)
    best = evaluation(x, segmented_ref, short, True)
    assert 1 - (1 - best.ncc) / (1 - one.ncc) > P.MIN_MISFIT_REMOVED
    events = []
    tests = [[0, None, None, 5., None, True]]
    cuts, _, chosen, check = fitting.misfit_check(tests, [(5.,)], [0., 0.], best, lambda *_: one,
        compare=lambda a, b: pipeline.compare_candidates(x, 100., a, b), comparisons=events)
    assert cuts == [] and chosen is one and not check['kept'] and not tests[0][5]
    assert check['single'] == 1. and check['segmented'] < 1.
    assert events[0]['support_frames'] == 700 and events[0]['support_runs'] == [[0, 700]]
    assert events[0]['candidate_frames'] == [1000, 700]


def test_fallback_shift_prefers_the_whole_interval_search():
    corr = dict(segs=[(0, 500), (500, 1000)], offsets=[5., 45.], rates=[100., 900.],
                centres=[2.5, 7.5])
    seen = []
    assert fitting.fallback_shift(
        corr, [0, 1], lambda a, b: (seen.append((a, b)), 12.5)[1]) == 12.5
    assert seen == [(0, 1000)]
    longest = max([0, 1], key=lambda k: corr['segs'][k][1] - corr['segs'][k][0])
    old = fitting.line_at(corr, longest, fitting.merged_centre(corr, [0, 1]))
    assert fitting.fallback_shift(corr, [0, 1], lambda a, b: float('nan')) == old


def test_identifiability_merge_researches_the_interval_lag():
    rng = np.random.default_rng(17)
    x = rng.normal(size=(1000, 2))
    use = np.ones(len(x), bool)
    best = evaluation(x, x.copy(), use, True, weak=(0,))
    one = evaluation(x, x.copy(), use, False)
    captured = []
    def fit(cuts, entering):
        captured.append((list(cuts), list(entering)))
        return one
    tests = [[0, None, None, 5., None, True]]
    cuts, shifts, chosen = fitting.identifiability_gate(
        tests, [(5.,)], [0., 0.], best, fit, comparisons=[],
        whole_shift=lambda a, b: 37.5)
    assert cuts == [] and shifts == [37.5] and chosen is one
    assert captured == [([], [37.5])]


def test_merge_drift_researches_the_interval_lag():
    rng = np.random.default_rng(19)
    x = rng.normal(size=(1000, 2))
    use = np.ones(len(x), bool)
    best = evaluation(x, x.copy(), use, True)
    merged = evaluation(x, x.copy(), use, False)
    def fit(cuts, entering):
        return best if cuts else merged
    cuts, shifts, chosen = fitting.merge_drift(
        [], [(5.,)], [0., 0.], fit, comparisons=[],
        whole_shift=lambda a, b: -12.5)
    assert cuts == [] and shifts == [-12.5] and chosen is merged


def test_misfit_single_segment_researches_the_interval_lag():
    rng = np.random.default_rng(23)
    x = rng.normal(size=(1000, 2))
    use = np.ones(len(x), bool)
    best = evaluation(x, x.copy(), use, True)
    one = evaluation(x, x.copy(), use, False)
    captured = []
    def fit(cuts, entering):
        captured.append(list(entering))
        return one
    tests = [[0, None, None, 5., None, True]]
    cuts, shifts, _, _ = fitting.misfit_check(
        tests, [(5.,)], [0., 0.], best, fit,
        compare=lambda a, b: dict(status='ok', ncc=[one.ncc, best.ncc]),
        whole_shift=lambda a, b: 21.)
    assert captured == [[21.]]
    if cuts == []:
        assert shifts == [21.]


@pytest.mark.parametrize('flags,reason', [
    ({'weak': (0,)}, 'weak motion'),
    ({'rate_end': (1,)}, 'rate plateau at grid end'),
    ({'inactive': (0,)}, 'inactive segment'),
])
def test_identifiability_rejects_a_boundary_with_an_unidentified_side(flags, reason):
    rng = np.random.default_rng(11)
    x = rng.normal(size=(1000, 2))
    use = np.ones(len(x), bool)
    best = evaluation(x, x.copy(), use, True, **flags)
    one = evaluation(x, x.copy(), use, False)
    tests = [[0, None, None, 5., None, True]]
    events = []
    cuts, _, chosen = fitting.identifiability_gate(
        tests, [(5.,)], [0., 0.], best, lambda *_: one,
        compare=lambda a, b: pipeline.compare_candidates(x, 100., a, b), comparisons=events)
    assert cuts == [] and chosen is one and not tests[0][5]
    assert events[-1]['stage'] == 'identifiability' and events[-1]['accepted']
    assert reason in events[-1]['reasons']['left'] + events[-1]['reasons']['right']


def test_identifiability_keeps_a_boundary_between_identified_segments():
    rng = np.random.default_rng(13)
    x = rng.normal(size=(1000, 2))
    use = np.ones(len(x), bool)
    best = evaluation(x, x.copy(), use, True)
    events = []
    cuts, _, chosen = fitting.identifiability_gate(
        [[0, None, None, 5., None, True]], [(5.,)], [0., 0.], best, lambda *_: None,
        comparisons=events)
    assert cuts == [(5.,)] and chosen is best and events == []


def test_select_candidates_runs_the_identifiability_gate():
    rng = np.random.default_rng(15)
    x = rng.normal(size=(1000, 2))
    use = np.ones(len(x), bool)
    best = evaluation(x, x.copy(), use, True, weak=(0,))
    best.correction['offsets'] = [0., -50.]
    one = evaluation(x, x.copy(), use, False)
    tests = [[0, None, None, 5., None, True]]
    selected = pipeline.select_candidates(tests, [(5.,)], [0., 0.],
        lambda cuts, shifts: best if cuts else one, sensor=x, fps=100.)
    assert selected.breakpoints == []
    assert selected.best.correction['segs'] == one.correction['segs']
    assert selected.best.ncc == one.ncc
    assert selected.merged_breakpoints == [(5.,)]
    assert [c['stage'] for c in selected.best.correction['selection_comparisons']] == ['identifiability']
    assert not tests[0][5]


def test_merge_does_not_reward_a_candidate_for_dropping_hard_samples():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(1000, 2))
    current_ref = x + rng.normal(scale=.01, size=x.shape)
    current_ref[700:] += rng.normal(size=(300, 2))
    merged_ref = x + rng.normal(scale=.1, size=x.shape)
    best = evaluation(x, current_ref, np.ones(len(x), bool), True)
    merged = evaluation(x, merged_ref, np.arange(len(x)) < 700, False)
    assert best.ncc - merged.ncc < P.MERGE_MAX_NCC_LOSS
    cuts = [(5.,)]
    events = []
    result, _, chosen = fitting.merge_drift([], cuts, [0., 0.], lambda b, _: best if b else merged,
        compare=lambda a, b: pipeline.compare_candidates(x, 100., a, b), comparisons=events)
    assert result == cuts and chosen is best
    assert events[0]['ncc'][0] - events[0]['ncc'][1] > P.MERGE_MAX_NCC_LOSS
    assert not events[0]['accepted']


@pytest.mark.parametrize('reason', ['insufficient common support', 'undefined common NCC'])
def test_incomparable_models_keep_current_segments(reason):
    rng = np.random.default_rng(7)
    x = rng.normal(size=(1000, 2))
    a, b = np.ones(len(x), bool), np.ones(len(x), bool)
    if reason == 'insufficient common support':
        a[600:] = False
        b[:550] = False
    else:
        x[:700] = 0.
        b[700:] = False
    best, one = evaluation(x, x.copy(), a, True), evaluation(x, x.copy(), b, False)
    events = []
    compare = lambda a, b: pipeline.compare_candidates(x, 100., a, b)
    cuts, _, chosen = fitting.merge_drift([], [(5.,)], [0., 0.], lambda b, _: best if b else one,
                                          compare=compare, comparisons=events)
    assert cuts == [(5.,)] and chosen is best and events[-1]['status'] == reason
    tests = [[0, None, None, 5., None, True]]
    cuts, _, chosen, check = fitting.misfit_check(tests, cuts, [0., 0.], best, lambda *_: one,
                                                compare=compare, comparisons=events)
    assert cuts == [(5.,)] and chosen is best and check['kept'] and tests[0][5]
    assert check['status'] == reason
    json.dumps(alignfile.finite(events), allow_nan=False)


@pytest.mark.parametrize('threshold', [0., .1])
def test_perfect_common_single_segment_rejects_unnecessary_splits(threshold):
    x = np.random.default_rng(9).normal(size=(1000, 2))
    use = np.ones(len(x), bool)
    one, best = evaluation(x, x.copy(), use, False), evaluation(x, x.copy(), use, True)
    with P.scope(dict(P.current()) | {'MIN_MISFIT_REMOVED': threshold}):
        cuts, _, chosen, check = fitting.misfit_check([], [(5.,)], [0., 0.], best, lambda *_: one,
            compare=lambda a, b: pipeline.compare_candidates(x, 100., a, b))
    assert cuts == [] and chosen is one and not check['kept']


@pytest.mark.parametrize('reason', ['insufficient common support', 'undefined common NCC'])
def test_underpressure_explains_incomparable_misfit(reason, capsys, monkeypatch):
    from audits.underpressure.report import misfit_text, print_summary, FEET, NEWTON_REFS
    from audit_core import figures
    summary = dict(misfit_removed=float('nan'), decision_metrics=dict(selection_comparisons=[
        dict(stage='misfit', status=reason, kept=True)]))
    text = misfit_text(summary)
    assert reason in text and 'current segments retained' in text
    assert 'nan%' not in text and 'misfit removed' not in text
    assert misfit_text(dict(misfit_removed=None)) == ''
    assert misfit_text(dict(misfit_removed=.25)) == ' misfit removed 25.0%'
    foot = dict(summary, candidates=[(1., 10.)], merged=[], keep=True, ncc=(.2, .8),
                rates=[0.], clock_rates=[0.], rate_widths=[1.])
    take = {f: foot for f in FEET} | {'Newton': {ref: (.2, .8) for ref in NEWTON_REFS}}
    monkeypatch.setattr(figures, 'NEWTON_LABELS', {ref: ref for ref in NEWTON_REFS})
    print_summary([('subject/take', None, take)])
    console = capsys.readouterr().out
    assert reason in console and 'nan%' not in console
    released = alignfile.finite(foot)
    assert released['misfit_removed'] is None
    assert released['decision_metrics']['selection_comparisons'][0]['status'] == reason


def _selection(tests, breakpoints, shifts, candidate_shifts, *, fps=100., n=1000, clock=None):
    """A Selection with the closures fit_pair() supplies, without running a fit."""
    calls = []

    def refit(cuts, entering):
        calls.append((list(cuts), list(entering)))
        edges = [0] + [int(round(float(t) * fps)) for t, *_ in cuts] + [n]
        segs = list(zip(edges[:-1], edges[1:]))
        corr = dict(segs=segs, cut_times=[float(t) for t, *_ in cuts],
                    offsets=[0.] * len(segs), rates=[0.] * len(segs),
                    centres=[(a + b - 1) / (2 * fps) for a, b in segs],
                    active=[True] * len(segs),
                    motion_evidence=[dict(status='ok') for _ in segs],
                    rate_spans=[(0., 1., False) for _ in segs])
        return pipeline.PairEvaluation(corr, 1., np.arange(n) / fps,
                                       np.zeros((n, 1)), np.ones(n, bool))

    best = refit(breakpoints, shifts)
    compare = lambda first, second: dict(status='ok', ncc=[1., 1.])
    return pipeline.Selection(tests, breakpoints, shifts, best, None, [],
                              candidate_shifts, clock, refit, compare,
                              lambda selected: selected, fps), calls


def _confirmed(t, *, fps=100.):
    return pipeline.Selection([], [(float(t), 0., 0., 1.)], [0.], None, None, [],
                              None, None, None, None, None, fps), []


def test_reaccept_accepts_the_strongest_rejected_candidate_within_window():
    tests = [[0, None, None, 3.2, .4, False], [0, None, None, 5.2, .6, False]]
    selected, calls = _selection(tests, [], [0.], [(0, 10), (2, 3)])
    companion, _ = _confirmed(5.0)
    out = pipeline.reaccept_groups({'L_Foot': selected, 'R_Foot': companion},
                                   groups=[('L_Foot', 'R_Foot')], window_s=1.)
    target = out['L_Foot']
    assert [b[0] for b in target.breakpoints] == [5.2]
    assert target.shifts == [20., 30.]
    assert target.breakpoints[0][3] == .6
    assert target.tests[1][5] and not target.tests[0][5]
    assert not tests[1][5]
    assert any(call[0] == target.breakpoints for call in calls)
    assert target.best.correction['selection_comparisons'][0]['stage'] == 'reaccept'
    assert target.best.correction['selection_comparisons'][0]['companion'] == 'R_Foot'
    assert target.best.correction['selection_comparisons'][-1]['forced']
    assert target.check['kept'] and target.check.get('forced')


def test_reaccept_selects_largest_residual_removed_then_nearest():
    tests = [[0, None, None, 5.1, .2, False], [0, None, None, 5.4, .7, False],
             [0, None, None, 5.45, .7, False]]
    selected, _ = _selection(tests, [], [0.], [(0, 1), (2, 3), (4, 5)])
    companion, _ = _confirmed(5.0)
    out = pipeline.reaccept_groups({'L_Foot': selected, 'R_Foot': companion},
                                   groups=[('L_Foot', 'R_Foot')], window_s=1.)
    assert [b[0] for b in out['L_Foot'].breakpoints] == [5.4]
    assert out['L_Foot'].tests[1][5] and not out['L_Foot'].tests[0][5] and not out['L_Foot'].tests[2][5]


def test_reaccept_ignores_candidates_outside_the_window_and_paired_cuts():
    tests = [[0, None, None, 5.2, .6, False]]
    selected, calls = _selection(tests, [], [0.], [(0, 1)])
    far, _ = _confirmed(8.0)
    out = pipeline.reaccept_groups({'L_Foot': selected, 'R_Foot': far},
                                   groups=[('L_Foot', 'R_Foot')], window_s=1.)
    assert out['L_Foot'].breakpoints == [] and not tests[0][5]
    paired, calls = _selection(tests, [(4.5, 0., 0., .1)], [0., 0.], [(0, 1)])
    near, _ = _confirmed(5.0)
    out = pipeline.reaccept_groups({'L_Foot': paired, 'R_Foot': near},
                                   groups=[('L_Foot', 'R_Foot')], window_s=1.)
    assert out['L_Foot'].breakpoints == [(4.5, 0., 0., .1)] and not tests[0][5]


def test_reaccept_maps_each_pair_onto_the_common_clock():
    tests = [[0, None, None, 105.2, .6, False]]
    selected, _ = _selection(tests, [], [0.], [(0, 1)], clock=lambda t: t - 100.)
    companion, _ = _confirmed(5.0)
    out = pipeline.reaccept_groups({'L_Foot': selected, 'R_Foot': companion},
                                   groups=[('L_Foot', 'R_Foot')], window_s=1.)
    assert [b[0] for b in out['L_Foot'].breakpoints] == [105.2]


def test_reaccept_does_not_insert_one_candidate_twice():
    tests = [[0, None, None, 5.2, .6, False]]
    selected, _ = _selection(tests, [], [0.], [(0, 1)])
    companion = pipeline.Selection([], [(5.0, 0., 0., 1.), (5.6, 0., 0., 1.)], [0., 0., 0.],
                                   None, None, [], None, None, None, None, None, 100.)
    out = pipeline.reaccept_groups({'L_Foot': selected, 'R_Foot': companion},
                                   groups=[('L_Foot', 'R_Foot')], window_s=1.)
    assert len(out['L_Foot'].breakpoints) == 1
