"""Actual-read validity, coarse edge retention and pairwise L/R decisions."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
torch = pytest.importorskip('torch')
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_core import opengo
from audit_core.lr_score import Scorer, DiagnosticMatrix, features
from audit_core.lr_support import WindowSource, SelectionSupport
from audit_core.lr_refine import adaptive_correction

CFG = dict(data=dict(min_window=4), session=dict(n_windows=3, span_ms=20),
           activity=dict(min_force_std_n=0., min_onsets=0))


class Echo:
    def query_seq(self, x):
        assert torch.isfinite(x).all() and x.abs().max() < 1.e6
        return F.normalize(x, dim=1)

    key_seq = query_seq


def scorer(window=8):
    value = Scorer.__new__(Scorer)
    value.T, value.device, value.model = window, 'cpu', Echo()
    value.mean, value.std = torch.zeros(6), torch.ones(6)
    return value


def arrays(n=40):
    rng = np.random.default_rng(41)
    left = 2+rng.normal(size=(n, 6))
    return left, left.copy()


def test_proposals_keep_own_edges_and_are_invariant_to_search_radius():
    left, right = arrays()
    own = SelectionSupport(scorer(), left, right, None, CFG)
    first = own.proposals([4])[0]
    assert first.window == 8 and first.starts.tolist() == [0, 14, 28]
    # A full +/-12 rectangle would drop both these useful edge windows.
    wide = own.proposals(np.arange(-12, 13))
    after = wide[16]
    assert after.metadata() == first.metadata()
    fresh = SelectionSupport(scorer(), left, right, None, CFG).proposals(np.arange(-12, 13))[16]
    assert fresh.metadata() == first.metadata()  # not merely hidden by caching
    assert own.proposals([35])[0].window == 5  # window depends on this lag only


def test_right_missing_samples_do_not_veto_healthy_left_or_other_lags():
    left, right = arrays()
    bad = np.zeros((40, 2), bool); bad[27, 1] = True
    right[27] = 1.e9  # finite processing fill; the model must never read it
    source = WindowSource(left, right, bad, CFG, 8)
    assert source.eligible([18], 8, -5).tolist() == [True]
    assert source.eligible([18], 8, 5).tolist() == [False]
    values = scorer().score_windows(source, 8, np.array([18]), np.array([-5, 5]), np.ones((1, 2), bool))
    assert np.isfinite(values[0, 0]) and np.isnan(values[0, 1])


def test_diagnostic_bad_cell_does_not_delete_window_at_other_shifts():
    left, right = arrays()
    bad = np.zeros((40, 2), bool); bad[7:12, 1] = True  # 5 bad frames: [3,11) keeps 4 clean steps; [4,12) keeps 3 < min_window
    right[7:12] = 1.e9
    matrix = scorer().diagnostic(left, right, 3, CFG, bad=bad)
    assert matrix.starts[0] == 3
    assert np.isfinite(matrix.values[0, 3])  # right window [3,11): 4 clean steps == min_window
    assert np.isnan(matrix.values[0, 4])     # right window [4,12): 3 clean steps < min_window


def test_diagnostic_rf_masking_has_zero_gap_leakage_and_common_narrow_steps():
    from audit_core.lr_model import MoCoV3, receptive_field
    cfg = dict(
        data=dict(channels=['f', 'ax', 'ay', 'az', 'cx', 'cy'], grid_ms=10, window_samples=128, min_window=32),
        model=dict(backbone='cnn', in_channels=6, hidden=8, depth=5, proj_dim=4, pred_dim=8, momentum=.99, temperature=.2),
        activity=dict(min_force_std_n=0., min_onsets=0),
        session=dict(n_windows=3, span_ms=20),
    )
    torch.manual_seed(7)
    model = MoCoV3(cfg).eval()
    assert model.receptive_field() == (2, 27)
    assert receptive_field(model.backbone_q) == (2, 27)
    sc = Scorer.__new__(Scorer)
    sc.T, sc.device, sc.model = 128, 'cpu', model
    sc.mean, sc.std = torch.zeros(6), torch.ones(6)

    rng = np.random.default_rng(11)
    left = rng.normal(size=(200, 6))
    right = left.copy()
    bad = np.zeros((200, 2), bool)
    bad[90:96, 1] = True  # isolated 6-frame right gap; RF +/-27 leaves > 16 clean steps in a 128-frame window
    right_alt = right.copy()
    right_alt[90:96] = 1.e5

    mat1 = sc.diagnostic(left, right, 4, cfg, bad=bad)
    mat2 = sc.diagnostic(left, right_alt, 4, cfg, bad=bad)
    assert mat1.values is not None and np.isfinite(mat1.values).all()
    np.testing.assert_allclose(mat1.values, mat2.values, atol=1e-6, rtol=0)

    # Narrow-slice feature must average only the common clean steps across [shift-inner, shift+inner].
    feat1 = mat1.feature(0, 2, 10)
    feat2 = mat2.feature(0, 2, 10)
    assert feat1['feature_status'] == 'ok' and feat1['n_windows'] == len(mat1.starts)
    for k in ('s0', 'sbest', 'abs_best_ms', 'sharp', 'best_ms'):
        assert feat1[k] == pytest.approx(feat2[k], abs=1e-6)
    common_m = mat1.step_masks[:, 2:7, :].all(axis=1)
    expected_curve = np.mean([mat1.step_dots[w, 2:7, :][:, common_m[w]].mean(axis=1) for w in range(len(mat1.starts))], axis=0)
    expected = features(expected_curve, 0, 2, 10)
    for k in expected:
        assert feat1[k] == pytest.approx(expected[k], abs=1e-6)


def test_reader_preserves_healthy_foot_values_and_side_specific_missingness(monkeypatch):
    n = 24
    frame = pd.DataFrame({'time': np.arange(n)/100})
    for side in ('left', 'right'):
        for j, column in enumerate(opengo.txt_columns(side)):
            frame[column] = np.arange(n)**2+j+1.
    frame.loc[6:11, opengo.txt_columns('right')] = np.nan
    original_left = frame[opengo.txt_columns('left')].to_numpy().copy()
    monkeypatch.setattr(opengo, 'parse', lambda _: (frame, []))
    left, right, bad, info = opengo.read_export('synthetic.txt', 5, {})
    np.testing.assert_array_equal(left, original_left)
    assert bad.shape == (n, 2) and not bad[:, 0].any()
    assert bad[6:12, 1].all() and bad[:, 1].sum() == 6
    assert info['long_gap_rows'] == 6 and np.isfinite(right).all()


def test_specific_common_comparison_can_use_one_window_and_retains_proposals():
    left, right = arrays(12)
    support = SelectionSupport(scorer(12), left, right, None, CFG)
    own = support.proposals([0, 1])
    before = [c.metadata() for c in own]
    result = support.compare(0, 1)
    assert result['status'] == 'ok' and result['n_windows'] == 1
    assert result['window_samples'] == 11
    assert [c.metadata() for c in support.proposals([0, 1])] == before


@pytest.mark.parametrize('shifts', [(3, 7), (-7, -3), (-5, 6)])
def test_pairwise_bounds_are_valid_for_both_windows(shifts):
    left, right = arrays(20)
    source = WindowSource(left, right, None, CFG, 18)
    window, starts = source.plan(shifts)
    assert len(starts)
    for shift in shifts:
        assert source.eligible(starts, window, shift).all()


def test_features_intersect_only_the_actual_head_slice():
    values = np.array([[0., .2, .5, .8, 1.], [np.nan, .3, .6, .9, 1.]])
    matrix = DiagnosticMatrix(values, np.array([3, 20]), 8, 0, 2)
    result = matrix.feature(0, 1, 10)
    assert result['n_windows'] == 2  # NaN outside this slice is irrelevant
    expected = features(values[:, 1:4].mean(axis=0), 0, 1, 10)
    for key in expected:
        assert result[key] == pytest.approx(expected[key])
    matrix.values[:, 2] = np.nan
    assert matrix.feature(0, 1, 10)['feature_status'] == 'unavailable'


def test_initial_candidate_uses_common_scores_and_has_no_new_gain_floor():
    x = np.arange(-20, 21)
    curve = .7*np.exp(-x*x/3)+.9*np.exp(-(x-10)**2/3)
    around = lambda _: (curve, 0, 20)
    options = dict(refine_ms=20, max_refine_ms=20, min_score_gain=.02,
                   stride_fraction=.25, alias_tolerance_ms=40)
    timing = dict(start_off_ms=100, end_off_ms=100)
    def compare(before, after, *, stage):
        gain = 0. if before == after else .001 if after == 10 else -.001
        return dict(status='ok', scores=[.7, .7+gain], gain=gain, n_windows=1, window_samples=4)
    result = adaptive_correction(around, timing, 10, options, None, compare=compare)
    assert result['initial_correction_ms'] == result['correction_ms'] == 100
    assert result['selection_n_windows'] == 1
    def incomparable(*args, **kwargs):
        return dict(status='insufficient common support', scores=[None, None], gain=None, n_windows=0)
    kept = adaptive_correction(around, timing, 10, options, None, compare=incomparable)
    assert kept['correction_ms'] == 0
    assert 'incomparable' in kept['comparison_status']


def test_device_policy_respects_cpu_even_on_a_cuda_host(monkeypatch):
    from audit_core.device import resolve
    monkeypatch.setenv('AUDIT_DEVICE', 'cpu')
    assert resolve(cuda_available=True, mps_available=True) == 'cpu'
    assert resolve('cuda', cuda_available=True, mps_available=True) == 'cuda'
    assert resolve('cuda:1', cuda_available=True, mps_available=True) == 'cuda:1'
    assert resolve('mps', cuda_available=True, mps_available=True) == 'mps'
    monkeypatch.setenv('AUDIT_DEVICE', 'cuda')
    assert resolve(cuda_available=False, mps_available=True) == 'cpu'
    monkeypatch.setenv('AUDIT_DEVICE', 'mps')
    assert resolve(cuda_available=True, mps_available=False) == 'cpu'
    assert resolve(cuda_available=False, mps_available=True) == 'mps'
    monkeypatch.setenv('AUDIT_DEVICE', 'auto')
    assert resolve(cuda_available=True, mps_available=True) == 'cuda'
    assert resolve(cuda_available=False, mps_available=True) == 'mps'
    assert resolve(cuda_available=False, mps_available=False) == 'cpu'


@pytest.mark.parametrize('review', [
    dict(flags=['known wrong correction (manual negative control; device attribution undetermined)']),
    dict(review_verdict=dict(status='known_wrong_correction', device_attribution='undetermined'))])
def test_explicit_negative_is_excluded_before_data_read_even_with_high_ncc(monkeypatch, review):
    from lr_train import corpus
    pair = dict(segments=[dict(start_frame=0, end_frame=100)], flags=[], ncc=dict(corrected=.999))
    take = dict(review, feet={f: pair for f in ('L_Foot', 'R_Foot')}, status=dict(label='corrected'))
    monkeypatch.setitem(corpus.READERS, 'wgpd', lambda *args: pytest.fail('negative data must not be read'))
    runs, reason = corpus.take_runs({}, 'wgpd', 'known-control', take)
    assert runs == [] and 'known-wrong' in reason
    from audit_core.evidence import positive_exclusion
    assert positive_exclusion(dict(flags=['walkway disagrees'], pid='same participant')) is None


def test_sparse_window_scoring_matches_local_cuda():
    if not torch.cuda.is_available():
        pytest.skip('CUDA unavailable for local learned-model window parity')
    left, right = arrays()
    bad = np.zeros((40, 2), bool); bad[20:23, 1] = True
    source = WindowSource(left, right, bad, CFG, 8)
    starts, shifts = np.array([2, 10, 24]), np.array([-2, 0, 5])
    valid = np.column_stack([source.eligible(starts, 8, s) for s in shifts])
    cpu = scorer().score_windows(source, 8, starts, shifts, valid)
    gpu = scorer(); gpu.device = 'cuda'; gpu.mean = gpu.mean.cuda(); gpu.std = gpu.std.cuda()
    cuda = gpu.score_windows(source, 8, starts, shifts, valid)
    np.testing.assert_allclose(cpu, cuda, atol=2.e-7, equal_nan=True)



def test_coarse_confirmation_requires_a_finite_local_peak_and_tolerance():
    left, right = arrays(40)
    cfg = dict(CFG, data=dict(CFG['data'], grid_ms=10))

    class Fixed:
        T = 8
        def __init__(self, rows):
            self.rows = np.asarray(rows, float)
        def score_windows(self, source, window, starts, shifts, valid):
            return self.rows[:, :len(shifts)]

    options = dict(rescue_min_windows=1, rescue_vote_fraction=.5,
                   rescue_min_score=.8, rescue_vote_tolerance_ms=10)
    comparison = dict(shifts=[0, 0], starts=[0, 14, 28], window_samples=8)
    rows = lambda value: [value for _ in range(3)]
    accepted = SelectionSupport(Fixed(rows([0., .2, .9, .2, 0.])), left, right, None, cfg)
    result = accepted.confirm(comparison, options)
    assert result['accepted'] and result['fraction'] == 1. and result['reason'] == 'accepted'
    # A peak away from the proposal cannot vote, even when its own score is high.
    off_peak = SelectionSupport(Fixed(rows([.2, .4, .6, .8, .9])), left, right, None, cfg)
    result = off_peak.confirm(comparison, options)
    assert not result['accepted'] and result['fraction'] == 0. and result['reason'] == 'window_disagreement'
    # A lone finite cell cannot establish where the peak is.
    sparse = SelectionSupport(Fixed([[np.nan, np.nan, .95, np.nan, np.nan]]*3), left, right, None, cfg)
    assert sparse.confirm(comparison, options)['reason'] == 'window_disagreement'
    # Agreement at a cell outside the vote tolerance is still a disagreement.
    far = SelectionSupport(Fixed(rows([.95, .85, .8, .7, .6])), left, right, None, cfg)
    assert far.confirm(comparison, options)['reason'] == 'window_disagreement'
    # Too few usable windows is a separate reason.
    short = SelectionSupport(Fixed(rows([0., .2, .9, .2, 0.])), left, right, None, cfg)
    assert short.confirm(dict(comparison, starts=[]), options)['reason'] == 'insufficient_windows'


def test_onsets_ignore_bridged_gap_fills():
    from audit_core.lr_windows import onsets
    force = np.zeros(200)
    for a in (10, 50, 90, 170):
        force[a:a+10] = 100.
    valid = np.ones(len(force), bool)
    valid[110:150] = False
    force[110:150] = 1.e9  # a bridged long gap must not define the loading range
    assert onsets(force)[110]  # the fill's rising edge is a spurious onset
    robust = onsets(force, valid)
    assert robust.sum() == 4 and not robust[~valid].any()
    # Loading held above the middle across the gap: revalidation is not an onset.
    sustained = np.full(400, 30.)
    sustained[100:150] = 100.
    sustained[200:300] = 100.
    held = np.ones(400, bool)
    held[150:200] = False
    assert onsets(sustained, held)[100] and not onsets(sustained, held)[200]


def test_channel_nccs_accepts_series_and_cubic_references():
    """Datasets with prepared raw references and with plain series share one NCC definition."""
    from audit_core import sigproc
    rng = np.random.default_rng(3)
    n, fps = 160, 10.
    ref = {'acc': rng.normal(size=n), 'angvel': rng.normal(size=n)}
    aligned = {c: rng.normal(size=n) for c in ref}
    tau = np.arange(n)/fps + .037
    use0, use = np.ones(n, bool), np.ones(n, bool)
    use[70] = False
    plain = sigproc.channel_nccs(aligned, ref, tau, fps, use0, use)
    cubic = sigproc.channel_nccs(aligned,
        {c: sigproc.CubicReference.from_samples(ref[c], fps) for c in ref}, tau, fps, use0, use)
    for c in ref:
        np.testing.assert_allclose(plain[c], cubic[c], rtol=0, atol=1e-12)


def test_large_correction_feature_rectangle_keeps_narrow_slice_edges(monkeypatch):
    from audit_core import lr_refine, lr_score
    left, right = arrays()
    cfg = dict(CFG, data=dict(CFG['data'], grid_ms=10))
    monkeypatch.setattr(lr_refine, 'adaptive_correction', lambda *a, **kw: {'correction_rows': 10})
    monkeypatch.setattr(lr_score, 'stride_ms', lambda *a: None)
    best, access, half = lr_score.refinement({'ours': scorer()}, left, right, None, {}, cfg,
        dict(selection_mode='legacy', max_refine_ms=40, rescue_max_ms=60), {}, 3)
    matrix = access.matrix('ours', best['correction_rows'])
    assert half == matrix.half == 2
    assert matrix.starts[-1]+matrix.window+10+matrix.half == len(right)
    feature = matrix.feature(10, 2, 10)
    assert feature['used_span_ms'] == 20 and feature['n_windows'] == len(matrix.starts)


def test_reader_origin_uses_completed_grid_after_omitted_rows(monkeypatch):
    frame = pd.DataFrame({'time': [1., 1.01, 1.03, 1.04, 1.05, 1.06, 1.07]})
    for side in ('left', 'right'):
        for j, col in enumerate(opengo.txt_columns(side)):
            frame[col] = np.arange(len(frame))+j+1.
    frame.loc[:1, opengo.txt_columns('right')] = np.nan
    monkeypatch.setattr(opengo, 'parse', lambda _: (frame, []))
    left, right, bad, info = opengo.read_export('synthetic.txt', 5, {})
    assert info['omitted_rows'] == 1 and info['trim_frame'] == 3
    assert info['t0_s'] == pytest.approx(1.03)  # raw row 2, completed-grid frame 3
    assert info['duration_s'] == pytest.approx(.05)


def test_selection_support_common_filtering_and_evaluation():
    left, right = arrays(20)
    cfg = dict(CFG, data=dict(CFG['data'], grid_ms=10))
    support = SelectionSupport(scorer(8), left, right, None, cfg)
    assert support.has_common_support(np.array([-2, -1, 0, 1, 2]))
    assert not support.has_common_support(np.array([25, 26, 27]))
    ev = support.evaluate_common(np.array([-1, 0, 1]))
    assert ev['status'] == 'ok' and ev['n_windows'] == 3 and len(ev['scores']) == 3
    assert len(support.metadata()['common_evaluations']) == 1


def test_plan_max_window_finds_longest_feasible_without_halving():
    left, right = arrays(20)
    bad = np.zeros((20, 2), bool)
    bad[6, 1] = True  # leaves [7, 20) = 13 frames, or at shift [-1, 1] leaves [8, 19) = 11 frames (< 12)
    source = WindowSource(left, right, bad, CFG, 14)
    w_halve, s_halve = source.plan([-1, 1], shrink='halve')
    w_max, s_max = source.plan([-1, 1], shrink='max')
    assert w_halve == 7 and len(s_halve)
    assert w_max == 11 and len(s_max)
    support = SelectionSupport(scorer(14), left, right, bad, CFG)
    ev = support.evaluate_common(np.array([-1, 0, 1]))
    assert ev['status'] == 'ok' and ev['window_samples'] == 11

