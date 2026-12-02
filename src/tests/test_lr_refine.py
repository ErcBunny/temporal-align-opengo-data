"""Synthetic timing and ambiguity regressions for adaptive L/R correction: python src/tests/test_lr_refine.py."""

import os
import sys
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from audit_core.lr_refine import adaptive_correction, common_support_correction

OPTIONS = dict(refine_ms=50, max_refine_ms=200, min_score_gain=0.02,
               stride_fraction=0.25, alias_tolerance_ms=40)
SHIFTS = np.arange(-1000, 1001, 10)


def gaussian(center, width, height=1.0):
    return height * np.exp(-0.5 * ((SHIFTS - center) / width) ** 2)


def select(curve, head=0, tail=0, period=1000):
    return adaptive_correction(lambda anchor: (curve, 0, len(SHIFTS) // 2),
                               dict(start_off_ms=head, end_off_ms=tail), 10, OPTIONS, period)


def test_boundary_peak_recovery():
    result = select(gaussian(120, 40))
    assert result['initial_correction_ms'] == 50
    assert result['correction_ms'] == 120
    assert result['refinement_status'] == 'expanded' and not result['search_boundary']
    assert result['score_gain'] > 0.5
    # Already interior: no expansion or artificial movement.
    result = select(gaussian(20, 30))
    assert result['correction_ms'] == result['initial_correction_ms'] == 20
    assert result['refinement_ms'] == 50


def test_period_limit_and_alias_rejection():
    result = select(gaussian(120, 40), period=400)
    assert result['refinement_limit_ms'] == 100
    assert result['correction_ms'] == 100 and result['search_boundary']
    assert result['refinement_status'] == 'refinement_limit'
    # A more distant half-stride peak becomes visible only after expanding another anchor.
    result = select(gaussian(0, 15, 0.6) + gaussian(520, 10, 0.9), head=450, tail=450)
    assert result['correction_ms'] == 0
    assert result['periodic_rejected'] and result['refinement_status'] == 'periodic_ambiguity'


def test_small_gain_and_flat_score():
    result = select(gaussian(0, 15, 0.3) + gaussian(180, 10, 0.31), head=120, tail=120)
    assert result['correction_ms'] == 0 and result['refinement_status'] == 'small_gain'
    assert result['score_gain'] == 0
    result = select(np.ones(len(SHIFTS)))
    assert result['correction_ms'] == 0 and result['refinement_ms'] == 50
    assert not result['search_boundary']
    assert adaptive_correction(lambda anchor: None, dict(start_off_ms=0, end_off_ms=0),
                               10, OPTIONS, None) is None


def test_weak_peak_recovery_requires_confirmation():
    opts = dict(OPTIONS, weak_score_max=0.1, rescue_max_ms=300, rescue_stride_fraction=0.30,
                rescue_min_score=0.5, rescue_min_windows=3, rescue_vote_fraction=0.75, rescue_vote_tolerance_ms=30)
    curve = gaussian(0, 15, 0.05) + gaussian(180, 20, 0.8)
    around = lambda anchor: (curve, 0, len(SHIFTS) // 2)
    timing = dict(start_off_ms=0, end_off_ms=0)
    good = lambda rows: dict(accepted=True, fraction=1.0, n_windows=9, reason='accepted')
    result = adaptive_correction(around, timing, 10, opts, 1000, confirm=good)
    assert result['initial_correction_ms'] == 0 and result['correction_ms'] == 180
    assert result['refinement_status'] == 'weak_peak_recovered' and result['rescue_windows'] == 9
    result = adaptive_correction(around, timing, 10, opts, 1000)
    assert result['correction_ms'] == 0 and result['rescue_status'] == 'unverified'
    bad = lambda rows: dict(accepted=False, fraction=0.5, n_windows=9, reason='window_disagreement')
    result = adaptive_correction(around, timing, 10, opts, 1000, confirm=bad)
    assert result['correction_ms'] == 0 and result['rescue_status'] == 'window_disagreement'
    result = adaptive_correction(around, timing, 10, opts, None, confirm=good)
    assert result['correction_ms'] == 0 and result['rescue_status'] == 'no_period'
    alias_curve = gaussian(0, 10, 0.05) + gaussian(520, 5, 0.8)
    result = adaptive_correction(lambda anchor: (alias_curve, 0, len(SHIFTS)//2),
                                 dict(start_off_ms=450, end_off_ms=450), 10, opts, 1000, confirm=good)
    assert result['correction_ms'] == 0 and result['rescue_status'] == 'periodic_ambiguity'


def test_common_support_filters_invalid_anchors_and_selects_argmax():
    curve = gaussian(180, 30, 0.9) + gaussian(-400, 20, 0.95)
    opts = dict(selection_mode='simple', common_support_radius_ms=300)
    calls = []

    def score_common(shifts):
        calls.append(tuple(int(s) for s in shifts))
        return dict(status='ok', scores=np.interp(10 * shifts, SHIFTS, curve).tolist(),
                    n_windows=5, window_samples=768, score_source='global common windows')

    # tail (-800 ms) has no valid support and must be filtered out before common scoring.
    has_support = lambda shifts: int(np.min(shifts)) >= -500 // 10
    result = common_support_correction(score_common, dict(start_off_ms=0, end_off_ms=-800), 10, opts,
                                       has_support=has_support)
    assert result['correction_ms'] == 180
    assert result['initial_correction_ms'] == 180
    assert result['refinement_ms'] == result['refinement_limit_ms'] == 300
    assert result['refinement_status'] == 'common_support'
    assert result['selection_n_windows'] == 5
    assert all(s >= -30 for s in calls[-1])

    # Flat ties pick the minimal |shift|.
    flat = common_support_correction(
        lambda shifts: dict(status='ok', scores=np.ones(len(shifts)).tolist(), n_windows=3, window_samples=768),
        dict(start_off_ms=40, end_off_ms=-40), 10, dict(selection_mode='simple', common_support_radius_ms=100),
        has_support=lambda shifts: True)
    assert flat['correction_ms'] == 0

    # All anchors invalid -> None.
    assert common_support_correction(score_common, dict(start_off_ms=0, end_off_ms=0), 10, opts,
                                     has_support=lambda shifts: False) is None


if __name__ == '__main__':
    test_boundary_peak_recovery()
    test_period_limit_and_alias_rejection()
    test_small_gain_and_flat_score()
    test_weak_peak_recovery_requires_confirmation()
    test_common_support_filters_invalid_anchors_and_selects_argmax()
    print('adaptive refinement & common support: all checks passed')
