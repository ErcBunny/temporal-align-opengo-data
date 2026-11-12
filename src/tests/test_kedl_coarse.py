"""KEDL MVC coarse scores on real sensor/reference pairs and joint-valid overlap."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

from audits.kedl import fit


@pytest.mark.parametrize('limited_reference', [False, True])
def test_coarse_scores_match_explicit_joint_pairs(monkeypatch, limited_reference):
    rng = np.random.default_rng(37)
    n, radius, true_shift = 80, 7, 2
    reference = rng.normal(size=(n + 2 * radius, 2))
    sensor = reference[radius + true_shift:radius + true_shift + n].copy()
    observed = np.ones((n, 2), bool)
    observed[:20, 0] = False
    observed[:10, 1] = observed[-10:, 1] = False
    sensor[35, 0] = np.nan  # Finite-value checks also matter when the data flag is true.
    sensor[~observed] = 1.e6
    trusted = np.ones(reference.shape, bool)
    if limited_reference:
        trusted[:, :] = False
        trusted[30:68, 0] = True
        trusted[28:65, 1] = True
    else:
        trusted[15:19, 0] = False
        trusted[50:52, 1] = False
    valid = observed & np.isfinite(sensor)
    joint, yvalid = valid.all(axis=1), trusted.all(axis=1)
    x = np.column_stack([(sensor[:, c] - sensor[valid[:, c], c].mean()) /
                         sensor[valid[:, c], c].std() for c in range(2)])
    y = np.column_stack([(reference[:, c]-reference[trusted[:, c], c].mean()) /
                         reference[trusted[:, c], c].std() for c in range(2)])
    curve = []
    counts = []
    for j in range(2 * radius + 1):
        use = joint & yvalid[j:j + n]
        counts.append(int(use.sum()))
        if use.sum() < joint.sum() / 2:
            curve.append(np.nan)
            continue
        a, b = x[use], y[j:j + n][use]
        a, b = a - a.mean(axis=0), b - b.mean(axis=0)
        curve.append(np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b)))
    curve = np.asarray(curve)
    shifts = np.arange(-radius, radius + 1, dtype=float)
    peak = int(np.nanargmax(curve))
    assert shifts[peak] == true_shift
    if limited_reference:
        # These candidates pass half of the valid frames, but not half of the full recording.
        assert max(counts) < n / 2 and counts[peak] >= joint.sum() / 2

    monkeypatch.setattr(fit, 'OMC_FPS', 1.)
    monkeypatch.setattr(fit.S, 'COARSE_SEARCH_S', radius, raising=False)
    monkeypatch.setattr(fit.S, 'MARGIN_EXCLUDE_MS', 2000., raising=False)
    released = radius + np.arange(n, dtype=float)
    pr = dict(fps=1., released=released.copy(), delta=1.5)
    names = ('acc', 'angvel')
    result = fit.coarse_shift(pr, {name: (sensor[:, c], observed[:, c]) for c, name in enumerate(names)},
                              {name: (reference[:, c], trusted[:, c]) for c, name in enumerate(names)})
    far = np.abs(shifts - shifts[peak]) >= 2.
    assert result['shift_s'] == true_shift
    assert result['ncc'] == pytest.approx(curve[peak], abs=1.e-12)
    assert result['margin'] == pytest.approx(curve[peak] - np.nanmax(curve[far]), abs=1.e-12)
    assert pr['delta'] == 1.5 - true_shift
    np.testing.assert_array_equal(pr['released'], released + true_shift)
