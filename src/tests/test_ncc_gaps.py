"""Bounded NCC diagnostic interpolation and missing-window shading."""

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from audit_core import figures, params as P, sigproc, takefigure
from audits.prism.settings import load_config


@pytest.fixture(autouse=True)
def settings(monkeypatch):
    _, values = load_config(ROOT / 'cfg/audit_prism.yaml')
    for k, v in values.items():
        monkeypatch.setattr(P, k, v, raising=False)


def waves(n=6000, fps=100.):
    t = np.arange(n) / fps
    return np.column_stack((np.sin(3.7 * t) + .3 * np.cos(6.1 * t), np.sin(2.1 * t))), t


def test_dense_inputs_preserve_existing_window_calculation():
    a, _ = waves()
    b = np.roll(a, 3, axis=0)
    expected = sigproc.sliding_ncc(a, b, 100.)
    actual = sigproc.sliding_ncc_with_gaps(a, b, 100., .1)
    for x, y in zip(actual, expected):
        np.testing.assert_array_equal(x, y)


def test_short_gap_bridged_long_gap_breaks_all_intersecting_windows():
    a, _ = waves()
    b = a.copy()
    a[1500:1510] = np.nan   # exactly 100 ms, allowed
    b[3300:3311] = np.nan   # 110 ms, not allowed
    original_a, original_b = a.copy(), b.copy()
    centres, delta = sigproc.sliding_ncc_with_gaps(a, b, 100., .1)
    starts = np.rint(centres * 100 - 500).astype(int)
    intersects = (starts < 3311) & (starts + 1000 > 3300)
    np.testing.assert_array_equal(np.isnan(delta), intersects)
    np.testing.assert_array_equal(a, original_a)
    np.testing.assert_array_equal(b, original_b)
    # Keep the original global one-second stride after a non-aligned run start.
    np.testing.assert_array_equal(centres, np.arange(5., 56.))


def test_explicit_validity_does_not_lose_finite_placeholders():
    a, _ = waves()
    valid = np.ones(len(a), bool)
    valid[2507:2608] = False
    actual = sigproc.sliding_ncc_with_gaps(a, a, 100., .1, valid_a=valid)
    missing = a.copy();missing[~valid] = np.nan
    expected = sigproc.sliding_ncc_with_gaps(missing, a, 100., .1)
    for x, y in zip(actual, expected):np.testing.assert_array_equal(x, y)


def test_lowpass_cannot_carry_values_across_large_gaps():
    a, _ = waves()
    a[2507:2608] = np.nan
    b = a.copy()
    first = sigproc.sliding_ncc_with_gaps(a, b, 100., .1)
    a[2608:] *= 10000
    second = sigproc.sliding_ncc_with_gaps(a, b, 100., .1)
    before = first[0] + 5 <= 25.07
    np.testing.assert_array_equal(first[1][before], second[1][before])


def test_missing_recording_edges_are_not_held():
    a, _ = waves()
    a[:5] = np.nan
    c, delta = sigproc.sliding_ncc_with_gaps(a, a, 100., .1)
    assert np.isnan(delta[0]) and np.isfinite(delta[1:]).all()


@pytest.mark.parametrize('n', [0, 100, 2000])
def test_missing_and_short_inputs_have_explicit_empty_or_nan_windows(n):
    x = np.full(n, np.nan)
    c, delta = sigproc.sliding_ncc_with_gaps(x, x, 100., .1)
    assert len(c) == max(0, (n - 1000) // 100 + 1)
    assert np.isnan(delta).all()


def test_shading_merges_unsupported_windows_and_keeps_line_style():
    panels = takefigure.Panels()
    panel = takefigure.ncc_delta_panel(panels, ['L_Foot'])
    c = np.arange(5., 20.)
    y = np.zeros(len(c));y[4:7] = np.nan
    takefigure.ncc_delta_curves(panel, 'L_Foot', 'L foot', (c, y, y), (c + .05, y, y))
    takefigure.ncc_delta_gap_bands(panel, .1)
    takefigure.ncc_delta_range(panel)
    assert panel['bands'] == [(8.5, 11.55, 'NCC unavailable')]
    fig = figures.render_plotly(panels, view='released')
    assert len(fig.data) == 4 and all(tr.mode == 'lines' for tr in fig.data)
    assert all(tr.line.width == 1.5 for tr in fig.data)
    assert any(s.type == 'rect' and s.xref == 'x' and s.x0 == 8.5 for s in fig.layout.shapes)
    assert 'gray' in panel['note'] and '100 ms' in panel['note']


def test_all_missing_diagnostic_has_a_finite_axis_and_explanation():
    panels = takefigure.Panels()
    p = takefigure.ncc_delta_panel(panels, ['L_Foot'])
    takefigure.ncc_delta_curves(p, 'L_Foot', 'L foot', (np.arange(5., 10.), np.full(5, np.nan)),
                               (np.arange(5., 10.), np.full(5, np.nan)))
    takefigure.ncc_delta_gap_bands(p, .1)
    takefigure.ncc_delta_range(p)
    assert p['ylim'] == (-.03, 1.05) and 'No full supported' in p['note']


@pytest.mark.parametrize('dataset', ['castellaz', 'prism', 'humaps', 'kedl', 'underpressure', 'wgpd'])
def test_shared_gap_configuration(dataset, tmp_path):
    module = importlib.import_module(f'audits.{dataset}.settings')
    path = ROOT / f'cfg/audit_{dataset}.yaml'
    assert module.load_config(path)[1]['NCC_MAX_GAP_S'] == .1
    cfg = yaml.safe_load(path.read_text())
    for value in (-.1, float('nan'), cfg['ncc_delta']['win_s']):
        cfg['ncc_delta']['max_gap_s'] = value
        invalid = tmp_path / 'invalid.yaml'
        invalid.write_text(yaml.safe_dump(cfg))
        with pytest.raises(SystemExit, match='ncc_delta.max_gap_s'):
            module.load_config(invalid)


def test_resampled_support_needs_both_original_neighbours():
    valid = np.array([True, False, True, True])
    grid = [-.01, 0., .25, .5, 1., 1.75, 2., 2.5, 3., 3.01, np.nan]
    np.testing.assert_array_equal(sigproc.valid_on_grid(valid, np.arange(4), grid),
                                  [False, True, False, False, False, False, True, True, True, False, False])


def test_humaps_force_support_survives_processing_fill():
    from audits.humaps.signals import ncc_force_valid
    n = 4000
    t = np.arange(n) / 100
    valid = np.ones(n, bool)
    valid[1800:1850] = False
    raw = np.ones(n); raw[~valid] = np.nan
    sig = dict(t_omc=t, fps={'insole': 100})
    res = {}
    for foot in sigproc.FEET:
        sig.update({f'{foot}_force': raw, f'{foot}_data': np.ones(n, bool), f'{foot}_t': t})
        res[foot] = dict(segs=[(0, n)], offsets=[0.], centres=[20.], rates=[0.])
    before, after = ncc_force_valid(sig, res)
    np.testing.assert_array_equal(before, valid)
    np.testing.assert_array_equal(after, valid)


def test_underpressure_keeps_cell_and_row_support_before_filling(tmp_path):
    from audits.underpressure.data import read_insole
    names = ['time']
    for side in ('left', 'right'):
        names += [f'{side} acceleration {c}[g]' for c in 'XYZ']
        names += [f'{side} angular {c}[dps]' for c in 'XYZ']
        names += [f'{side} total force[N]']
    rows = np.ones((200, len(names)))
    rows[:, 0] = np.arange(200) / 100
    rows[50, 1] = np.nan
    rows[100, -1] = np.nan
    rows = np.delete(rows, 75, axis=0)
    path = tmp_path / 'insole.txt'
    path.write_text('# ' + '\t'.join(names) + '\n' + '\n'.join(
        '\t'.join('' if not np.isfinite(v) else str(v) for v in row) for row in rows) + '\n')
    data = read_insole(path)
    assert np.isfinite(data['left']['acc']).all()
    assert not data['left']['imu_data'][50] and not data['left']['imu_data'][75]
    assert data['right']['imu_data'][50] and not data['right']['imu_data'][75]
    assert data['right']['filled'][100] and data['right']['imu_data'][100]


def test_underpressure_window_diagnostic_restores_filled_imu_and_force_gaps(monkeypatch):
    from audits.underpressure import signals
    monkeypatch.setattr(signals, 'NEWTON_REFS', ['com'])
    monkeypatch.setitem(figures.NEWTON_LABELS, 'com', 'Centre of mass')
    a, t = waves()
    valid = np.ones(len(t), bool)
    valid[2000:2004] = False
    valid[3500:3600] = False
    sig = dict(t_xsens=t, fps_insole=100, newton_refs={'com': a[:, 0]})
    for foot in sigproc.FEET:
        sig[foot] = dict(t=t, imu_data=valid, filled=~valid, force=a[:, 0])
        for j, c in enumerate(sigproc.FOOT_CHANNEL_NAMES):
            sig[foot].update({c: a[:, j], f'{c}_matched': a[:, j], f'xsens_{c}': a[:, j]})
    pairs, grid = signals.ncc_delta_pairs(sig)
    np.testing.assert_array_equal(grid, t)
    for key in (*sigproc.FEET, 'Force'):
        _, x, _, y = pairs[key]
        centres, delta = sigproc.sliding_ncc_with_gaps(x, y, 100, .1)
        assert np.isfinite(delta[centres == 20]).all()
        assert np.isnan(delta[centres == 35]).all()
