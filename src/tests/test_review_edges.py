"""Regression cases for search support, independent record edges and diagnostics.

Requires pytest and the audit environment; see src/tests/README.md for device-separated commands.
"""
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from audit_core import accel, alignfile, fitting, params as P, runner, sigproc, takefigure

ROOT = Path(__file__).resolve().parents[2]


def settings():
    from audits.prism.settings import apply_settings, load_config
    apply_settings(load_config(ROOT / 'cfg/audit_prism.yaml')[1])


@pytest.mark.parametrize('dataset', ['castellaz','hgom','humaps','kedl','prism','underpressure','wgpd','step2motion','whip'])
def test_reference_models_describe_shared_rate_diagnostics(dataset):
    import importlib
    model = importlib.import_module(f'audits.{dataset}.report').ALIGNMENT_MODEL
    assert model['rate_search'] == alignfile.model('reference')['rate_search']
    assert model['reference_interpolation'] == alignfile.model('reference')['reference_interpolation']
    for flag in ('rate grid unresolved','rate refinement undefined','rate at grid end','offset at grid end'):
        assert flag in model['flags']
    assert 'initial common-support fine grid' in model['fit_status']


def test_empty_correction_has_undefined_peak_margin():
    empty = np.empty((0, 2))
    assert np.isnan(fitting.peak_margin(empty, empty, {'segs': []}, 100.))


@pytest.mark.parametrize('channels', [1, 2])
@pytest.mark.parametrize('masked', [False, True])
def test_reference_interpolation_stays_in_valid_runs(channels, masked):
    t = np.arange(12.)
    x = np.column_stack((t ** 3, 2 * t ** 3 + 5))[:, :channels]
    x[4:7] = np.nan
    x[9:11] = np.nan  # frame 11 is an isolated observation
    if channels == 1:
        x = x[:, 0]
    valid = np.isfinite(x.reshape(len(x), -1)).all(axis=1)
    ref_use = valid if masked else None
    if masked:
        x[~valid] = 1.e6
    query = np.array([-1., 0., 1.25, 3., 3.5, 5., 6.5, 7., 7.5, 8., 8.5, 11., 11.1, np.nan])
    actual = sigproc.at_times(x, query, 1., ref_use=ref_use)
    good = np.array([1, 2, 3, 7, 8, 9, 11])
    # The first run is cubic; the two-sample run is linear, and a singleton
    # supports its exact timestamp only.
    expected = np.array([0., 1.25 ** 3, 27., 343., 427.5, 512., 1331.])
    if channels == 2:
        expected = np.column_stack((expected, 2 * expected + 5))
    np.testing.assert_allclose(actual[good], expected, atol=1e-12)
    assert np.isnan(np.delete(actual, good, axis=0)).all()
    assert np.isnan(sigproc.at_times(np.full_like(x, np.nan), query, 1.)).all()
    assert np.isnan(sigproc.at_times(x[:0], query, 1.)).all()


@pytest.mark.parametrize('masked', [False, True])
def test_reference_gaps_do_not_create_motion_or_bias_centres(masked):
    settings()
    fps, n = 100., 1000
    reference = np.full((n, 2), 10.)
    reference[450:] = 30.
    valid = np.ones(n, bool)
    valid[400:450] = False
    reference[~valid] = 1.e6 if masked else np.nan
    weights, activity = fitting.reference_motion(reference, fps, valid)
    np.testing.assert_array_equal(weights, 0.)
    np.testing.assert_array_equal(activity, 0.)
    sensor = np.nan_to_num(reference, nan=10.)
    # This checks discontinuous-run motion, not a full rate search. A compact
    # synthetic grid keeps its exactly flat objective inexpensive on CPU.
    from audit_core.configspec import Grid
    with patch.object(P, 'MIN_ACTIVE_S', .1), \
         patch.object(P, 'CORR_RATES_PPM', Grid(np.arange(-100., 101., 20.), 100.)):
        result = fitting.correct(sensor, reference, [], [0.], fps, ref_use=valid)
    assert result['fit_status'] == ['fitted']
    assert result['active'] == [True]
    assert result['motion_evidence'][0]['status'] == 'weak motion'
    assert result['centres'] == [(n - 1) / (2 * fps)]


def _margin_gap_case():
    from scipy.interpolate import CubicSpline
    settings()
    P.MARGIN_RANGE_S, P.MARGIN_EXCLUDE_MS = .2, 100.
    fps, n = 20., 600
    t = np.arange(n) / fps
    wave = lambda times: np.column_stack((np.sin(2.7 * times) + .3 * np.cos(5.1 * times),
                                         np.cos(1.9 * times) + .2 * np.sin(4.3 * times)))
    corr = dict(segs=[(0, n)], offsets=[23.], rates=[80.], centres=[15.], active=[True])
    tau = t - .023 - 80.e-6 * (t - 15.)
    sensor, reference = wave(tau), wave(t)
    sensor[330:337] = np.nan
    reference[230:250] = np.nan
    reference[400:410] = 1.e6  # finite but explicitly invalid reference observations
    use, valid = np.ones(n, bool), np.ones(n, bool)
    use[50:60] = False
    valid[230:250] = valid[400:410] = False
    radius = 4
    lags = np.arange(-radius, radius + 1)
    sl = sigproc.scored(n, fps)
    keep = use & np.isfinite(sensor).all(axis=1)
    keep &= (np.arange(n) >= sl.start) & (np.arange(n) < sl.stop)
    supported = np.zeros(n, bool)
    splines = []
    for a, b in [(0, 230), (250, 400), (410, n)]:
        edge = int(round(P.EDGE_S * fps))
        lo, hi = max(a, edge), min(b, n - edge)
        supported |= (tau - radius / fps > t[lo]) & (tau + radius / fps < t[hi - 1])
        splines.append((t[a], t[b - 1], CubicSpline(t[a:b], reference[a:b], axis=0)))
    keep &= supported
    x = sensor[keep] - sensor[keep].mean(axis=0)
    scores = []
    for lag in lags:
        query = tau[keep] - lag / fps
        y = np.full((len(query), 2), np.nan)
        for a, b, spline in splines:
            inside = (query >= a) & (query <= b)
            y[inside] = spline(query[inside])
        y -= y.mean(axis=0)
        scores.append((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum()))
    scores = np.array(scores)
    peak = scores.argmax()
    expected = scores[peak] - scores[np.abs(lags - lags[peak]) >= 2].max()
    return sensor, reference, corr, fps, use, valid, expected


def test_peak_margin_uses_common_valid_runs():
    sensor, reference, corr, fps, use, valid, expected = _margin_gap_case()
    with patch.object(accel, '_mode', 'cpu'):
        actual = fitting.peak_margin(sensor, reference, corr, fps, use=use, ref_use=valid)
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
        assert np.isnan(fitting.peak_margin(sensor, np.full_like(reference, np.nan), corr, fps))
        assert np.isnan(fitting.peak_margin(np.ones_like(sensor), reference, corr, fps, ref_use=valid))


@patch.dict(os.environ, {'AUDIT_DEVICE': 'cuda'})
def test_peak_margin_local_and_shared_cuda_with_gaps():
    if not accel.cuda_available():
        pytest.skip('CUDA/Triton unavailable')
    sensor, reference, corr, fps, use, valid, expected = _margin_gap_case()

    def check(mode):
        accel._mode = None
        assert accel.mode() == mode
        actual = fitting.peak_margin(sensor, reference, corr, fps, use=use, ref_use=valid)
        np.testing.assert_allclose(actual, expected, atol=3e-12, rtol=0)

    try:
        check('local')
        with runner.gpu_server():
            check('remote')
    finally:
        if accel._client is not None:
            accel._client.conn.close()
        accel._client = None
        accel._mode = None


@pytest.mark.parametrize('threshold', [0., .1])
def test_perfect_single_segment_fit_rejects_breakpoints(threshold):
    settings()
    corr = dict(segs=[(0, 100), (100, 200)], offsets=[0., 0.], rates=[0., 0.],
                centres=[.5, 1.5], active=[True, True])
    single = (dict(segs=[(0, 200)]), 1.)
    tests = [[0, None, None, None, None, True]]
    with patch.object(P, 'MIN_MISFIT_REMOVED', threshold):
        breakpoints, _, best, check = fitting.misfit_check(
            tests, [(1., 0., 0., 0.)], [0., 0.], (corr, 1.), lambda *_: single)
    assert breakpoints == [] and best is single
    assert check == dict(single=1., segmented=1., removed=0., kept=False)
    assert tests[0][5] is False


def test_alignment_utf8_round_trip_in_ascii_locale(tmp_path):
    (tmp_path / 'config.yaml').write_text('label: r\u00e9f\u00e9rence\n', encoding='utf-8')
    script = r'''
import json, locale, sys
from pathlib import Path
from audit_core import alignfile, indexnotes
import reconstruct
assert not sys.flags.utf8_mode and locale.getencoding().lower() not in ('utf-8', 'utf8')
root = Path(sys.argv[1])
path = root / 'prism_alignment.json'
alignfile.write(path, root / 'config.yaml',
                alignfile.source('r\u00e9f\u00e9rence', 'public entry', 'DATA_DIR', 'not needed'), [], [],
                description='r\u00e9f\u00e9rence', takes={'take': {}})
doc = json.loads(path.read_text(encoding='utf-8'))
assert doc['settings']['label'] == doc['description'] == 'r\u00e9f\u00e9rence'
assert 'r\u00e9f\u00e9rence' in indexnotes.coverage_sections(path)[0]
reconstruct.REBUILD['prism'] = lambda align, *args, **kwargs: align['description']
assert reconstruct.rebuild(path, root, 'take') == 'r\u00e9f\u00e9rence'
reconstruct.main([str(path), '--list'])
'''
    env = dict(os.environ, LC_ALL='C', PYTHONUTF8='0', PYTHONCOERCECLOCALE='0',
               PYTHONIOENCODING='utf-8', PYTHONPATH=str(ROOT / 'src'))
    result = subprocess.run([sys.executable, '-X', 'utf8=0', '-c', script, str(tmp_path)],
                            env=env, capture_output=True, text=True, encoding='utf-8')
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == 'take'


def test_breakpoint_curves_render_invalid_candidates_as_gaps():
    from audit_core import figures
    settings()
    times = np.arange(7, dtype=np.float32)
    gains = np.array([-np.inf, .1, np.nan, .2, np.inf, .3, -.02], dtype=np.float32)
    original_times, original_gains = times.copy(), gains.copy()
    tests = [[1, times, gains, 5., .3, False]]
    panels = takefigure.Panels()
    takefigure.breakpoint_panels(panels, 'breakpoints', 1., 'Breakpoint search',
                                {'L_Foot': dict(tests=tests, check=dict(tests=tests, breakpoints=[]))})
    fig = figures.render_plotly(panels.timed(), 'Invalid candidate regression')
    curves = [tr for tr in fig.data if tr.type == 'scattergl' and tr.mode == 'lines']
    assert len(curves) == 2
    for tr in curves:
        np.testing.assert_array_equal(tr.x, times)
        np.testing.assert_array_equal(tr.y[np.isfinite(gains)], gains[np.isfinite(gains)])
        assert np.isnan(tr.y[~np.isfinite(gains)]).all() and not np.isinf(tr.y).any()
    circles = [tr for tr in fig.data if tr.mode == 'markers']
    assert len(circles) == 2
    assert all(tr.marker.symbol == 'circle-open' and tuple(tr.x) == (5.,) and tuple(tr.y) == (.3,)
               for tr in circles)
    np.testing.assert_array_equal(gains, original_gains)
    np.testing.assert_array_equal(times, original_times)


def test_breakpoint_band_meets_corrected_curve_at_valid_ends():
    from audit_core import figures
    fps, n, cut = 100., 20, 10
    t = np.arange(n) / fps
    tau = t.copy()
    tau[cut:] += .05
    corr = dict(segs=[(0, cut), (cut, n)], cut_times=[cut / fps], tau=tau,
                offsets=[0., -50.], centres=[0., 0.], rates=[0., 0.],
                breakpoints=[(cut / fps, 0., 0., 0.)])
    valid = np.ones(n, bool)
    valid[[8, 9, 10, 11, 12]] = False
    y = np.where(valid, 1., np.nan)
    steps, gaps = takefigure.marks_of(corr, valid)
    assert steps == [(cut / fps, pytest.approx(-50.))]
    assert gaps == [(tau[7], tau[13])]
    assert fitting.breakpoint_gaps(corr) == [(tau[9], tau[10])]
    for line in figures.corrected_views(corr, y, y, 'corrected', 'black'):
        x, values = np.asarray(line['x']), np.asarray(line['y'])
        ok = np.isfinite(x) & np.isfinite(values)
        left, right = x[ok & (x < gaps[0][0] + .02)], x[ok & (x > gaps[0][1] - .02)]
        assert left.max() == pytest.approx(gaps[0][0])
        assert right.min() == pytest.approx(gaps[0][1])


def test_ellipse_uses_one_region_and_rejects_unidentified_shapes():
    from scipy.ndimage import label
    settings()
    axis = np.linspace(-1, 1, 101)
    x, y = np.meshgrid(axis, axis)
    g = np.maximum(1 - .1 * ((x + .6)**2 + y*y),
                   .9994 - .1 * ((x - .6)**2 + y*y))
    assert label(g >= g.max() - P.RATE_PLATEAU_TOL, np.ones((3, 3)))[1] == 1
    assert label(g >= g.max() - P.ELLIPSE_FIT_DROP, np.ones((3, 3)))[1] == 2
    assert fitting.peak_ellipse(g, axis, axis) is None
    assert fitting.peak_ellipse(1 - .01 * (x*x + y*y), axis, axis) is not None
    for z in (np.zeros((3, 3)), np.full((3, 3), -np.inf)):
        assert fitting.peak_ellipse(z, np.arange(3), np.arange(3)) is None
    narrow = 1 - np.add.outer(np.arange(-2, 3.)**2, np.arange(-2, 3.)**2)
    assert fitting.peak_ellipse(narrow, np.arange(5.), np.arange(5.)) is None
    assert fitting.peak_ellipse(np.ones((11, 11)), np.arange(11.), np.arange(11.)) is None


def test_offset_grid_flag_is_independent_of_breakpoint_range():
    settings()
    r = dict(ncc=(.9, .99), margin=.5, rate_spans=[(-10, 10, False)],
             offset_spans=[(-4, 5, True)], offsets=[0.])
    assert fitting.quality_flags(r) == ['offset at grid end']
    r['offset_spans'] = [None]
    assert fitting.quality_flags(r) == []
    assert 'offset at grid end' in alignfile.FLAG_CAVEATS


def test_coarse_and_fine_minimum_support_and_aborted_count():
    settings()
    t = np.arange(600) / 100
    y = np.column_stack((np.sin(3*t), np.cos(5*t)))
    valid = np.zeros(600, bool)
    valid[250:252] = True
    with patch.object(accel, '_mode', 'cpu'), patch.object(P, 'MIN_ACTIVE_S', 0.):
        c = fitting.correct(y, y, [], [0.], 100, ref_use=valid)
    assert c['fit_status'] == ['undefined coarse NCC']
    assert c['fine_samples'] == [None]
    fixed = np.zeros(560, bool)  # sensor samples after the shared 0.2 s edge guard
    fixed[200:212] = True
    with patch.object(accel, '_mode', 'cpu'), patch.object(P, 'MIN_ACTIVE_S', 0.), \
         patch.object(accel, 'intersection_nccs', side_effect=lambda ref,t,x,r,o,*args: np.ones(len(r))), \
         patch.object(sigproc.CubicReference, 'common_support', return_value=fixed):
        c = fitting.correct(y, y, [], [0.], 100)
    assert c['fit_status'] == ['insufficient common samples']
    s = alignfile.segments_json(c)[0]
    assert not s['active'] and s['fine_samples'] == 12 and s['peak_ellipse'] is None
    title = takefigure.segment_row_title('test', c, 0, 0., 6., 3.)
    assert title.startswith('test, segment 1 of 1:')
    assert 'last attempted support: 12 samples' in title and 'fixed support' not in title
    c['search']['support'][0][-1]['samples'] = 1
    assert 'last attempted support: 1 sample,' in takefigure.segment_row_title('test', c, 0, 0., 6., 3.)
    assert '1 samples' not in takefigure.segment_row_title('test', c, 0, 0., 6., 3.)


class Captured(Exception):
    pass


def test_underpressure_cut_before_metric_window_uses_its_own_shift():
    from audits.underpressure import fit, settings as S
    settings()
    n = 1000
    data = dict(t=np.arange(n)/100)
    pair = (0, np.ones((n, 2)), np.ones((n, 2)), slice(400, 900),
            np.ones(n, bool), {}, {}, dict(ref_valid=np.ones(n, bool), prepared_reference=None, motion=None))
    shifts = [11., 22.]
    def inspect(ins, ref, bps, d0, fps, **kwargs):
        assert kwargs['sl'].start < 300 < pair[3].start
        assert d0 == shifts
        raise Captured
    with patch.object(S, 'EDGE_S', .1, create=True), \
         patch.object(fit, 'foot_pair', return_value=pair), \
         patch.object(fitting, 'find_breakpoints', return_value=([], [(3., 11., 22., .5)], shifts)), \
         patch.object(fitting, 'merge_drift', side_effect=lambda tests,bps,s,fn,**kwargs: fn(bps,s)), \
         patch.object(fitting, 'correct', side_effect=inspect):
        with pytest.raises(Captured):
            fit.segmentation(data, np.arange(n)/100, 100.)


def test_humaps_reference_edges_follow_omc_record_not_sensor_length():
    from audits.humaps import fit, settings as S
    settings()
    n, no, fps, fps_o = 2000, 600, 100., 50.
    sig = dict(fps={'omc': fps_o}, L_Foot_fit=np.ones((n, 2)),
               L_Foot_fit_ref=np.ones((n, 2)), L_Foot_data=np.ones(n, bool),
               L_Foot_omc_ok=np.arange(n) < 1200, L_Foot_omc_valid=np.ones(no, bool))
    def inspect(*args, **kwargs):
        valid = kwargs['ref_use']
        assert not valid[:9].any()
        assert valid[12:1188].all()
        assert not valid[1190:].any()
        raise Captured
    with patch.object(S, 'EDGE_S', .1, create=True), \
         patch.object(fit, 'extract_signals', return_value=sig), \
         patch.object(fit, 'sensor_fps', return_value=fps), \
         patch.object(fitting, 'pairs', return_value=['L_Foot']), \
         patch.object(fitting, 'find_breakpoints', side_effect=inspect):
        with pytest.raises(Captured):
            fit.audit({})


def test_hgom_reference_edges_follow_physilog_record():
    from audits.hgom import fit, settings as S
    settings()
    n, m, fps = 2000, 1000, 100.
    t = np.arange(n)/fps
    def vec(tt):
        return np.column_stack((np.sin(3*tt), np.cos(5*tt), 1 + np.sin(7*tt)))
    ins = dict(t=t, acc=vec(t), gyr=vec(t+.2), compared=np.ones(n, bool))
    phy = dict(acc=vec(np.arange(m)/fps+5), gyr=vec(np.arange(m)/fps+5.2),
               fps=fps, compared=np.ones(m, bool))
    roles = []
    def magnitudes(a, g, fps, *, insole=False, reference_fps=None, acc_mask=None, gyr_mask=None):
        roles.append(insole)
        if not insole:
            np.testing.assert_array_equal(acc_mask, phy['compared'])
            np.testing.assert_array_equal(gyr_mask, phy['compared'])
        return dict(acc=np.linalg.norm(a,axis=1), acc_m=np.linalg.norm(a,axis=1),
                    angvel=np.linalg.norm(g,axis=1), angvel_m=np.linalg.norm(g,axis=1))
    def inspect(*args, **kwargs):
        assert roles == [True, False]
        valid = kwargs['ref_use']
        assert not valid[:510].any()
        assert valid[511:1489].all()
        assert not valid[1490:].any()
        raise Captured
    with patch.object(S, 'FOOT_CHANNELS', ['acc','angvel'], create=True), \
         patch.object(S, 'EDGE_S', .1, create=True), \
         patch.object(S, 'CLOCK_INSOLE_SEARCH_S', .01, create=True), \
         patch.object(S, 'CLOCK_PHYSILOG_SEARCH_S', 0., create=True), \
         patch.object(fit, 'magnitudes', side_effect=magnitudes), \
         patch.object(fit, 'masked_ncc_curve', return_value=np.array([0., 1., 0.])), \
         patch.object(fit, 'peak_ncc', return_value=(1., .5)), \
         patch.object(fitting, 'find_breakpoints', side_effect=inspect):
        with pytest.raises(Captured):
            fit.insole_master_fit(ins, phy, (0., 1.), 5.)
