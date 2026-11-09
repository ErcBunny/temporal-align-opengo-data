"""WHIP geometry, published clocks, per-foot support, release pages and standalone rebuild."""

import importlib.util
import io
import json
import sys
import tarfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from audit_core import configspec, figures, pipeline, runner, indexpage, params as P, sigproc, newton
from audits.whip import data, fit, pages, report, settings, signals


@pytest.fixture(autouse=True)
def configure(monkeypatch):
    _, config = settings.load_config(ROOT / 'cfg/audit_whip.yaml')
    for k, v in config.items():
        monkeypatch.setattr(settings, k, v, raising=False)

    monkeypatch.setitem(figures.NEWTON_LABELS, 'hips', 'Hips joint')
    with P.scope(config):
        yield


def archive(tmp_path, n=600):
    path = tmp_path / 'sequence' / 'actions' / 'walk.tar'
    path.parent.mkdir(parents=True)
    t = np.arange(n) / 30
    r = Rotation.from_euler('y', (.4 * np.sin(2.3 * t))[:, None])
    origin = np.column_stack((.2 * np.sin(2.1 * t), 1 + .1 * np.cos(3.7 * t), .1 * np.sin(1.3 * t)))
    positions = np.ones((n, 69, 3))
    for side, shift in [('Left', -.2), ('Right', .2)]:
        ankle = origin + [0, 0, shift]
        for key, p in [('Leg', ankle + r.apply([0, .4, 0])), ('Foot', ankle),
                       ('ToeBase', ankle + r.apply([.2, 0, 0]))]:
            positions[:, data.JOINT_IDS[side + key]] = p
    rng = np.random.default_rng(42)
    insoles = {side: {key: rng.normal(size=(n, width)) for key, width in
                     [('pressure', 16), ('acceleration', 3), ('angular_vel', 3), ('force', 1), ('cop', 2)]}
               for side in ('left', 'right')}
    for ins in insoles.values():
        ins['acceleration'][:, 2] += 1
        ins['force'] += 300
    insoles['left']['acceleration'][101:104] = np.nan
    with tarfile.open(path, 'w') as out:
        for name, values in [('n_frames.txt', str(n).encode()),
                             ('body_tracking/joints_3D.npz', dict(translations=positions)),
                             ('insoles/readings.npz', insoles)]:
            if isinstance(values, dict):
                stream = io.BytesIO(); np.savez(stream, **values); raw = stream.getvalue()
            else:
                raw = values
            member = tarfile.TarInfo(name); member.size = len(raw)
            out.addfile(member, io.BytesIO(raw))
    return path, positions, insoles


def test_archive_reader_keeps_published_frames_channels_and_each_foot(tmp_path):
    path, positions, insoles = archive(tmp_path)
    d = data.load_take(path)
    assert d['fps'] == 30 and d['info']['n_frames'] == 600
    assert d['info']['file'] == 'sequence/actions/walk.tar'
    np.testing.assert_array_equal(d['joints']['LeftToeBase'], positions[:, 62])
    np.testing.assert_array_equal(d['joints']['Hips'], positions[:, 0])
    np.testing.assert_array_equal(d['insoles']['L_Foot']['force'], insoles['left']['force'][:, 0])
    for foot, side in [('L_Foot', 'left'), ('R_Foot', 'right')]:
        for key, values in insoles[side].items():
            np.testing.assert_array_equal(d['insoles'][foot]['channels'][key], values)
    assert list(data.iter_takes(tmp_path, 'sequence', 'walk')) == [('sequence', 'walk', path)]
    assert not list(data.iter_takes(tmp_path, 'absent'))
    assert list(path.parent.iterdir()) == [path]  # no extracted payloads


def test_three_point_frame_is_right_handed_and_rigid_transform_equivariant():
    n = 20
    ankle = np.tile([.2, .3, .4], (n, 1))
    knee, toe = ankle + [0, 0, .4], ankle + [.2, 0, 0]
    r, valid = signals.foot_frame(knee, ankle, toe)
    assert valid.all()
    np.testing.assert_allclose(r, np.tile(np.eye(3), (n, 1, 1)), atol=1e-14)
    world = Rotation.from_euler('xyz', [.2, -.7, .4])
    move = lambda p: world.apply(p) + [2., -3., 4.]
    transformed, valid = signals.foot_frame(move(knee), move(ankle), move(toe))
    np.testing.assert_allclose(transformed, world.as_matrix()[None] @ r, atol=1e-14)
    np.testing.assert_allclose(np.linalg.det(transformed), 1, atol=1e-14)
    expected = move(toe + np.einsum('nij,j->ni', r, [-.035, 0, -.035]))
    actual = move(toe) + np.einsum('nij,j->ni', transformed, settings.FOOT_OFFSET_M)
    np.testing.assert_allclose(actual, expected, atol=1e-14)


@pytest.mark.parametrize('bad', ['missing', 'zero', 'coincident', 'collinear'])
def test_degenerate_pose_never_gets_arbitrary_orientation(bad):
    ankle = np.tile([1., 1., 1.], (3, 1)); knee = ankle + [0, 0, 1.]; toe = ankle + [1., 0, 0]
    if bad == 'missing': knee[1] = np.nan
    if bad == 'zero': knee[1] = 0
    if bad == 'coincident': toe[1] = ankle[1]
    if bad == 'collinear': knee[1] = ankle[1] + [2, 0, 0]
    r, valid = signals.foot_frame(knee, ankle, toe)
    np.testing.assert_array_equal(valid, [True, False, True])
    assert np.isnan(r[1]).all()


def test_requested_point_derivatives_gravity_and_missing_reference_support(tmp_path):
    path, _, _ = archive(tmp_path)
    d = data.load_take(path)
    j = d['joints']; r, valid = signals.foot_frame(j['LeftLeg'], j['LeftFoot'], j['LeftToeBase'])
    expected = j['LeftToeBase'] + np.einsum('nij,j->ni', r, [-.035, 0, -.035])
    with patch.object(sigproc, 'omc_derivative', return_value=np.zeros((600, 3))) as derivative:
        released, aligned, supported = signals.foot_reference(j, 'Left', 30)
    for call in derivative.call_args_list:
        np.testing.assert_allclose(call.args[0], expected, atol=1e-14)
    np.testing.assert_allclose(aligned['acc'], settings.G)
    assert supported.all()
    j['LeftFoot'][100] = np.nan
    released, aligned, supported = signals.foot_reference(j, 'Left', 30)
    assert not supported[94:107].any() and supported[93] and supported[107]
    assert np.isnan(aligned['acc'][~supported]).all()
    assert np.isnan(released['angvel'][~supported]).all()


@pytest.mark.parametrize('method', ['vqf_world', 'mahony_world', 'body'])
def test_sensor_gap_retains_original_per_foot_support(tmp_path, monkeypatch, method):
    monkeypatch.setattr(P, 'INSOLE_ACC_SIGNAL', method)
    monkeypatch.setattr(settings, 'INSOLE_ACC_SIGNAL', method)
    path, _, _ = archive(tmp_path)
    sig = signals.extract_signals(data.load_take(path))
    assert not sig['L_Foot']['valid'][101:104].any()
    assert sig['R_Foot']['valid'].all()
    assert np.isnan(sig['L_Foot']['fitted'][101:104]).all()
    assert np.isfinite(sig['R_Foot']['fitted']).all()


def known_signals():
    t = np.arange(600) / 30
    wave = lambda t: np.column_stack((np.sin(3.1 * t) + .3 * np.cos(7.7 * t),
                                     np.cos(2.3 * t) + .4 * np.sin(6.1 * t)))
    proxy = lambda t: 9.81 + .5 * np.sin(2.4 * t) + .2 * np.cos(4.7 * t)
    sig = dict(t=t, t_reference=t, newton_reference=proxy(t))
    sig['newton_reference_lp'], sig['newton_reference_lp_report'] = newton.finite_filter(proxy(t), 30, return_values=True)
    for foot, delay in zip(sigproc.FEET, (.1, -2 / 30)):
        ref, ins = wave(t), wave(t - delay)
        channels = lambda x: dict(acc=x[:, 0], angvel=x[:, 1])
        sig[foot] = dict(force=30 * proxy(t - delay), fitted=ins, shown=ins, fit_ref=ref, valid=np.ones(600, bool),
                         ref_valid=np.ones(600, bool), aligned=channels(ins), display=channels(ins),
                         reference=channels(ref), native_reference=channels(ref), native_reference_released=channels(ref))
    return sig


def test_independent_foot_ncc_recovers_opposite_delays(monkeypatch):
    monkeypatch.setattr(P, 'CORR_RATES_PPM', configspec.Grid(np.array([-100., 0., 100.]), 100.))
    monkeypatch.setattr(P, 'CORR_OFFSETS_MS', configspec.Grid(np.array([-2., 0., 2.]), 2.))
    monkeypatch.setattr(P, 'RATE_REFINEMENT', dict(enabled=False, min_points=9, min_step_ppm=.5))
    sig = known_signals()
    with patch.object(fit, 'extract_signals', return_value=sig):
        _, res = fit.audit(dict(fps=30))
    for foot, delay in zip(sigproc.FEET, (100., -200 / 3)):
        assert res[foot]['offsets'][0] == pytest.approx(delay, abs=.2)
        assert res[foot]['ncc'][1] > .99999


def test_pages_and_portable_release_share_columns_and_metadata(tmp_path):
    path, _, _ = archive(tmp_path / 'inputs')
    sig = known_signals()
    with patch.object(fit, 'extract_signals', return_value=sig):
        _, res = fit.audit(dict(fps=30))
    out = tmp_path / 'release'
    with patch.object(pages, 'audit', return_value=(sig, res)):
        result = pages.page_job(('sequence', 'walk', path, out, None, None,
                                settings.load_config(ROOT / 'cfg/audit_whip.yaml')[1]))
    config = ROOT / 'cfg/audit_whip.yaml'
    report.write_alignment(out / report.ALIGNMENT_FILE, [result], config)
    runner.copy_config(config, out / 'config.yaml')
    report.write_index(out, [result], out / report.ALIGNMENT_FILE)
    assert len(indexpage.index_columns()) == 4
    assert (out / 'sequence/walk.html').is_file() and (out / 'sequence/walk_search.html').is_file()
    release = json.loads((out / report.ALIGNMENT_FILE).read_text())
    assert release['settings']['data']['dir'] == 'DATA_DIR'
    assert release['settings']['output'] == dict(dir='.', alignment_dir='.')
    assert '(-0.035,0,-0.035)' in release['model']['reference']
    assert set(release['takes']['sequence/walk']['pairs']) == set(sigproc.FEET)
    assert 'force' not in release['model']['ncc_delta'].lower()  # generic diagnostic description
    take = release['takes']['sequence/walk']
    assert take['newton_support_frames'] == take['reporting']['Newton.hips']['support_frames']
    assert take['reporting']['Newton.hips']['role'] == 'validation'
    assert take['reporting']['Newton.hips']['clock'] == 'published motion'
    assert take['newton_ncc']['hips']['corrected'] > .999
    assert 'Hips' in release['newton_references']['hips']
    panels, _ = pages.build_panels(data.load_take(path), sig=sig, res=res)
    assert len(next(p for p in panels if p['group'] == 'newton')['lines']) == 6
    delta = next(p for p in panels if p['group'] == 'ncc delta')
    assert len(delta['lines']) == 10
    assert delta['lines'][-2]['label'] == 'force sum vs Hips joint'
    assert (out / 'reconstruct.py').read_bytes() == (ROOT / 'src/reconstruct.py').read_bytes()


def test_standalone_rebuild_preserves_raw_fields_gaps_and_separate_maps(tmp_path):
    path, _, insoles = archive(tmp_path)
    spec = importlib.util.spec_from_file_location('standalone_whip', ROOT / 'src/reconstruct.py')
    rc = importlib.util.module_from_spec(spec); spec.loader.exec_module(rc)
    n = 600
    segment = lambda a,b,offset: dict(start_frame=a,end_frame=b,offset_ms=offset,rate_ppm=0.,centre_s=0.)
    take = dict(file='sequence/actions/walk.tar',fps=30,n_frames=n,pairs={
        'L_Foot':dict(segments=[segment(0,300,0),segment(300,n,-100)]),
        'R_Foot':dict(segments=[segment(0,n,100)])})
    actual = rc.rebuild_whip(dict(takes={'sequence/walk':take}),tmp_path,'sequence/walk')
    assert actual.shape == (600,51)
    np.testing.assert_allclose(actual['left/pressure[0]'][:300], insoles['left']['pressure'][:300,0])
    assert np.isnan(actual['left/pressure[0]'][300:303]).all()
    assert np.isnan(actual['left/acceleration[0]'][101:104]).all()
    np.testing.assert_allclose(actual['right/pressure[0]'][:-3], insoles['right']['pressure'][3:,0], atol=1e-11)
    assert np.isnan(actual['right/pressure[0]'][-3:]).all()


def test_reporting_keeps_common_samples_and_decision_metrics():
    from audit_core import reporting
    sig = known_signals()
    s = sig['L_Foot']
    s['valid'][100:104] = False
    s['ref_valid'][200:207] = False
    s['fitted'][100:104] = np.nan
    s['fit_ref'][200:207] = np.nan
    with patch.object(fit, 'extract_signals', return_value=sig):
        _, result = fit.audit(dict(fps=30))
    r = result['L_Foot']
    m = r['reporting']['pair']
    use = np.zeros(600, bool)
    for a, b in m['support_runs']:
        use[a:b] = True
    assert not use[100:104].any() and not use[200:207].any()
    assert not use[:6].any() and not use[-6:].any()
    ref = sigproc.at_times(s['fit_ref'], r['tau'], 30, ref_use=s['ref_valid'])
    np.testing.assert_allclose(r['ncc'], [sigproc.ncc0(s['fitted'][use], x[use])
                                         for x in (s['fit_ref'], ref)])
    assert m['support_frames'] == use.sum()
    assert m['gap_guard_s'] == 0 and m['edge_guard_s'] == .2
    assert reporting.decision(r, 'ncc') == r['decision_metrics']['ncc']


def test_config_rejects_invalid_geometry_and_removed_search_keys(tmp_path):
    import yaml
    source = yaml.safe_load((ROOT / 'cfg/audit_whip.yaml').read_text())
    for section, key, value, match in [('omc', 'foot_offset_m', [0, 0], 'three finite'),
                                      ('omc', 'dropout_margin_s', -1, 'nonnegative'),
                                      ('omc', 'central_differences', 1, 'requires'),
                                      ('correction', 'reference_upsample', 4, 'unknown')]:
        import copy
        cfg = copy.deepcopy(source)
        cfg[section][key] = value
        path = tmp_path / 'bad.yaml'
        path.write_text(yaml.safe_dump(cfg))
        with pytest.raises((ValueError, SystemExit), match=match):
            settings.load_config(path)


def test_hips_reference_uses_vertical_derivative_and_original_pose_support(tmp_path):
    path, positions, _ = archive(tmp_path)
    d = data.load_take(path)
    t = np.arange(600) / 30
    hips = np.column_stack((2 + t, 1 + .1 * np.sin(2.3 * t), 3 - .2 * t))
    d['joints']['Hips'] = hips
    derivative = np.column_stack((np.full(600, 50.), np.sin(t), np.full(600, -50.)))
    with patch.object(sigproc, 'omc_derivative', return_value=derivative) as call:
        ref = signals.hips_reference(d['joints'], 30)
    np.testing.assert_array_equal(call.call_args.args[0], hips)
    np.testing.assert_allclose(ref, settings.G + derivative[:, 1])
    d['joints']['Hips'][100] = np.nan
    d['joints']['Hips'][200] = 0
    ref = signals.hips_reference(d['joints'], 30)
    assert np.isnan(ref[94:107]).all() and np.isfinite(ref[[93, 107]]).all()
    assert np.isnan(ref[194:207]).all() and np.isfinite(ref[[193, 207]]).all()
    d['joints']['Hips'][:] = np.nan
    assert np.isnan(signals.hips_reference(d['joints'], 30)).all()


def test_newton_uses_individual_maps_and_identical_original_observations():
    from audit_core import fitting, reporting as R
    sig = known_signals()
    sig['L_Foot']['force'][150:154] = np.nan
    sig['newton_reference'][300:313] = np.nan
    sig['newton_reference_lp'], sig['newton_reference_lp_report'] = newton.finite_filter(
        sig['newton_reference'], 30, return_values=True)
    n = len(sig['t'])
    corr = {foot: dict(segs=[(0, n)], offsets=[off], centres=[0.], rates=[0.])
            for foot, off in zip(sigproc.FEET, (100., -200 / 3))}
    result = fit.newton_check(dict(fps=30), sig, corr)
    metric = result['reporting']['hips']
    use = np.zeros(n, bool)
    for a, b in metric['support_runs']:
        use[a:b] = True
    assert metric['support_frames'] == use.sum()
    assert metric['role'] == 'validation' and metric['before_kind'] == 'released'
    assert metric['clock'] == 'published motion' and metric['gap_guard_s'] == 0
    assert 'rms' not in metric  # no measured body mass: no absolute-force residual
    assert not use[150:154].any() and not use[300:313].any()
    nominal = dict(segs=[(0, n)], offsets=[0.], centres=[0.], rates=[0.])
    before, after = np.zeros((2, n))
    for foot in sigproc.FEET:
        _, force = newton.finite_filter(sig[foot]['force'], 30, return_values=True)
        before += fitting.warp(force, 30, nominal)
        after += fitting.warp(force, 30, corr[foot])
        measured = R.guarded(np.isfinite(sig[foot]['force']), 30).astype(float)
        assert (fitting.warp(measured, 30, nominal)[use] > 1 - 1e-9).all()
        assert (fitting.warp(measured, 30, corr[foot])[use] > 1 - 1e-9).all()
    reference = sig['newton_reference_lp_report']
    np.testing.assert_allclose(result['ncc']['hips'],
        [sigproc.ncc0(x[use], reference[use]) for x in (before, after)])
    assert result['ncc']['hips'][1] > .999
    assert result['ncc']['hips'][1] > result['ncc']['hips'][0]
    # One nominal ratio is shared by the raw and processed before/after displays.
    scale = result['display_force_scale']
    expected_raw = sum(fitting.warp(sig[f]['force'], 30, corr[f]) for f in sigproc.FEET)
    np.testing.assert_allclose(result['raw_corrected'], expected_raw * scale, equal_nan=True)


def test_force_and_hips_changes_leave_imu_maps_and_scores_identical(tmp_path, monkeypatch):
    path, _, _ = archive(tmp_path)
    d = data.load_take(path)
    monkeypatch.setattr(P, 'CORR_RATES_PPM', configspec.Grid(np.array([-100., 0., 100.]), 100.))
    monkeypatch.setattr(P, 'CORR_OFFSETS_MS', configspec.Grid(np.array([-2., 0., 2.]), 2.))
    monkeypatch.setattr(P, 'RATE_REFINEMENT', dict(enabled=False, min_points=9, min_step_ppm=.5))
    _, before = fit.audit(d)
    d['joints']['Hips'][:] = np.nan
    for f in sigproc.FEET:
        d['insoles'][f]['force'][:] = np.nan
    _, after = fit.audit(d)
    for f in sigproc.FEET:
        assert before[f]['segs'] == after[f]['segs']
        for k in ('offsets', 'rates', 'ncc', 'rms', 'tau'):
            np.testing.assert_array_equal(before[f][k], after[f][k])
    metric = after['Newton']['reporting']['hips']
    assert metric['support_frames'] == 0
    assert set(metric['status'].values()) == {'no common samples'}
    assert set(metric['ncc'].values()) == {None}
    assert np.isnan(after['Newton']['display_force_scale'])


@pytest.mark.parametrize('n', [0, 2, 12])
def test_newton_empty_or_short_support_is_explicitly_undefined(n):
    t = np.arange(n) / 30
    sig = dict(t_reference=t, newton_reference=np.full(n, 9.81))
    sig['newton_reference_lp'], sig['newton_reference_lp_report'] = newton.finite_filter(
        sig['newton_reference'], 30, return_values=True)
    corr = {}
    for f in sigproc.FEET:
        sig[f] = dict(force=np.full(n, 300.))
        corr[f] = dict(segs=[(0, n)] if n else [], offsets=[0.], centres=[0.], rates=[0.])
    result = fit.newton_check(dict(fps=30), sig, corr)
    assert result['support_frames'] == 0
    assert np.isnan(result['ncc']['hips']).all()
