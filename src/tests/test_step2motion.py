"""Native Step2Motion clocks, BVH transforms, independent force check and standard pages."""

import importlib.util
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

from audit_core import reporting as R, alignfile, figures, fitting, indexpage, params as P, sigproc, takefigure
from audits.step2motion import data, fit, pages, report, settings, signals


@pytest.fixture(autouse=True)
def configure(monkeypatch):
    _, config = settings.load_config(ROOT / 'cfg/audit_step2motion.yaml')
    for k, v in config.items():
        monkeypatch.setattr(settings, k, v, raising=False)
        monkeypatch.setattr(P, k, v, raising=False)
    monkeypatch.setitem(figures.NEWTON_LABELS, 'hips', 'Hips joint')


def test_bvh_channel_order_units_and_parent_rotations(tmp_path):
    path = tmp_path / 'motion.bvh'
    path.write_text('''HIERARCHY
ROOT Hips
{
 OFFSET 0 0 0
 CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
 JOINT Foot
 {
  OFFSET 1000 0 0
  CHANNELS 3 Yrotation Zrotation Xrotation
  End Site { OFFSET 0 0 100 }
 }
}
MOTION
Frames: 2
Frame Time: 0.04
100 200 300 90 30 20 10 15 40
200 300 400 60 20 10 20 25 30
''')
    result = data.read_bvh(path, ('Hips', 'Foot'))
    assert result['fps'] == 25 and result['n_frames'] == 2
    root = Rotation.from_euler('ZXY', [[90, 30, 20], [60, 20, 10]], degrees=True)
    local = Rotation.from_euler('YZX', [[10, 15, 40], [20, 25, 30]], degrees=True)
    origin = np.array([[.1, .2, .3], [.2, .3, .4]])
    np.testing.assert_allclose(result['poses']['Foot'][0], origin + root.apply([1., 0., 0.]), atol=1e-14)
    np.testing.assert_allclose(result['poses']['Foot'][1], (root * local).as_matrix(), atol=1e-14)
    path.write_text(path.read_text().replace('Frames: 2', 'Frames: 3'))
    with pytest.raises(ValueError, match='frame count'):
        data.read_bvh(path, ('Hips', 'Foot'))


def test_default_bvh_reader_exposes_knees_with_hierarchy_transforms(tmp_path):
    path = tmp_path / 'knees.bvh'
    feet = []
    for side, x in [('Left', -100), ('Right', 100)]:
        feet.append(f'''JOINT {side}UpLeg {{
 OFFSET {x} 0 0
 CHANNELS 0
 JOINT {side}Leg {{
  OFFSET 0 -400 0
  CHANNELS 0
  JOINT {side}Foot {{
   OFFSET 0 -400 0
   CHANNELS 3 Zrotation Xrotation Yrotation
   JOINT {side}ToeBase {{
    OFFSET 200 0 0
    CHANNELS 0
    End Site {{ OFFSET 100 0 0 }}
   }}
  }}
 }}
}}''')
    path.write_text('''HIERARCHY
ROOT Hips {
 OFFSET 0 0 0
 CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
''' + '\n'.join(feet) + '''
}
MOTION
Frames: 2
Frame Time: 0.04
1000 2000 3000 90 0 0 0 0 30 0 0 -20
1200 2100 3200 40 0 0 0 0 10 0 0 -40
''')
    result = data.read_bvh(path)
    assert set(result['poses']) == set(data.JOINTS)
    root = Rotation.from_euler('z', np.array([[90.], [40.]]), degrees=True)
    origin = np.array([[1., 2., 3.], [1.2, 2.1, 3.2]])
    for side, x, angle in [('Left', -.1, [30., 10.]), ('Right', .1, [-20., -40.])]:
        knee = origin + root.apply([x, -.4, 0.])
        ankle = origin + root.apply([x, -.8, 0.])
        foot_rot = root * Rotation.from_euler('y', np.array(angle)[:, None], degrees=True)
        np.testing.assert_allclose(result['poses'][side+'Leg'][0], knee, atol=1e-14)
        np.testing.assert_allclose(result['poses'][side+'Foot'][0], ankle, atol=1e-14)
        np.testing.assert_allclose(result['poses'][side+'ToeBase'][0], ankle+foot_rot.apply([.2, 0., 0.]), atol=1e-14)
        np.testing.assert_allclose(result['poses'][side+'Foot'][1], foot_rot.as_matrix(), atol=1e-14)


def export(path):
    cols = ['time']
    for side in ('left', 'right'):
        cols += [side + ' ' + name for name in ['acceleration X[g]', 'acceleration Y[g]', 'acceleration Z[g]',
                 'angular X[dps]', 'angular Y[dps]', 'angular Z[dps]', 'total force[N]']]
    x = np.arange(4 * len(cols), dtype=float).reshape(4, -1)
    x[:, 0] = [2., 2.01, 2.04, 2.05]
    x[1, 1:8] = np.nan
    with path.open('w') as f:
        f.write('# Start time: 01.01.2025 12:00:00.000\n# ' + '\t'.join(cols) + '\n')
        pd.DataFrame(x).to_csv(f, sep='\t', index=False, header=False)
    return cols, x


def test_export_reinserts_missing_time_and_keeps_each_foot(tmp_path):
    path = tmp_path / 'take.txt'
    cols, x = export(path)
    result = data.read_insole(path)
    np.testing.assert_array_equal(result['frame'], [0, 1, 4, 5])
    assert result['n_frames'] == 6 and result['time_origin_s'] == 2
    assert np.isnan(result['insoles']['L_Foot']['values'][1:4]).all()
    assert np.isfinite(result['insoles']['R_Foot']['values'][1]).all()
    np.testing.assert_allclose(result['insoles']['R_Foot']['values'][4], x[2, 8:])


def test_calibration_origin_is_not_rounded_to_a_frame(tmp_path):
    path = tmp_path / '01' / 'take.bvh'
    path.parent.mkdir()
    export(path.with_suffix('.txt'))
    path.with_suffix('.json').write_text(json.dumps({'insoles': {'start_calibration_ISO': '2025-01-01T12:00:02.013'}}))
    with patch.object(data, 'read_bvh', return_value=dict(fps=25., n_frames=2, poses={})):
        result = data.load_take(path)
    assert result['delta_s'] == pytest.approx(.013, abs=1e-14)
    assert result['info']['missing_rows'] == 2


def test_matching_uses_native_reference_step():
    x = np.sin(np.arange(1000) * .23)[:, None]
    with patch.object(sigproc, 'lowpass', side_effect=lambda x, *args: x):
        actual = sigproc.match_omc(x, 100., 1, reference_fps=25.)
        expected = (np.take(x, np.maximum(np.arange(len(x)) - 4, 0), axis=0) + 4 * x
                    + np.take(x, np.minimum(np.arange(len(x)) + 4, len(x) - 1), axis=0)) / 6
        np.testing.assert_allclose(actual, expected, atol=1e-14)
        np.testing.assert_array_equal(sigproc.match_omc(x, 100., 1), sigproc.match_omc(x, 100., 1, 100.))


def test_warp_to_native_reference_keeps_gaps_and_segment_precedence():
    x = np.arange(20.)
    x[4:6] = np.nan
    corr = dict(segs=[(0, 10), (10, 20)], offsets=[0., 200.], centres=[0., 0.], rates=[0., 0.])
    grid = np.arange(0, 2, .04)
    actual = fitting.warp(x, 10., corr, grid=grid)
    assert np.isnan(actual[(grid > .3) & (grid < .6)]).all()
    np.testing.assert_allclose(actual[(grid >= .8) & (grid <= 1.7)],
                               grid[(grid >= .8) & (grid <= 1.7)] * 10 + 2, atol=1e-12)


def test_newton_uses_individual_maps_and_identical_finite_frames():
    fps, rfps, n = 100., 25., 3000
    t, rt = np.arange(n) / fps, np.arange(700) / rfps + .437
    wave = lambda t: 10 + np.sin(2.4 * t) + .7 * np.cos(4.7 * t)
    s = dict(t_reference=rt, newton_reference_lp=wave(rt), newton_reference_lp_report=wave(rt), newton_reference=wave(rt))
    result = {}
    for f, delay in zip(sigproc.FEET, (.12, -.08)):
        force = wave(t - delay) * 30
        force[700:710] = np.nan
        s[f] = dict(force=force)
        result[f] = dict(segs=[(0, n)], offsets=[delay * 1000], centres=[0.], rates=[0.])
    d = dict(fps=fps, reference_fps=rfps, info=dict(n_frames=n))
    out = fit.newton_check(d, s, result)
    assert out['ncc']['hips'][1] > .999
    assert out['ncc']['hips'][1] > out['ncc']['hips'][0]
    common = np.isfinite(out['force_released']) & np.isfinite(out['force_lp']) & np.isfinite(s['newton_reference_lp'])
    scored = np.zeros(len(rt), bool)
    scored[sigproc.scored(len(rt), rfps)] = True
    from audit_core import reporting
    metric = out['reporting']['hips']
    keep = np.zeros(len(rt), bool)
    for a, b in metric['support_runs']:
        keep[a:b] = True
    assert out['support_frames'] == np.count_nonzero(keep)
    # The report can now use measured samples next to an internal gap, even
    # where the legacy display/decision series masks each filter-run edge.
    report_before, report_after = np.zeros((2, len(rt)))
    nominal = dict(segs=[(0, n)], offsets=[0.], centres=[0.], rates=[0.])
    for f in sigproc.FEET:
        _, full = signals.finite_filter(s[f]['force'], fps, return_values=True)
        report_before += fitting.warp(full, fps, nominal, grid=rt)
        report_after += fitting.warp(full, fps, result[f], grid=rt)
        measured = np.isfinite(s[f]['force']).astype(float)
        for placement in (nominal, result[f]):
            assert np.all(fitting.warp(measured, fps, placement, grid=rt)[keep] > 1 - 1e-9)
    assert np.any(keep & ~common)
    assert metric['gap_guard_s'] == 0.
    np.testing.assert_allclose(out['ncc']['hips'],
        [sigproc.ncc0(v[keep], s['newton_reference_lp'][keep]) for v in (report_before, report_after)])
    assert metric['clock'] == 'native BVH'
    assert out['decision_metrics']['ncc']['hips'][0] == pytest.approx(
        sigproc.ncc0(out['force_released'][common & scored], s['newton_reference_lp'][common & scored]))
    assert np.isnan(out['force_lp']).any()


def known_signals():
    fps, n = 100., 1400
    t = np.arange(n) / fps
    wave = lambda t: np.column_stack((np.sin(3.1 * t) + .3 * np.cos(7.7 * t),
                                      np.cos(2.3 * t) + .4 * np.sin(6.1 * t)))
    reference, sensor = wave(t), wave(t - .07)
    sensor[500:510] = np.nan
    s = dict(fitted=sensor, fit_ref=reference, valid=np.isfinite(sensor).all(axis=1),
             ref_valid=np.ones(n, bool), report_reference_support=R.guarded(np.ones(n, bool), fps), aligned=dict(acc=sensor[:, 0], angvel=sensor[:, 1]),
             reference=dict(acc=reference[:, 0], angvel=reference[:, 1]), force=np.ones(n))
    return fps, s


def test_existing_fit_recovers_shift_and_force_cannot_change_it(monkeypatch):
    # Preserve grid metadata used by the actual shared implementation.
    from audit_core.configspec import Grid
    monkeypatch.setattr(P, 'CORR_RATES_PPM', Grid(np.array([-100., 0., 100.]), 100.))
    monkeypatch.setattr(P, 'CORR_OFFSETS_MS', Grid(np.array([-2., 0., 2.]), 2.))
    monkeypatch.setattr(P, 'RATE_REFINEMENT', dict(enabled=False, min_points=9, min_step_ppm=.5))
    fps, s = known_signals()
    before = fit.fit_pair(s, fps)
    s['force'] *= 10000
    after = fit.fit_pair(s, fps)
    assert before['ncc'][1] > .999
    assert before['offsets'][0] == pytest.approx(70., abs=1.)
    for key in ('offsets', 'rates', 'tau', 'ncc'):
        np.testing.assert_array_equal(before[key], after[key])


def test_index_columns_are_exactly_shared_and_metrics_handle_zero():
    groups = indexpage.index_columns()
    assert [g[0] for g in groups] == ['', 'L Foot Acc + Ang Vel', 'R Foot Acc + Ang Vel', 'Newton (Hips joint)']
    s = dict(segs=[(0, 100)], fps=100., cut_times=[], breakpoints=[], offsets=[0.], rates=[0.], centres=[.5], active=[True],
             ncc=(0., .9), margin=.4, rms=(0., .1))
    cells = indexpage.index_cells('A/take', 'take', dict(L_Foot=s, R_Foot=s, Newton={'hips': (0., .9)}))
    assert len(cells) == sum(len(cols) for _, cols in groups)
    assert cells.count('—') == 2  # zero-baseline RMS drops; absolute NCC gains remain defined
    gains = [c for c in cells if isinstance(c, indexpage.GainCell)]
    assert len(gains) == 3
    assert all(c.delta.raw == .9 and not np.isfinite(c.relative.raw) for c in gains)


def test_standalone_reconstruction_uses_exact_origin_and_raw_columns(tmp_path):
    path = tmp_path / '01' / 'take.txt'
    path.parent.mkdir()
    cols, x = export(path)
    spec = importlib.util.spec_from_file_location('step2motion_standalone_test', ROOT / 'src/reconstruct.py')
    rc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rc)
    segments = [dict(start_frame=0, end_frame=6, offset_ms=0., rate_ppm=0., centre_s=0.)]
    t = dict(file='01/take.txt', fps=100., reference_fps=100., n_frames_reference=6, delta_s=.013,
             pairs={f: dict(segments=segments) for f in sigproc.FEET})
    result = rc.rebuild_step2motion(dict(reporting_contract_version=1,
        reporting={'support_runs': [[1, 4]]}, decision_metrics={'ncc': [.5, .9]},
        takes={'01/take': t}), tmp_path, '01/take')
    assert list(result) == ['time_s'] + cols[1:]
    assert np.isnan(result.iloc[:3, 1:].to_numpy()).all()
    # Reference time .03 queries insole .043, between frames 4 and 5.
    np.testing.assert_allclose(result.iloc[3, 1:].to_numpy(), .7 * x[2, 1:] + .3 * x[3, 1:], atol=1e-12)


def test_real_reader_and_reference_shapes():
    root = ROOT / 'data/public/step2motion'
    triplets = list(data.iter_takes(root))
    if not triplets:
        pytest.skip('STEP2MOTION raw dataset unavailable')
    d = data.load_take(triplets[0][2])
    s = signals.extract_signals(d)
    assert d['reference_fps'] == 25.
    ins = data.read_insole(triplets[0][2].with_suffix('.txt'))
    from datetime import datetime
    calibration = json.loads(triplets[0][2].with_suffix('.json').read_text())['insoles']['start_calibration_ISO']
    assert d['delta_s'] == (datetime.fromisoformat(calibration) - ins['start']).total_seconds() - ins['time_origin_s']
    for foot in sigproc.FEET:
        assert s[foot]['fitted'].shape == (d['info']['n_frames'], 2)
        assert np.isnan(s[foot]['fitted'][~s[foot]['valid']]).all()
    assert report.ALIGNMENT_MODEL['rate_search'] == alignfile.model('BVH')['rate_search']
    assert report.ALIGNMENT_MODEL['reference_interpolation'] == alignfile.model('BVH')['reference_interpolation']


def test_take_curves_follow_existing_reference_audit_contract():
    """Six ordered view traces, native reference frames and shared legend conventions."""
    fps, base = known_signals()
    n = len(base['fitted'])
    t = np.arange(n) / fps
    rt = np.arange(0, n, 4) / fps + .013
    sig = dict(t=t, t_reference=rt, newton_reference=np.sin(rt), newton_reference_lp=np.sin(rt), newton_reference_lp_report=np.sin(rt))
    res = {}
    for foot in sigproc.FEET:
        native = {c: base['reference'][c][::4] for c in sigproc.FOOT_CHANNEL_NAMES}
        sig[foot] = dict(base, shown=base['fitted'], display=base['aligned'],
                         native_reference=native, native_reference_released={c: x + .1 for c, x in native.items()})
        res[foot] = dict(segs=[(0, n)], cut_times=[], breakpoints=[], offsets=[70.], centres=[7.], rates=[0.],
            rate_widths=[1.], rate_spans=[None], offset_spans=[None], ellipses=[None], fit_status=['fitted'],
            fine_samples=[100], rate_search=[None], ncc=(.5, .9), rms=(.5, .1), margin=.4, active=[True],
            ncc_channels={c: (.5, .9) for c in sigproc.FOOT_CHANNEL_NAMES}, tau=t - .07,
            ref_at=base['fit_ref'], tests=[], check=dict(tests=[], breakpoints=[]))
    res['Newton'] = dict(ncc={'hips': (.5, .9)}, support_frames=len(rt), display_force_scale=.01,
        **{k: np.sin(rt) for k in ('raw_released', 'raw_corrected', 'force_released', 'force_lp')})
    d = dict(fps=fps, reference_fps=25., delta_s=.013, info=dict(n_frames=n, n_frames_reference=len(rt)))
    with patch.object(pages, 'audit', return_value=(sig, res)), patch.object(takefigure, 'search_rows'):
        panels, _ = pages.build_panels(d)
    for panel, foot, channel in zip(panels[:4], ('L_Foot', 'L_Foot', 'R_Foot', 'R_Foot'),
                                    ('acc', 'angvel', 'acc', 'angvel')):
        lines = panel['lines']
        assert len(lines) == 6
        assert [ln['view'] for ln in lines] == ['released', 'aligned'] * 3
        assert [ln['color'] for ln in lines] == [figures.SENSOR_COLOR] * 2 + [figures.REFERENCE_COLOR] * 2 + [figures.CORRECTED_COLOR] * 2
        assert all(ln['ends'] for ln in lines)
        np.testing.assert_array_equal(lines[2]['x'], rt)
        np.testing.assert_array_equal(lines[2]['y'], sig[foot]['native_reference_released'][channel])
        np.testing.assert_array_equal(lines[3]['y'], sig[foot]['native_reference'][channel])
        assert lines[1]['label'].endswith(', smoothed like OMC')
        assert lines[3]['label'].endswith(', glitches out')
    assert [ln['label'] for ln in panels[4]['lines']][::2] == ['L foot', 'R foot', 'L foot corrected', 'R foot corrected']
    newton = next(p for p in panels if p['group'] == 'newton')
    assert newton['lines'][1]['label'] == 'F_L + F_R, 5 Hz LP'
    assert newton['lines'][3]['label'] == 'Hips g + a_y, 5 Hz LP'

    delta = next(p for p in panels if p['group'] == 'ncc delta')
    assert len(delta['lines']) == 10
    assert [ln['label'] for ln in delta['lines']] == [
        'L foot', 'L foot', 'L foot corrected', 'L foot corrected',
        'R foot', 'R foot', 'R foot corrected', 'R foot corrected',
        'force sum vs Hips joint', 'force sum vs Hips joint corrected']
    # Missing samples must use the same processing bridge as existing HUMAPS,
    # rather than suppressing every window that touches one missing frame.
    for i, foot in enumerate(sigproc.FEET):
        s = sig[foot]
        a, b = sigproc.bridge_gaps(s['shown']), sigproc.bridge_gaps(s['fit_ref'])
        centres, expected = sigproc.sliding_ncc(a, b, fps)
        np.testing.assert_array_equal(delta['lines'][4 * i]['x'], centres)
        np.testing.assert_array_equal(delta['lines'][4 * i]['y'], expected)
    assert all(np.isfinite(ln['y']).all() for ln in delta['lines'])
    fig = figures.render_plotly([delta], view='released')
    assert len(fig.data) == 10
    assert all(tr.mode == 'lines' for tr in fig.data)
    assert [tr.meta for tr in fig.data] == ['released', 'aligned', 'released', 'aligned'] * 2 + [None, None]
    assert all(tr.line.width == 1.5 for tr in fig.data)
