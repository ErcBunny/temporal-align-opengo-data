"""Shared three-point acceleration geometry with dataset-specific angular references."""

import importlib
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from audit_core import geometry, params as P, reporting, sigproc


@pytest.fixture(params=['humaps', 'step2motion', 'whip'])
def foot_recording(request, monkeypatch):
    dataset = request.param
    settings = importlib.import_module(f'audits.{dataset}.settings')
    signals = importlib.import_module(f'audits.{dataset}.signals')
    _, cfg = settings.load_config(ROOT / f'cfg/audit_{dataset}.yaml')
    for k, v in cfg.items():
        monkeypatch.setattr(settings, k, v, raising=False)
    fps = dict(humaps=120., step2motion=25., whip=30.)[dataset]
    n = round(8 * fps)
    t = np.arange(n) / fps
    # Known three-point orientation; joint rotations deliberately describe another motion.
    r = Rotation.from_euler('xyz', np.column_stack((.2*np.sin(2.1*t), .4*np.cos(1.7*t), .3*np.sin(3.2*t))))
    joint_rot = Rotation.from_euler('y', (.6*np.sin(4.1*t))[:, None])
    ankle = np.column_stack((1+.1*np.sin(2*t), 1+.2*np.cos(3*t), 1+.1*np.sin(4*t)))
    joints = {'Hips': ankle + [0, 1, 0]}
    for side in ('Left', 'Right'):
        a = ankle + ([0, 0, .3] if side == 'Right' else [0, 0, 0])
        joints.update({side+'Leg': a+r.apply([0, 0, .45]), side+'Foot': a,
                       side+'ToeBase': a+r.apply([.22, 0, 0])})
    acc = np.column_stack((.1*np.sin(t), .2*np.cos(t), np.ones(n)))
    gyr = np.column_stack((np.sin(t), np.cos(t), np.sin(2*t)))
    insoles = {f: dict(acc=acc, gyr=gyr, force=np.ones(n)) for f in sigproc.FEET}
    if dataset == 'humaps':
        d = dict(fps=dict(omc=fps, insole=fps, imu=fps),
                 measures=dict(weight_kg=70., gender='male', height_m=1.75),
                 skeleton=dict(t=t, joints=joints, lost=np.zeros((n, len(settings.JOINT_NAMES)), bool),
                               foot_rot={s: joint_rot for s in ('Left', 'Right')}),
                 insoles=dict(feet=insoles, data=np.ones(n, bool), time=t), imu=dict(acc={}))
        monkeypatch.setattr(settings, 'IMU_SITES', [])
        monkeypatch.setattr(settings, 'NEWTON_REFS', [])
        monkeypatch.setattr(signals, 'centre_of_mass', lambda *a: joints['Hips'])
    else:
        d = dict(fps=fps, info=dict(n_frames=n), insoles=insoles)
        if dataset == 'step2motion':
            d.update(reference_fps=fps, delta_s=0., poses={k:(p, joint_rot.as_matrix()) for k,p in joints.items()})
            d['info']['n_frames_reference'] = n
        else:
            d['joints'] = joints
    return dataset, settings, signals, cfg, fps, d, joints, r, joint_rot


def test_configured_point_and_unchanged_angular_source(foot_recording, monkeypatch):
    dataset, settings, signals, cfg, fps, d, joints, r, joint_rot = foot_recording
    outputs = []
    with P.scope(cfg):
        for offset in ([0., 0., 0.], [-.06, .02, -.04]):
            monkeypatch.setattr(settings, 'FOOT_OFFSET_M', offset)
            with patch.object(sigproc, 'omc_derivative', wraps=sigproc.omc_derivative) as derivative:
                sig = signals.extract_signals(d)
            for side in ('Left', 'Right'):
                expected = joints[side+'ToeBase'] + r.apply(offset)
                # Actual position passed into both raw and robust acceleration differentiation.
                calls = [c for c in derivative.call_args_list if np.allclose(c.args[0], expected, atol=1e-14)]
                # HUMAPS also differentiates ToeBase as a robust diagnostic.
                extra = int(dataset == 'humaps' and not np.any(offset))
                assert [c.kwargs.get('robust', True) for c in calls].count(False) == 1
                assert [c.kwargs.get('robust', True) for c in calls].count(True) == 1 + extra
            native = ({c:sig['L_Foot_ref_angvel'+suffix] for c,suffix in [('robust',''),('raw','_released')]}
                      if dataset == 'humaps' else
                      dict(robust=sig['L_Foot']['native_reference']['angvel'],
                           raw=sig['L_Foot']['native_reference_released']['angvel']))
            angular_rotation = r if dataset == 'whip' else joint_rot
            for key, robust in [('robust', True), ('raw', False)]:
                np.testing.assert_allclose(native[key], sigproc.omc_angular_speed(angular_rotation, fps, robust), atol=1e-12)
            outputs.append(native)
        for key in ('raw', 'robust'):
            np.testing.assert_array_equal(outputs[0][key], outputs[1][key])


@pytest.mark.parametrize('bad', ['collinear_leg', 'missing_toe'])
def test_dataset_support_excludes_invalid_foot_poses(foot_recording, bad):
    dataset, settings, signals, cfg, fps, d, joints, _, _ = foot_recording
    n = len(joints['LeftFoot'])
    a, b = n//3, n//3+10
    if bad == 'collinear_leg':
        joints['LeftLeg'][a:b] = joints['LeftFoot'][a:b] + 2*(joints['LeftToeBase'][a:b]-joints['LeftFoot'][a:b])
    else:
        joints['LeftToeBase'][a:b] = np.nan
    valid = np.ones(n, bool)
    valid[a:b] = False
    with P.scope(cfg):
        sig = signals.extract_signals(d)
    if dataset == 'humaps':
        expected = valid.copy()
        margin = round(settings.OMC_DROPOUT_MARGIN_S * fps)
        expected[a-margin:b+margin] = False
        np.testing.assert_array_equal(sig['L_Foot_omc_valid'], expected)
        assert np.isnan(sig['L_Foot_ref_at0'][~expected]).all()
        assert np.isnan(sig['L_Foot_angvel_ref_at0'][~expected]).all()
        assert sig['R_Foot_omc_valid'].all()
    elif dataset == 'step2motion':
        margin = int(np.ceil(settings.DROPOUT_MARGIN_S * fps))
        valid[a-margin:b+margin] = False
        expected = valid & (np.arange(n)/fps >= settings.EDGE_S) & (np.arange(n)/fps <= (n-1)/fps-settings.EDGE_S)
        np.testing.assert_array_equal(sig['L_Foot']['ref_valid'], expected)
        np.testing.assert_array_equal(sig['L_Foot']['report_reference_support'], sigproc.valid_on_grid(
            reporting.guarded(valid, fps, edge_s=cfg['REPORT_EDGE_S']), np.arange(n)/fps, np.arange(n)/fps))
        assert np.isnan(sig['L_Foot']['reference']['acc'][~expected]).all()
        assert sig['R_Foot']['ref_valid'][a:b].all()
    else:
        expected = valid.copy()
        margin = int(np.ceil(settings.DROPOUT_MARGIN_S * fps))
        expected[a-margin:b+margin] = False
        expected &= (np.arange(n)/fps >= settings.EDGE_S) & (np.arange(n)/fps <= (n-1)/fps-settings.EDGE_S)
        np.testing.assert_array_equal(sig['L_Foot']['ref_valid'], expected)
        assert np.isnan(sig['L_Foot']['reference']['acc'][~expected]).all()
        assert sig['R_Foot']['ref_valid'][a:b].all()


@pytest.mark.parametrize('dataset', ['humaps', 'step2motion', 'whip', 'kedl', 'hgom'])
@pytest.mark.parametrize('offset', [[], [0., 0.], [0., 0., 0., 0.], [float('nan'), 0., 0.], [0., float('inf'), 0.]])
def test_invalid_offsets_rejected(dataset, offset, tmp_path):
    settings = importlib.import_module(f'audits.{dataset}.settings')
    cfg = yaml.safe_load((ROOT / f'cfg/audit_{dataset}.yaml').read_text())
    cfg['omc']['foot_offset_m'] = offset
    path = tmp_path / 'config.yaml'
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises((ValueError, SystemExit), match='finite'):
        settings.load_config(path)


@pytest.mark.parametrize('dataset,section,key', [('humaps','methods','foot_sole_offset_m'),
                                                ('step2motion','omc','foot_fraction')])
def test_old_point_settings_require_explicit_migration(dataset, section, key, tmp_path):
    settings = importlib.import_module(f'audits.{dataset}.settings')
    cfg = yaml.safe_load((ROOT / f'cfg/audit_{dataset}.yaml').read_text())
    cfg[section][key] = .5
    path = tmp_path / 'old.yaml'
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(SystemExit, match=key):
        settings.load_config(path)


def test_missing_pose_fills_are_processing_only():
    n = 100
    ankle = np.tile([1., 1., 1.], (n, 1))
    knee, toe = ankle+[0, 0, .4], ankle+[.2, 0, 0]
    knee[:4] = np.nan
    toe[45:50] = np.nan
    knee[-3:] = np.nan
    point, rotation, valid = geometry.foot_pose(knee, ankle, toe, [-.035, .01, -.035], 30.)
    assert np.isfinite(point).all() and rotation is not None
    np.testing.assert_allclose(point, np.tile([1.165, 1.01, .965], (n, 1)))
    assert not valid[:4].any() and not valid[45:50].any() and not valid[-3:].any()
    assert valid.sum() == n-12
    knee[:] = np.nan
    point, rotation, valid = geometry.foot_pose(knee, ankle, toe, [0., 0., 0.], 30.)
    assert np.isnan(point).all() and rotation is None and not valid.any()


@pytest.mark.parametrize('dataset', ['humaps', 'step2motion', 'whip', 'kedl', 'hgom'])
@pytest.mark.parametrize('offset', [[-35., 0., -35.], [.250001, 0., 0.], [0., -.250001, 0.]])
def test_offset_unit_errors_rejected(dataset, offset, tmp_path):
    settings = importlib.import_module(f'audits.{dataset}.settings')
    cfg = yaml.safe_load((ROOT / f'cfg/audit_{dataset}.yaml').read_text())
    cfg['omc']['foot_offset_m'] = offset
    path = tmp_path / 'config.yaml'
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises((ValueError, SystemExit), match='within'):
        settings.load_config(path)


@pytest.mark.parametrize('dataset', ['humaps', 'step2motion', 'whip', 'kedl', 'hgom'])
def test_offset_range_endpoints_accepted(dataset, tmp_path):
    settings = importlib.import_module(f'audits.{dataset}.settings')
    cfg = yaml.safe_load((ROOT / f'cfg/audit_{dataset}.yaml').read_text())
    cfg['omc']['foot_offset_m'] = [-.25, .25, 0.]
    path = tmp_path / 'config.yaml'
    path.write_text(yaml.safe_dump(cfg))
    assert settings.load_config(path)[1]['FOOT_OFFSET_M'] == [-.25, .25, 0.]
