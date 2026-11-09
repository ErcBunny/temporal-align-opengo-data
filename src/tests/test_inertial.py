"""Insole acceleration selection, filter order and reference isolation."""

import importlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

from audit_core import alignfile, figures, inertial, params as P, sigproc

DATASETS = ('prism', 'humaps', 'kedl', 'hgom', 'underpressure', 'wgpd', 'step2motion', 'whip')


@pytest.fixture
def imu():
    rng = np.random.default_rng(17)
    t = np.arange(600) / 100
    acc = np.column_stack([2 * np.sin(3 * t), np.cos(5 * t), 9.81 + 3 * np.sin(8 * t)])
    gyr = rng.normal(0, .3, acc.shape)
    return acc, gyr


def configure(monkeypatch, ds, method='vqf_world'):
    module = importlib.import_module(f'audits.{ds}.settings')
    _, settings = module.load_config(ROOT / f'cfg/audit_{ds}.yaml')
    for name, value in dict(settings, INSOLE_ACC_SIGNAL=method).items():
        monkeypatch.setattr(module, name, value, raising=False)
        monkeypatch.setattr(P, name, value, raising=False)
    return module


@pytest.mark.parametrize('ds', DATASETS)
def test_config_selection(ds, tmp_path):
    module = importlib.import_module(f'audits.{ds}.settings')
    config = yaml.safe_load((ROOT / f'cfg/audit_{ds}.yaml').read_text())
    assert config['methods']['insole_acc_signal'] == 'vqf_world'
    for method in inertial.ACC_SIGNALS:
        config['methods']['insole_acc_signal'] = method
        path = tmp_path / f'{ds}.yaml'
        path.write_text(yaml.safe_dump(config))
        assert module.load_config(path)[1]['INSOLE_ACC_SIGNAL'] == method
    config['methods']['insole_acc_signal'] = 'unknown'
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(SystemExit, match='insole_acc_signal must be one of'):
        module.load_config(path)


def test_body_matches_original_without_orientation_dependencies(imu, monkeypatch):
    acc, gyr = imu
    smooth = lambda a: sigproc.lowpass(a, 100, 7, 4)
    monkeypatch.setattr(inertial, 'world_acceleration', lambda *args: pytest.fail('body estimated orientation'))
    np.testing.assert_array_equal(inertial.insole_acc_magnitude(acc, gyr, 100, smooth, 'body'),
                                  np.linalg.norm(smooth(acc), axis=1))


@pytest.mark.parametrize('method', ['vqf_world', 'mahony_world'])
def test_library_world_rotation_and_filter_order(imu, method):
    acc, gyr = imu
    if method == 'vqf_world':
        from vqf import offlineVQF
        q = offlineVQF(gyr, acc, None, .01)['quat6D']
    else:
        from ahrs.filters import Mahony
        v = acc[0] / np.linalg.norm(acc[0])
        q0 = np.r_[1 + v[2], np.cross(v, [0, 0, 1.])]
        q0 /= np.linalg.norm(q0)
        q = Mahony(gyr=gyr, acc=acc, frequency=100, k_P=1., k_I=.3, q0=q0).Q
    expected = Rotation.from_quat(q[:, [1, 2, 3, 0]]).apply(acc)
    actual = inertial.world_acceleration(acc, gyr, 100, method)
    np.testing.assert_allclose(actual, expected, atol=1e-10)
    np.testing.assert_allclose(np.linalg.norm(actual, axis=1), np.linalg.norm(acc, axis=1), atol=1e-11)
    smooth = lambda a: sigproc.lowpass(a, 100, 7, 4)
    np.testing.assert_allclose(inertial.insole_acc_magnitude(acc, gyr, 100, smooth, method),
                               np.linalg.norm(smooth(expected), axis=1), atol=1e-10)
    assert np.max(np.abs(np.linalg.norm(smooth(actual), axis=1) - np.linalg.norm(smooth(acc), axis=1))) > .001


@pytest.mark.parametrize('method', ['vqf_world', 'mahony_world'])
def test_gaps_and_unusable_axis(imu, method):
    acc, gyr = (a.copy() for a in imu)
    acc[80:85] = np.nan
    gyr[120:123] = np.nan
    expected = inertial.world_acceleration(sigproc.bridge_gaps(acc), sigproc.bridge_gaps(gyr), 100, method)
    np.testing.assert_allclose(inertial.world_acceleration(acc, gyr, 100, method), expected)
    assert np.isnan(acc[80:85]).all() and np.isnan(gyr[120:123]).all()
    acc[:, 0] = np.nan
    assert np.isnan(inertial.world_acceleration(acc, gyr, 100, method)).all()


@pytest.mark.parametrize('direction', [[0, 0, -9.81], [0, 0, 0]])
def test_mahony_initialization_edge_cases(direction):
    acc = np.tile(direction, (100, 1)).astype(float)
    actual = inertial.world_acceleration(acc, np.zeros_like(acc), 100, 'mahony_world')
    np.testing.assert_allclose(actual, np.tile([0, 0, np.linalg.norm(direction)], (100, 1)), atol=1e-12)


def test_world_input_validation(imu):
    acc, gyr = imu
    with pytest.raises(ValueError, match='matching'):
        inertial.world_acceleration(acc, gyr[:-1], 100)
    with pytest.raises(ValueError, match='positive'):
        inertial.world_acceleration(acc, gyr, 0)
    with pytest.raises(ValueError, match='Unknown'):
        inertial.insole_acc_magnitude(acc, gyr, 100, lambda a: a, 'unknown')


@pytest.mark.parametrize('ds', ['kedl', 'hgom', 'wgpd'])
def test_selection_changes_insole_only_and_keeps_masks(ds, imu, monkeypatch):
    S = configure(monkeypatch, ds)
    acc, gyr = (a.copy() for a in imu)
    ok = np.ones(len(acc), bool)
    ok[80:85] = False
    module = importlib.import_module(f'audits.{ds}.signals')
    chosen = 123. + np.sin(np.arange(len(acc)) / 20)
    with patch.object(inertial, 'insole_acc_magnitude', return_value=chosen) as selection:
        if ds == 'kedl':
            result = module.imu_channels(acc, gyr, ok)
            assert np.isnan(result['acc_m'][~ok]).all()
            np.testing.assert_array_equal(result['acc_m'][ok], chosen[ok])
            np.testing.assert_allclose(result['angvel_m'][ok],
                                       np.linalg.norm(sigproc.matched(gyr, S.INSOLE_FPS, 1), axis=1)[ok])
        elif ds == 'hgom':
            acc[~ok] = gyr[~ok] = np.nan
            ref = module.magnitudes(acc / S.G, np.rad2deg(gyr), 100)
            assert selection.call_count == 0  # Physilog never takes the insole path.
            result = module.magnitudes(acc / S.G, np.rad2deg(gyr), 100, insole=True)
            np.testing.assert_array_equal(result['acc_m'][ok], chosen[ok])
            assert np.isnan(result['acc_m'][~ok]).all()
            np.testing.assert_allclose(result['angvel_m'], ref['angvel_m'], equal_nan=True)
        else:
            f = dict(acc=acc, gyr=gyr, xacc=acc * 1.2, xgyr=gyr * .8, data=ok, xsens_ok=ok)
            result = module.extract(dict(feet={foot: f for foot in sigproc.FEET}))
            assert selection.call_count == 2
            for foot in sigproc.FEET:
                s = result[foot]
                np.testing.assert_array_equal(s['acc_lp'][ok], chosen[ok])
                assert np.isnan(s['acc_lp'][~ok]).all()
                np.testing.assert_allclose(s['xacc_lp'], module.fit_magnitude(f['xacc'], ok), equal_nan=True)
                np.testing.assert_allclose(s['angvel_lp'], module.fit_magnitude(gyr, ok), equal_nan=True)


@pytest.mark.parametrize('method', inertial.ACC_SIGNALS)
def test_pages_metadata_and_reconstruction_dependency_boundary(method, tmp_path, monkeypatch):
    configure(monkeypatch, 'prism', method)
    config = tmp_path / 'config.yaml'
    config.write_text(yaml.safe_dump(dict(methods=dict(insole_acc_signal=method))))
    target = tmp_path / 'alignment.json'
    alignfile.write(target, config, {}, [], [], description='test', model={}, takes={})
    document = json.loads(target.read_text())
    meta = document['model']['insole_acc_signal']
    assert meta['method'] == method and meta['gravity_retained']
    assert inertial.acceleration_description(method) in figures.smoothed_like_omc()
    assert (tmp_path / 'reconstruct.py').read_bytes() == (ROOT / 'src/reconstruct.py').read_bytes()
    assert 'from audit_core' not in (tmp_path / 'reconstruct.py').read_text()
    from audit_core.indexnotes import notes_html
    assert inertial.acceleration_description(method) in notes_html('test', 0, tmp_path, target, [])
