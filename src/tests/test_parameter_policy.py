"""Default-policy drift and measured/derived filter-response regressions."""

import importlib
from pathlib import Path
import sys

import numpy as np
import pytest
import yaml
from scipy.signal import butter, freqz

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
from audit_core import alignfile, policy, params as P


@pytest.mark.parametrize('name', [*policy.REFERENCE_AUDITS, 'imbalansense', 'gaitvibe', 'wipperman'])
def test_all_shipped_configs_and_release_policy(name):
    fps = policy.NATIVE_REFERENCE_FPS.get(name)
    cfg = yaml.safe_load((ROOT/f'cfg/audit_{name}.yaml').read_text())
    policy.validate_defaults(cfg, fps)
    meta = alignfile.preprocessing(cfg)['parameter_policy']
    assert meta['effective_settings']['correction'] == cfg['correction'] if 'correction' in cfg else True
    assert meta['exceptions'] == policy.EXCEPTIONS.get(name, [])
    settings = importlib.import_module(f'audits.{name}.settings')
    settings.load_config(ROOT/f'cfg/audit_{name}.yaml')
    if fps is None:
        assert meta['learned_short_sweep'] == dict(enabled=True, span_ms=400)
    else:
        assert bool(meta['reference_roles'])
        assert meta['derivative_order'] == (
            None if name == 'wgpd' else policy.POSITION_DERIVATIVE_ORDER)
        assert meta['learned_refinement'] is None
        if meta['hampel'] is not None:
            assert meta['hampel']['native_fps'] == fps
            assert meta['hampel']['half_window_frames'] == max(
                2, round(cfg['omc']['glitch_window_s'] * fps))
            assert meta['hampel']['effective_half_window_s'] == pytest.approx(
                meta['hampel']['half_window_frames'] / fps)
        for group in ('breakpoints', 'correction'):
            assert meta['effective_settings'][group] == cfg[group]


def test_custom_values_are_serialized_without_claiming_default_values():
    cfg = yaml.safe_load((ROOT/'cfg/audit_wgpd.yaml').read_text())
    cfg['methods']['fit_lowpass_hz'] = 9
    meta = alignfile.preprocessing(cfg)['parameter_policy']
    assert meta['effective_settings']['methods']['fit_lowpass_hz'] == 9
    assert meta['reference_roles'][0]['analysis_cutoff_hz'] == 9
    with pytest.raises(AssertionError):
        policy.validate_defaults(cfg, 100)


def test_custom_matching_switch_is_visible_in_stage_metadata():
    cfg = yaml.safe_load((ROOT/'cfg/audit_hgom.yaml').read_text())
    cfg['methods']['match_omc'] = False
    meta = policy.describe(cfg)
    for stage in meta['reference_roles']:
        assert stage['sensor_passes'] == dict(acc=0, angvel=0)
        assert not stage['sensor_kernel']
    assert meta['reference_roles'][1]['reference_passes'] == dict(acc=2, angvel=1)


@pytest.mark.parametrize('quiet', [False, True])
def test_cut_location_profile_matches_brute_common_sample_scores(quiet):
    from audit_core import fitting, sigproc
    from audits.prism import settings
    _, cfg = settings.load_config(ROOT/'cfg/audit_prism.yaml')
    fps, n, cut = 20., 400, 200
    rng = np.random.default_rng(731)
    reference_values = rng.normal(size=(n, 2))
    if quiet:
        reference_values[160:240] = 0
    valid = np.ones(n, bool); valid[90:94] = False
    reference = sigproc.CubicReference.from_samples(reference_values, fps, valid).guard(edge_s=.2)
    t = np.arange(n)/fps
    ys = [reference.at(t), reference.at(t-.2)]
    sensor = np.where((np.arange(n)<cut)[:, None], ys[0], ys[1])
    observed = np.ones(n, bool); observed[310:313] = False
    corr = dict(segs=[(0,cut),(cut,n)],cut_times=[cut/fps],offsets=[0.,200.],
                rates=[0.,0.],centres=[5.,15.],active=[True,True])
    before = {k:list(v) for k,v in corr.items()}
    with P.scope(cfg):
        location = fitting.breakpoint_locations(sensor, reference_values, fps, corr,
            use=observed, reference=reference)[0]
        common = observed & np.isfinite(sensor).all(1) & np.isfinite(ys[0]).all(1) & np.isfinite(ys[1]).all(1)
        common[:4] = False; common[-4:] = False
        cuts = np.arange(60, n-60+1)
        scores = np.array([sigproc.ncc0(sensor[common], np.where((np.arange(n)<k)[:,None], *ys)[common])
                           for k in cuts])
        near = scores >= scores.max()-P.RATE_PLATEAU_TOL
        runs = [[int(cuts[a]), int(cuts[a+length-1])] for a,length in sigproc.runs(near)]
        assert location['peak_ncc'] == pytest.approx(scores.max(),abs=2e-14)
        assert location['plateau_frames'] == runs
        assert location['selected_ncc'] == pytest.approx(1.,abs=2e-14)
        assert location['support_frames'] == int(common.sum())
        if quiet:
            assert location['width_s'] > 3 and location['status'] == 'uncertain'
        else:
            assert location['status'] == 'frame resolved'
    assert corr == before  # diagnostics never rewrite the applied map


def amplitude(signal, t, frequency):
    keep = slice(500, -500)
    return 2*abs(np.mean(signal[keep]*np.exp(-2j*np.pi*frequency*t[keep])))


def test_measured_and_derived_real_callers_have_the_declared_response():
    from audits.hgom import settings as h, signals as hs
    from audits.wgpd import settings as w, signals as ws
    from audits.underpressure import settings as u, signals as us
    from audit_core import sigproc
    fps, frequency = 100., 7.
    t = np.arange(10000)/fps
    v = np.column_stack((10+np.sin(2*np.pi*frequency*t), np.zeros((len(t), 2))))
    zero = np.zeros_like(v)
    _, hc = h.load_config(ROOT/'cfg/audit_hgom.yaml')
    _, wc = w.load_config(ROOT/'cfg/audit_wgpd.yaml')
    _, uc = u.load_config(ROOT/'cfg/audit_underpressure.yaml')
    with P.scope(hc):
        # Dataset module constants are process-wide; restore each touched setting.
        from unittest.mock import patch
        from contextlib import ExitStack
        with ExitStack() as stack:
            for k, x in hc.items(): stack.enter_context(patch.object(h, k, x, create=True))
            measured = hs.magnitudes(v/hc['G'], zero, fps)['acc_m']
            derived = hs.magnitudes(v/hc['G'], zero, fps, derived=True)['acc_m']
            shared = np.linalg.norm(sigproc.match_omc(v, fps), axis=1)
            np.testing.assert_allclose(derived, shared, atol=1e-12)
    with ExitStack() as stack:
        for k,x in wc.items(): stack.enter_context(patch.object(w,k,x,create=True))
        other_measured = ws.fit_magnitude(v, np.ones(len(v), bool))
    with ExitStack() as stack:
        for k,x in uc.items(): stack.enter_context(patch.object(u,k,x,create=True))
        other_derived = np.linalg.norm(us.matched(v, fps, reference_fps=fps), axis=1)
    np.testing.assert_allclose(measured, other_measured, atol=1e-12)
    np.testing.assert_allclose(derived, other_derived, atol=1e-12)
    b,a = butter(4, 7/(fps/2))
    gain = abs(freqz(b,a,worN=[2*np.pi*frequency/fps])[1][0])**2
    kernel_gain = (4+2*np.cos(2*np.pi*frequency/fps))/6
    assert amplitude(measured-10,t,frequency) == pytest.approx(gain, abs=1e-8)
    assert amplitude(derived-10,t,frequency) == pytest.approx(gain**2*kernel_gain**2, abs=1e-8)


@pytest.mark.parametrize('fps', [25, 30, 100, 128, 240])
def test_pose_protection_is_timed_on_the_native_grid(fps):
    valid = np.ones(1000, bool); valid[500] = False
    supported = policy.pose_support(valid, fps)
    half = int(np.ceil(.3*fps))
    assert not supported[500-half:501+half].any()
    assert supported[499-half] and supported[501+half]



def test_effective_low_rate_hampel_and_stage_differences():
    for name,fps,half in [('whip',30,2),('step2motion',25,2),('humaps',120,5)]:
        cfg=yaml.safe_load((ROOT/f'cfg/audit_{name}.yaml').read_text())
        meta=policy.describe(cfg)
        assert meta['hampel']['half_window_frames']==half
        assert meta['hampel']['effective_half_window_s']==half/fps
    for name,stage in [('kedl','xsens_suit'),('hgom','master_to_qtm')]:
        cfg=yaml.safe_load((ROOT/f'cfg/audit_{name}.yaml').read_text())
        assert stage in {v['stage'] for v in policy.describe(cfg)['reference_roles']}
