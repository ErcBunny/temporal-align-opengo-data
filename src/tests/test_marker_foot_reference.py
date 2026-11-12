"""Independent geometry and adapter checks for KEDL/HGOM optical foot references."""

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
from audit_core import params as P, sigproc
from audits.kedl import signals as kedl
from audits.hgom import signals as hgom


def motion(n=400):
    t = np.arange(n)/100
    r = Rotation.from_euler('xyz', np.column_stack((.2*np.sin(t), .3*np.cos(2*t), .4*np.sin(3*t))))
    origin = np.column_stack((1+.1*np.sin(t), 1+.1*np.cos(t), 1+.1*np.sin(2*t)))
    return origin, r


def kedl_points(side, n=400):
    # Local xyz, with z dorsal; the KEDL world is y-up in natural stance.
    sign = 1 if side == 'L' else -1
    local = np.array([[-.16, sign*.045, 0], [-.21, 0, -.03],
                      [-.16, -sign*.045, 0], [0, -sign*.04, 0], [0, sign*.04, 0]])
    origin, r = motion(n)
    return origin[:, None]+np.einsum('nij,kj->nki', r.as_matrix(), local), origin, r


@pytest.mark.parametrize('side', ['L', 'R'])
def test_kedl_projection_origin_axes_and_dorsal_sign(side):
    points, expected_origin, expected_r = kedl_points(side)
    origin, rotation, valid = kedl.foot_frame(points, side)
    assert valid.all()
    np.testing.assert_allclose(origin, expected_origin, atol=1e-14)
    np.testing.assert_allclose(rotation, expected_r.as_matrix(), atol=1e-14)
    np.testing.assert_allclose(np.linalg.det(rotation), 1., atol=1e-14)
    # Sign follows the foot through inversion, rather than flipping to world-up.
    inverted = Rotation.from_euler('x', np.pi).apply(points.reshape(-1, 3)).reshape(points.shape)
    _, inv_r, inv_valid = kedl.foot_frame(inverted, side)
    assert inv_valid.all()
    np.testing.assert_allclose(inv_r, Rotation.from_euler('x', np.pi).as_matrix() @ rotation, atol=1e-14)


def test_kedl_nonplanar_markers_match_independent_plane_projection():
    points, _, _ = kedl_points('L', 1)
    points[0, [0, 2, 3, 4], 2] += [.009, -.004, .002, -.006]
    origin, rotation, valid = kedl.foot_frame(points, 'L')
    plane = points[0, [0, 3, 4]]
    centre = plane.mean(0)
    _, eigenvectors = np.linalg.eigh((plane-centre).T @ (plane-centre))
    normal = eigenvectors[:, 0]
    projected = np.array([p-np.dot(p-centre, normal)*normal for p in points[0]])
    m = (projected[3]+projected[4])/2
    x = m-projected[1]; x /= np.linalg.norm(x)
    assert valid[0]
    np.testing.assert_allclose(origin[0], m, atol=1e-14)
    np.testing.assert_allclose(rotation[0, :, 0], x, atol=1e-14)
    assert abs(np.dot(rotation[0, :, 2], normal)) == pytest.approx(1.)
    raw_x = (points[0, 3]+points[0, 4])/2-points[0, 1]
    raw_x /= np.linalg.norm(raw_x)
    assert not np.allclose(x, raw_x)


@pytest.mark.parametrize('side', ['L', 'R'])
def test_kedl_natural_stance_z_is_world_y_up(side):
    points, origin, r = kedl_points(side, 1)
    local = r.inv().apply(points[0]-origin[0])
    to_world = Rotation.from_euler('x', -np.pi/2)
    standing = to_world.apply(local)+[1, 1, 1]
    _, axes, valid = kedl.foot_frame(standing[None], side)
    assert valid[0]
    np.testing.assert_allclose(axes[0, :, 2], [0, 1, 0], atol=1e-14)


def hgom_points(n=400):
    origin, r = motion(n)
    # x is AJC->TOE; heel lies behind and below that axis.
    return [origin+r.apply(p) for p in ([-.23, 0, -.08], [-.16, 0, 0], [0, 0, 0])], origin, r


def test_hgom_plane_forward_axis_and_dorsal_sign():
    points, _, expected = hgom_points()
    rotation, valid = hgom.foot_frame(*points)
    assert valid.all()
    np.testing.assert_allclose(rotation, expected.as_matrix(), atol=1e-14)
    np.testing.assert_allclose(np.linalg.det(rotation), 1., atol=1e-14)
    # In natural stance the heel is on the ground below the ankle; z must point up.
    r, ok = hgom.foot_frame(np.array([[.8, 1., 0.]]), np.array([[1., 1., .1]]), np.array([[1.2, 1., 0.]]))
    assert ok[0] and r[0, 2, 2] > 0
    inverted = [Rotation.from_euler('x', np.pi).apply(p) for p in points]
    inv_r, inv_valid = hgom.foot_frame(*inverted)
    assert inv_valid.all()
    np.testing.assert_allclose(inv_r, Rotation.from_euler('x', np.pi).as_matrix() @ rotation, atol=1e-14)


@pytest.fixture(params=['kedl', 'hgom'])
def marker_adapter(request, monkeypatch):
    dataset = request.param
    settings = importlib.import_module(f'audits.{dataset}.settings')
    _, cfg = settings.load_config(ROOT/f'cfg/audit_{dataset}.yaml')
    for k, v in cfg.items():
        monkeypatch.setattr(settings, k, v, raising=False)
    markers = {}
    origin, r = motion()
    for side in ('L', 'R'):
        if dataset == 'kedl':
            points, _, _ = kedl_points(side)
            markers.update({side+name: points[:, k].copy() for k, name in enumerate(('LM', 'CAL', 'MM', '1MT', '5MT'))})
        else:
            points, _, _ = hgom_points()
            markers.update({side+name: p.copy() for name, p in zip(('HEE', 'AJC', 'TOE'), points)})
            markers[side+'FMH'] = origin+r.apply([0, .05 if side == 'R' else -.05, 0])
    rec = dict(markers=markers, frames=len(origin), plates=None)
    def extract():
        with P.scope(cfg):
            return ({f:kedl.omc_foot(markers, side) for f, side in settings.SIDE.items()} if dataset == 'kedl'
                    else hgom.trial_feet(rec))
    return dataset, settings, cfg, rec, origin, r, extract


def test_adapters_differentiate_configured_fixed_point(marker_adapter, monkeypatch):
    dataset, settings, cfg, rec, origin, r, extract = marker_adapter
    angular = []
    for offset in ([0., 0., 0.], [-.06, .02, -.04]):
        monkeypatch.setattr(settings, 'FOOT_OFFSET_M', offset)
        with patch.object(sigproc, 'omc_derivative', wraps=sigproc.omc_derivative) as derivative:
            out = extract()
        expected = origin+r.apply(offset)
        assert len(derivative.call_args_list) == 2
        for call in derivative.call_args_list:
            np.testing.assert_allclose(call.args[0], expected, atol=1e-14)
        with P.scope(cfg):
            expected_gyro = sigproc.omc_angular_speed(r, settings.OMC_FPS, rotation_invariant=True)
        for foot in settings.FEET:
            np.testing.assert_allclose(out[foot]['angvel'], expected_gyro, atol=1e-11)
        angular.append(out['L_Foot']['angvel'])
    np.testing.assert_array_equal(*angular)


@pytest.mark.parametrize('bad', ['missing', 'zero', 'collinear', 'all_missing', 'one_pose'])
def test_invalid_pose_support_is_excluded(marker_adapter, bad):
    dataset, settings, _, rec, _, _, extract = marker_adapter
    mk = rec['markers']; a, b = 180, 190
    key = 'LLM' if dataset == 'kedl' else 'LAJC'
    if bad == 'missing':
        mk[key][a:b] = np.nan
        if dataset == 'kedl': mk['LMM'][a:b] = np.nan
    elif bad == 'zero':
        mk[key][a:b] = 0
        if dataset == 'kedl': mk['LMM'][a:b] = 0
    elif bad == 'collinear':
        names = ('LM', 'CAL', 'MM', '1MT', '5MT') if dataset == 'kedl' else ('HEE', 'AJC', 'TOE')
        for k, name in enumerate(names):
            mk['L'+name][a:b] = [1+k*.1, 1, 1]
    else:
        mk[key][:] = np.nan
        if dataset == 'kedl': mk['LMM'][:] = np.nan
        if bad == 'one_pose':
            # One isolated pose cannot define a processing rotation sequence.
            mk[key][200] = [1, 1, 1]
            if dataset == 'kedl': mk['LMM'][200] = [1, 1, 1]
    out = extract()
    if bad in ('all_missing', 'one_pose'):
        assert np.isnan(out['L_Foot']['acc']).all()
        assert not out['L_Foot']['valid'].any()
    else:
        margin = round(settings.OMC_DROPOUT_MARGIN_S*settings.OMC_FPS)
        expected = np.ones(rec['frames'], bool); expected[a-margin:b+margin] = False
        np.testing.assert_array_equal(out['L_Foot']['valid'], expected)
        assert np.isnan(out['L_Foot']['acc'][~expected]).all()
        assert np.isnan(out['L_Foot']['angvel'][~expected]).all()
    assert out['R_Foot']['valid'].all()


def test_wholly_absent_marker_key(marker_adapter):
    dataset, _, _, rec, _, _, extract = marker_adapter
    del rec['markers']['LLM' if dataset == 'kedl' else 'LAJC']
    out = extract()
    if dataset == 'kedl':
        assert out['L_Foot']['valid'].all()
        assert np.all(out['L_Foot']['plane_source'] == 2)
        del rec['markers']['LMM']
        assert extract()['L_Foot'] is None
    else:
        assert not out['L_Foot']['valid'].any()
        assert np.isnan(out['L_Foot']['acc']).all()
        assert np.isnan(out['L_Foot']['angvel']).all()
    assert out['R_Foot']['valid'].all()


def test_hgom_plate_assignment_independent_of_ajc(monkeypatch):
    from audits.hgom import settings as S
    _, cfg = S.load_config(ROOT/'cfg/audit_hgom.yaml')
    for k,v in cfg.items():
        monkeypatch.setattr(S,k,v,raising=False)
    n=400; mk={}
    for side, shift in [('L',0),('R',3)]:
        for name, point in [('HEE',[.8+shift,1.,.1]),('AJC',[1.+shift,1.,.2]),
                            ('TOE',[1.2+shift,1.,.1]),('FMH',[1.2+shift,1.05 if side=='R' else .95,.1])]:
            mk[side+name]=np.tile(point,(n,1))
    rec=dict(markers=mk,frames=n,plates=dict(fz=np.full((n,1),100.),fps=100.,boxes=[(.7,1.3,.8,1.2)]))
    with P.scope(cfg):
        before=hgom.trial_feet(rec)
        del mk['LAJC']
        after=hgom.trial_feet(rec)
        np.testing.assert_array_equal(before['L_Foot']['plate'],after['L_Foot']['plate'])
        np.testing.assert_allclose(after['L_Foot']['plate'],100.)
        assert np.isnan(after['L_Foot']['acc']).all()
        mk['LAJC']=np.tile([1.,1.,.2],(n,1))
        mk['LFMH'][:]=[7.,-7.,.1]
        moved=hgom.trial_feet(rec)
        np.testing.assert_array_equal(before['L_Foot']['acc'],moved['L_Foot']['acc'])
        np.testing.assert_array_equal(before['L_Foot']['angvel'],moved['L_Foot']['angvel'])
        assert np.isnan(moved['L_Foot']['plate']).all()


def test_kedl_point_metadata_reaches_alignment_file(tmp_path, monkeypatch):
    from audits.kedl import settings as S, results, report
    _, cfg = S.load_config(ROOT/'cfg/audit_kedl.yaml')
    for k,v in cfg.items():
        monkeypatch.setattr(S,k,v,raising=False)
    from audit_core import figures
    for key,value in S.NEWTON_LABELS.items():
        monkeypatch.setitem(figures.NEWTON_LABELS,key,value)
    n=400; markers={}
    for side in 'LR':
        points,_,_=kedl_points(side,n)
        markers.update({side+name:points[:,k] for k,name in enumerate(('LM','CAL','MM','1MT','5MT'))})
    # A complete synthetic saved fit exercises result projection and release serialization.
    pair=dict(segs=[(0,n)], cut_times=[], breakpoints=[], offsets=[0.], centres=[2.], rates=[0.],
              rate_widths=[0.], rate_spans=[None], offset_spans=[None], ellipses=[None],
              fit_status=['active'], fine_samples=[n], rate_search=[dict(status='resolved')],
              ncc=(.9,.95), rms=(1.,.5), margin=.5, active=[True], ncc_channels={},
              reporting={}, decision_metrics={}, centres_q=[2.])
    with P.scope(cfg):
        sig=dict(xsens=None, feet={f:dict(fps=100., delta=0., released=np.arange(n)/100.,
                                        omc=kedl.omc_foot(markers,side)) for f,side in S.SIDE.items()},
                 authors={}, shoe_m=.27, n_qtm=n, insole_t0_ms={f:0. for f in S.FEET},
                 insole_step_ms={f:10. for f in S.FEET})
        val=dict(newton=dict(ncc={}), treadmill={f:dict(ncc=(.9,.95)) for f in S.FEET})
        pair.update(normalization=None, motion_evidence=[])
        summary=results.summarize(sig,{f:pair for f in S.FEET},val,{},None,{})
        path=tmp_path/'kedl_alignment.json'
        report.write_alignment(path,[('synthetic/walk','walk',summary)],[],ROOT/'cfg/audit_kedl.yaml')
        inactive = dict(summary, R_Foot=dict(summary['R_Foot'], active=[False], rates=[float('nan')]))
        report.write_index(tmp_path,[('synthetic/walk','walk',inactive)],[],path)
        assert (tmp_path/'index.html').is_file()
        assert 'weak motion' in report.inactive_text()
    saved=json.loads(path.read_text())
    for f in S.FEET:
        assert saved['takes']['synthetic/walk']['feet'][f]['omc_point']==dict(origin='M',offset_m=cfg['FOOT_OFFSET_M'])
    assert not (tmp_path/'reconstruct.py').exists()
    assert 'CAL_proj' in saved['model']['omc_point']


@pytest.mark.parametrize('dataset,section,key', [('kedl','omc','sole_point'),('kedl','omc','flat_min_force_n'),
                                                ('kedl','omc','flat_max_angvel'),('hgom','methods','foot_point_m')])
def test_legacy_point_configuration_requires_migration(dataset,section,key,tmp_path):
    settings=importlib.import_module(f'audits.{dataset}.settings')
    cfg=yaml.safe_load((ROOT/f'cfg/audit_{dataset}.yaml').read_text())
    cfg[section][key]=.5
    path=tmp_path/'old.yaml'; path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(SystemExit,match=key):
        settings.load_config(path)
