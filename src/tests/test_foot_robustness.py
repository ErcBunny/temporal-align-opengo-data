"""Conditioned marker selection, rotation-equivariant deglitching and physical motion gates."""

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
from audit_core import fitting, geometry, params as P, sigproc
from audits.kedl import settings as K, signals as kedl
from audits.hgom import signals as hgom


@pytest.fixture
def cfg():
    return K.load_config(ROOT/'cfg/audit_kedl.yaml')[1]


def marker_points(n=300):
    # LM/CAL/MM/1MT/5MT, translated away from the missing-marker zero sentinel.
    return np.tile(np.array([[-.16,.05,.04],[-.22,0,0],[-.16,-.05,.04],
                             [0,-.04,0],[0,.04,0]])+[1,1,1],(n,1,1))


@pytest.mark.parametrize('problem', ['missing', 'zero', 'near_collinear'])
def test_lm_first_mm_fallback_and_degenerate(problem):
    points = marker_points()
    _, _, valid, source = kedl.foot_frame(points, 'L', return_source=True)
    assert valid.all() and np.all(source == 1)
    if problem == 'missing': points[100:150,0] = np.nan
    elif problem == 'zero': points[100:150,0] = 0
    else: points[100:150,0] = (points[100:150,3]+points[100:150,4])/2+[0,0,1e-5]
    _, rotation, valid, source = kedl.foot_frame(points,'L',return_source=True)
    assert valid.all() and np.all(source[100:150] == 2)
    np.testing.assert_allclose(np.linalg.det(rotation),1.,atol=1e-14)
    points[100:150,2] = points[100:150,0]
    _, rotation, valid, source = kedl.foot_frame(points,'L',return_source=True)
    assert not valid[100:150].any() and not source[100:150].any()
    assert np.isnan(rotation[100:150]).all()


def test_invisible_unused_mm_does_not_reduce_support(cfg, monkeypatch):
    for k,v in cfg.items(): monkeypatch.setattr(K,k,v,raising=False)
    points=marker_points();markers={f'L{name}':points[:,i] for i,name in enumerate(('LM','CAL','MM','1MT','5MT'))}
    markers['LMM'][:]=np.nan
    with P.scope(cfg): reference=kedl.omc_foot(markers,'L')
    assert reference['valid'].all()
    assert np.all(reference['plane_source']==1)


def test_lm_mm_switches_are_guarded(cfg, monkeypatch):
    for k,v in cfg.items(): monkeypatch.setattr(K,k,v,raising=False)
    points=marker_points();points[130:150,0]=np.nan
    markers={f'L{name}':points[:,i] for i,name in enumerate(('LM','CAL','MM','1MT','5MT'))}
    with P.scope(cfg): reference=kedl.omc_foot(markers,'L')
    assert np.all(reference['plane_source'][130:150]==2)
    pad=round(cfg['OMC_DROPOUT_MARGIN_S']*128)
    assert not reference['valid'][129-pad:151+pad].any()
    assert reference['valid'][:90].all() and reference['valid'][190:].all()


def test_hgom_direct_frame_api_dorsal_polarity_and_ambiguous_guide():
    hee=np.tile([.8,1.,1.],(2,1));toe=np.tile([1.2,1.,1.],(2,1))
    ajc=np.array([[1.,1.,1.05],[1.,1.,.95]])
    dorsal=np.tile([0.,0.,1.],(2,1))
    axes,valid=hgom.foot_frame(hee,ajc,toe,dorsal=dorsal)
    assert valid.all() and (axes[:,2,2]>0).all()
    np.testing.assert_allclose(axes[:,:,0],(toe-ajc)/np.linalg.norm(toe-ajc,axis=1)[:,None])
    np.testing.assert_allclose(np.linalg.det(axes),1.,atol=1e-14)
    flipped,valid=hgom.foot_frame(hee,ajc,toe,dorsal=-dorsal)
    assert valid.all() and (flipped[:,2,2]<0).all()
    np.testing.assert_allclose(flipped[:,:,1:],-axes[:,:,1:])
    _,valid=hgom.foot_frame(hee,ajc,toe,dorsal=np.tile([0.,1.,0.],(2,1)))
    assert not valid.any()
    ajc[:,2]=1.00001
    _,valid=hgom.foot_frame(hee,ajc,toe,dorsal=dorsal)
    assert not valid.any()


def test_hgom_continuous_normal_ignores_jittering_or_missing_fmh():
    n=80
    hee=np.tile([.8,1.,1.],(n,1));toe=np.tile([1.2,1.,1.],(n,1))
    ajc=np.tile([1.,1.,1.05],(n,1))
    raw,valid=hgom.foot_frame(hee,ajc,toe)
    raw[20:40,:,1:] *= -1  # The geometric normal can cross its sign branch.
    dorsal=np.tile([0.,0.,1.],(n,1))
    dorsal[::3] *= -100  # Wrong FMH polarity has a larger triangle area.
    dorsal[10:15]=np.nan
    axes=hgom.continuous_dorsal(raw,valid,dorsal,30,.05)
    np.testing.assert_allclose(axes[:,2,2],axes[0,2,2])
    assert (axes[:,2,2]>0).all()
    np.testing.assert_allclose(np.linalg.det(axes),1.,atol=1e-14)
    np.testing.assert_array_equal(valid,np.ones(n,bool))


def test_hgom_dorsal_votes_flip_split_and_abstain():
    n=100
    hee=np.tile([.8,1.,1.],(n,1));toe=np.tile([1.2,1.,1.],(n,1))
    ajc=np.tile([1.,1.,1.05],(n,1))
    raw,valid=hgom.foot_frame(hee,ajc,toe)
    down=np.tile([0.,0.,-1.],(n,1))
    flipped=hgom.continuous_dorsal(raw,valid,down,30,.05)
    assert (flipped[:,2,2]<0).all()
    np.testing.assert_allclose(flipped[:,:,0],raw[:,:,0])
    perpendicular=np.tile([0.,1.,0.],(n,1))
    abstained=hgom.continuous_dorsal(raw,valid,perpendicular,30,.05)
    np.testing.assert_allclose(abstained,raw)
    valid[30:70]=False
    raw[~valid]=np.nan
    guide=-down;guide[70:]=down[70:]
    split=hgom.continuous_dorsal(raw,valid,guide,30,.05)
    assert (split[:30,2,2]>0).all() and (split[70:,2,2]<0).all()
    assert np.isnan(split[30:70]).all()


def test_coarse_start_with_too_little_reference_overlap(cfg,monkeypatch):
    from audits.kedl import fit
    for k,v in cfg.items(): monkeypatch.setattr(K,k,v,raising=False)
    monkeypatch.setattr(K,'COARSE_SEARCH_S',.05)
    n=1000;t=np.arange(n)/100
    valid=np.zeros(n,bool);valid[400:410]=True
    pr=dict(fps=100.,released=t.copy(),delta=0.,data=np.ones(n,bool),
            ch=dict(acc_m=np.sin(t*8),angvel_m=np.cos(t*7)),
            omc=dict(valid=valid,acc=np.sin(np.arange(1280)/128*8),angvel=np.cos(np.arange(1280)/128*7)))
    pr['observed'] = {c: np.ones(n,bool) for c in ('acc','angvel')}
    # OMC validity follows its own native 128 Hz grid.
    pr['omc']['valid']=np.pad(valid,(0,280))
    with P.scope(cfg): assert fit.coarse_start(pr) is None
    assert pr['delta']==0.
    np.testing.assert_array_equal(pr['released'],t)


def test_hgom_fmh_jitter_does_not_remove_trial_support(monkeypatch):
    from audits.hgom import settings as H
    cfg=H.load_config(ROOT/'cfg/audit_hgom.yaml')[1]
    for k,v in cfg.items(): monkeypatch.setattr(H,k,v,raising=False)
    n=300;markers={}
    for side in ('L','R'):
        for name,point in [('HEE',[.8,1.,1.]),('TOE',[1.2,1.,1.]),('AJC',[1.,1.,1.05]),('FMH',[1.15,1.04,1.])]:
            markers[side+name]=np.tile(point,(n,1))
        markers[side+'FMH'][::3,1]=.96
        markers[side+'FMH'][100:110]=np.nan
    with P.scope(cfg): out=hgom.trial_feet(dict(markers=markers,frames=n,plates=None))
    for ref in out.values():
        assert ref['valid'].all()
        np.testing.assert_allclose(ref['angvel'],0.,atol=1e-12)


def test_mvc_without_reference_pose_keeps_placement():
    from audits.kedl.fit import coarse_start
    pr=dict(omc=dict(valid=np.zeros(300,bool)),delta=1.2,released=np.arange(300)/100)
    before=pr['released'].copy()
    assert coarse_start(pr) is None
    assert pr['delta']==1.2
    np.testing.assert_array_equal(pr['released'],before)


def test_impossible_pose_steps_reject_both_ends():
    axes=Rotation.from_euler('x',np.array([0,0,170,0,0])[:,None],degrees=True).as_matrix()
    keep=geometry.stable_rotation_support(axes,np.ones(5,bool),100,60)
    np.testing.assert_array_equal(keep,[True,False,False,False,True])


def test_near_coincident_triangle_rejected_in_any_units():
    # The angle at a is almost 90 degrees, but a and b are nearly coincident.
    a=np.array([[1.,1.,1.]]);b=a+[0,1e-6,0];c=a+[.2,0,0]
    for scale in (.01,1.,1000.):
        _,valid=geometry.triangle_normal(a*scale,b*scale,c*scale,.15)
        assert not valid.any()


@pytest.mark.parametrize('n',[0,1,5,100])
@pytest.mark.parametrize('margin',[0.,.3])
def test_dropout_guard_has_exact_record_length(n,margin):
    lost=np.zeros(n,bool)
    if n: lost[n//2]=True
    got=geometry.trusted(lost,100,margin)
    expected=np.array([not any(lost[max(0,i-round(100*margin)):min(n,i+round(100*margin)+1)]) for i in range(n)],bool)
    np.testing.assert_array_equal(got,expected)


def test_vector_hampel_is_rotation_equivariant(cfg):
    rng=np.random.default_rng(2026)
    t=np.arange(900)/128
    values=np.column_stack((np.sin(3*t),.6*np.cos(5*t),.3*np.sin(7*t)))+.04*rng.normal(size=(900,3))
    values[[100,400,700]] += [[4,1,-3],[-3,5,2],[2,-4,5]]
    c=Rotation.from_euler('xyz',[37,49,21],degrees=True)
    with P.scope(cfg):
        original=sigproc.hampel_steps(values,128,rotation_invariant=True)
        rotated=sigproc.hampel_steps(c.apply(values),128,rotation_invariant=True)
    assert np.any(original!=values)
    np.testing.assert_allclose(rotated,c.apply(original),atol=2e-12)


def test_robust_angular_speed_invariant_to_fixed_body_frame(cfg):
    t=np.arange(700)/128
    r=Rotation.from_rotvec(np.column_stack((.2*np.sin(3*t),.3*np.cos(5*t),.1*np.sin(7*t))))
    c=Rotation.from_euler('xyz',[37,49,21],degrees=True)
    with P.scope(cfg):
        a=sigproc.omc_angular_speed(r,128,rotation_invariant=True)
        b=sigproc.omc_angular_speed(r*c,128,rotation_invariant=True)
    np.testing.assert_allclose(a,b,atol=1e-10)


def test_weak_physical_motion_flags_without_discarding_finite_fit(cfg):
    n=1000;fps=100.;t=np.arange(n)/fps
    curve=np.column_stack((2*np.sin(12*t),2*np.cos(9*t)))
    with P.scope(cfg):
        normal=fitting.correct(curve,curve,[],[0.],fps,sensor_motion=np.ones(n,bool))
        still=fitting.correct(curve,curve,[],[0.],fps,sensor_motion=np.zeros(n,bool))
    assert normal['active']==[True]
    assert still['active']==[True] and still['fit_status']==['fitted']
    assert still['motion_evidence'][0]['status'] == 'weak motion'
    np.testing.assert_equal(still['offsets'], normal['offsets'])
    np.testing.assert_equal(still['rates'], normal['rates'])


@pytest.mark.parametrize('dataset',['kedl','hgom'])
@pytest.mark.parametrize('key,value',[('foot_min_triangle_sine',0.),('foot_min_triangle_sine',1.),
                                     ('foot_min_triangle_sine',float('nan')),('foot_max_angular_speed_rad_s',-1.),
                                     ('foot_max_angular_speed_rad_s',0.),('foot_max_angular_speed_rad_s',float('inf'))])
def test_geometry_config_rejects_invalid_limits(dataset,key,value,tmp_path):
    import importlib
    settings=importlib.import_module(f'audits.{dataset}.settings')
    config=yaml.safe_load((ROOT/f'cfg/audit_{dataset}.yaml').read_text());config['omc'][key]=value
    path=tmp_path/'config.yaml';path.write_text(yaml.safe_dump(config))
    with pytest.raises((ValueError, SystemExit)): settings.load_config(path)


@pytest.mark.parametrize('key',['acc','angvel'])
@pytest.mark.parametrize('value',[0.,-1.,float('nan'),float('inf')])
def test_motion_config_rejects_invalid_thresholds(key,value,tmp_path):
    config=yaml.safe_load((ROOT/'cfg/audit_kedl.yaml').read_text());config['correction']['motion_thresholds'][key]=value
    path=tmp_path/'config.yaml';path.write_text(yaml.safe_dump(config))
    with pytest.raises(SystemExit): K.load_config(path)
