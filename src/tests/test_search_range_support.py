"""Lag ranges change candidates, never fixed-map decision samples or quality."""
import ast
import importlib
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest
import yaml

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from audit_core import fitting, params as P, pipeline, sigproc

DATASETS=('castellaz','prism','humaps','hgom','kedl','underpressure','wgpd','step2motion','whip')


@pytest.mark.parametrize('dataset',DATASETS)
def test_fixed_mapping_support_scores_margin_and_flags_ignore_search_radius(dataset):
    settings=importlib.import_module(f'audits.{dataset}.settings')
    _,state=settings.load_config(ROOT/f'cfg/audit_{dataset}.yaml')
    fps=30.;t=np.arange(600)/fps
    ref=np.column_stack((np.sin(2.9*t)+.3*np.cos(7.3*t),np.cos(3.7*t)))
    sensor=ref+.02*np.column_stack((np.sin(t),np.cos(t)))
    sensor_valid=np.ones(len(t),bool);sensor_valid[170:180]=False
    ref_valid=np.ones(len(t),bool);ref_valid[350:370]=False
    corr=dict(segs=[(0,len(t))],offsets=[20.],centres=[3.],rates=[0.],active=[True],
              rate_spans=[None],offset_spans=[None])
    evaluated=[]
    for radius in [0.,.1,10.]:
        with P.scope(state|{'CP_MAX_SHIFT_S':radius}):
            mask=np.zeros(len(t),bool);mask[sigproc.scored(len(t),fps)]=True
            mask &= sensor_valid
            with patch.object(fitting,'correct',return_value=corr):
                a=pipeline.evaluator(sensor,ref,fps,mask,use=sensor_valid,ref_use=ref_valid)([],[20.])
            margin=fitting.peak_margin(sensor,ref,corr,fps,use=mask,ref_use=ref_valid)
            quality=fitting.quality_flags(corr|dict(ncc=[0.,a.ncc],margin=margin))
            evaluated.append((a.use,a.ncc,margin,quality))
    for a in evaluated[1:]:
        np.testing.assert_array_equal(a[0],evaluated[0][0])
        assert a[1:]==evaluated[0][1:]


def test_underpressure_original_pair_window_ignores_lag_radius(monkeypatch):
    from audits.underpressure import fit,settings
    _,state=settings.load_config(ROOT/'cfg/audit_underpressure.yaml');settings.apply_settings(state)
    fps=30.;t=np.arange(300)/fps
    s=dict(t=t,data=np.ones(len(t),bool))
    for c in sigproc.FOOT_CHANNEL_NAMES:
        s[c+'_matched']=np.sin(t*(2 if c=='acc' else 3))
        s['xsens_'+c]=s[c+'_matched'].copy()
    windows=[]
    for radius in [.1,100.]:
        monkeypatch.setattr(settings,'CP_MAX_SHIFT_S',radius)
        windows.append(fit.foot_pair(s,t,fps))
    assert windows[0][3]==windows[1][3]
    for i in [1,2,4]:np.testing.assert_array_equal(windows[0][i],windows[1][i])


def test_decisions_check_shifted_reference_edges_without_changing_interpolation():
    fps=10.;t=np.arange(100)/fps;ref=np.column_stack((np.sin(t),np.cos(2*t)))
    corr=dict(segs=[(0,len(t))],offsets=[300.],centres=[0.],rates=[0.])
    with P.scope(dict(EDGE_S=.2)):
        mask=np.zeros(len(t),bool);mask[sigproc.scored(len(t),fps)]=True
        with patch.object(fitting,'correct',return_value=corr):
            result=pipeline.evaluator(ref,ref,fps,mask)([],[300.])
        expected=np.zeros(len(t),bool);expected[5:98]=True
        np.testing.assert_array_equal(result.use,expected)
        prepared=sigproc.CubicReference.from_samples(ref,fps).guard(edge_s=.2)
        np.testing.assert_array_equal(result.reference,prepared.at(t-.3))
        assert not sigproc.decision_reference_support(ref[:0],fps).any()


def test_kedl_search_is_not_skipped_when_lag_radius_exceeds_recording(monkeypatch):
    from audits.kedl import fit,settings
    _,state=settings.load_config(ROOT/'cfg/audit_kedl.yaml');settings.apply_settings(state)
    monkeypatch.setattr(fit,'OMC_FPS',30.)
    monkeypatch.setattr(settings,'CP_MIN_SPLIT_S',.1)
    fps=30.;t=np.arange(120)/fps;y=np.sin(3*t);valid=np.ones(len(t),bool)
    sensor={'acc':(y,y,valid)};refs={'acc':(y,valid)}
    masks=[]
    def evaluator(ins,ref,fps,decision_use,**kwargs):
        masks.append(decision_use.copy());return object()
    monkeypatch.setattr(fit.pipeline,'evaluator',evaluator)
    class ReachedSearch(Exception):pass
    monkeypatch.setattr(fit.fitting,'find_breakpoints',lambda *a,**kw:(_ for _ in ()).throw(ReachedSearch()))
    stack=lambda shown,aligned,refs:tuple(x['acc'][:,None] for x in [shown,aligned,refs])
    for radius in [.1,100.]:
        monkeypatch.setattr(settings,'CP_MAX_SHIFT_S',radius)
        with pytest.raises(ReachedSearch):fit.fit_channels(fps,t,0.,sensor,refs,stack)
    np.testing.assert_array_equal(*masks)


def test_walkway_coarse_uses_real_pairs_without_lag_radius_precrop(monkeypatch):
    from audits.wgpd import fit,settings
    _,state=settings.load_config(ROOT/'cfg/audit_wgpd.yaml');settings.apply_settings(state)
    monkeypatch.setattr(settings,'WX_MIN_COVER_S',1.)
    fps=fit.FPS;t=np.arange(160)/fps
    y=np.column_stack((np.sin(8*t)+.3*np.sin(19*t),np.cos(5*t)))
    actual=[]
    def lag_scores(x,y_at,shifts,min_count=2):
        # The zero-lag rows must remain identical when unrelated candidates widen.
        zero=y_at(np.array([0]))[0];actual.append((x.copy(),zero.copy()))
        assert np.isnan(y_at(np.array([len(t)+1]))).all()
        out=np.full(len(shifts),np.nan);out[shifts==0]=1.;return out
    monkeypatch.setattr(fit,'lag_nccs',lag_scores)
    class ReachedFine(Exception):pass
    monkeypatch.setattr(fit.fitting,'correct',lambda *a,**kw:(_ for _ in ()).throw(ReachedFine()))
    for radius in [.1,1.]:
        with pytest.raises(ReachedFine):fit.walkway_fit(y,y,np.ones(len(t),bool),radius)
    for a,b in zip(actual[0],actual[1]):np.testing.assert_array_equal(a,b)


def test_walkway_lag_scores_reject_out_of_bounds_and_too_little_overlap():
    from audits.wgpd.fit import lag_nccs
    x=np.arange(5.)[:,None]
    def at(shifts):
        y=np.broadcast_to(x,(len(shifts),5,1)).copy()
        y[shifts==1,:3]=np.nan
        return y
    result=lag_nccs(x,at,np.array([0,1]),min_count=3)
    assert result[0]==pytest.approx(1.)
    assert np.isnan(result[1])


def test_walkway_attribution_checks_actual_plateau_not_configured_radius():
    from audits.wgpd.fit import walkway_offset
    r=dict(offsets=[300.],active=[True],offset_spans=[(290.,310.,False)],max_shift_s=.1)
    result=dict(checks={'walkway_xsens':{'xsens':r}})
    assert walkway_offset(result)==300.
    r['max_shift_s']=100.
    assert walkway_offset(result)==300.
    r['offset_spans']=[(290.,310.,True)]
    assert walkway_offset(result) is None


def test_range_configuration_is_independent_and_obsolete_flag_setting_is_rejected(tmp_path):
    from audits.wgpd import settings
    raw=yaml.safe_load((ROOT/'cfg/audit_wgpd.yaml').read_text())
    raw['breakpoints']['max_shift_s']=.01
    p=tmp_path/'config.yaml';p.write_text(yaml.safe_dump(raw))
    settings.load_config(p)
    raw['quality']['shift_edge_s']=.1;p.write_text(yaml.safe_dump(raw))
    with pytest.raises(SystemExit,match='shift_edge_s'):settings.load_config(p)


def test_production_lag_radius_reads_are_confined_to_search_and_configuration():
    allowed={'src/audit_core/fitting.py':{'best_constant_shift','binary_segmentation'},
             'src/audit_core/configspec.py':{'load'},
             'src/audit_core/indexnotes.py':{'split_tests_text'}}
    for path in [*(ROOT/'src/audit_core').glob('*.py'),*(ROOT/'src/audits').glob('*/*.py')]:
        tree=ast.parse(path.read_text());relative=str(path.relative_to(ROOT))
        for function in [n for n in ast.walk(tree) if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))]:
            for node in ast.walk(function):
                reads=(isinstance(node,ast.Attribute) and node.attr=='CP_MAX_SHIFT_S' or
                       isinstance(node,ast.Subscript) and isinstance(node.slice,ast.Constant)
                       and node.slice.value=='CP_MAX_SHIFT_S')
                if reads:assert function.name in allowed.get(relative,set()),(relative,function.name,node.lineno)
