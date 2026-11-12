"""Dataset callers retain original observations and actual reference queries."""
import importlib
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from audit_core import configspec, fitting, params as P, pipeline, sigproc


def configure(monkeypatch, dataset, **overrides):
    settings = importlib.import_module(f'audits.{dataset}.settings')
    _, state = settings.load_config(ROOT / f'cfg/audit_{dataset}.yaml')
    state.update(CP_MAX_SHIFT_S=.08, CP_MIN_SPLIT_S=.2, CP_MIN_COMMON_S=.2,
                 MIN_SEARCH_S=.5, MIN_ACTIVE_S=.1, MIN_EXCITATION=.001,
                 MARGIN_RANGE_S=.1, MARGIN_EXCLUDE_MS=50.,
                 CORR_RATES_PPM=configspec.Grid(np.arange(-200., 201., 100.), 200.),
                 CORR_OFFSETS_MS=configspec.Grid(np.arange(-20., 21., 2.), 10.),
                 **overrides)
    if dataset == 'wgpd':
        state.update(WX_RATES_PPM=state['CORR_RATES_PPM'], WX_MIN_COVER_S=.5)
    for k, v in state.items():
        monkeypatch.setattr(settings, k, v, raising=False)
    return P.scope(state)


def correction(n, offset=0.):
    return dict(segs=[(0, n)], offsets=[offset], rates=[0.], centres=[n/200],
                active=[True], cut_times=[], rate_spans=[None], offset_spans=[None])


@pytest.mark.parametrize('x,w,expected', [
    (0., 0., 'unclear'), (0., 100., 'insoles'), (0., None, 'undetermined'),
    (100., 0., 'Xsens'), (100., 100., 'unclear'), (100., None, 'undetermined'),
    (None, 0., 'undetermined'), (None, 100., 'undetermined'), (None, None, 'undetermined')])
def test_walkway_three_state_attribution_and_take_flags(monkeypatch, x, w, expected):
    from audits.wgpd import fit
    with configure(monkeypatch, 'wgpd'):
        def aux(value):
            return None if value is None else dict(active=[True], offsets=[value],
                                                   offset_spans=[(value, value, False)])
        res = dict(L_Foot=correction(1000,100.), R_Foot=correction(1000,100.),
                   checks={'walkway_xsens': dict(xsens=aux(x), released=aux(w), passes=[])})
        status = fit.decide_status({}, res)
        verdict = status['attribution'][0][1]
        assert (expected in verdict if expected in ('unclear','undetermined')
                else verdict == (fit.INSOLES_MOVED if expected == 'insoles' else fit.XSENS_MOVED))
        assert bool(status['flags']) == (expected == 'Xsens')


@pytest.mark.parametrize('offset', [-50., 50.])
def test_prism_audit_saves_selection_support_in_decision_metrics(monkeypatch, offset):
    from audits.prism import fit
    n, fps = 800, 100.
    t = np.arange(n)/fps
    sig = dict(force_sum=10+np.sin(t), newton_refs={})
    data = dict(info={'data_info': {'fps': fps}}, imu={})
    for foot in sigproc.FEET:
        for channel, y in [('acc',10+np.sin(4*t)), ('angvel',2+np.cos(7*t))]:
            sig[f'{foot}_insole_{channel}_matched'] = y + .03*np.sin(9*t)
            sig[f'{foot}_insole_{channel}'] = sig[f'{foot}_insole_{channel}_matched']
            sig[f'{foot}_smpl_{channel}'] = y
        sig[f'{foot}_force'] = 5+np.sin(t)
        data['imu'][foot] = dict(acc_local_raw=np.ones((n,3)),gyr_local_raw=np.ones((n,3)))
    evaluations = []
    def select(tests, breaks, shifts, evaluate, *, sensor, fps, **kwargs):
        ev = evaluate([], [offset]); evaluations.append(ev)
        return pipeline.Selection([], [], [offset], ev, None, [])
    with configure(monkeypatch, 'prism', XSENS_SITES=[]):
        monkeypatch.setattr(fit, 'extract_signals', lambda _: sig)
        monkeypatch.setattr(fit, 'check_fps', lambda _: {})
        monkeypatch.setattr(pipeline, 'select_candidates', select)
        monkeypatch.setattr(fitting, 'find_breakpoints', lambda *a, **kw: ([], [], [offset]))
        # A fixed mapping isolates the final audit caller's sample contract.
        monkeypatch.setattr(fitting, 'correct', lambda *a,**kw: correction(n,offset))
        monkeypatch.setattr(fitting, 'peak_margin', lambda *a,**kw: .5)
        monkeypatch.setattr(fitting, 'residual_breakpoints', lambda *a,**kw: None)
        _, res = fit.audit(data)  # includes the real reporting/decision-metric separation
        expected = (t >= .2) & (t < t[-1]-.19)
        tau = t-offset/1000
        expected &= sigproc.CubicReference.from_samples(np.ones(n),fps).guard(edge_s=.2).query_valid(tau)
        for foot, ev in zip(sigproc.FEET,evaluations):
            np.testing.assert_array_equal(ev.use, expected)
            assert res[foot]['decision_metrics']['ncc'][1] == pytest.approx(ev.ncc,abs=1e-14)


def test_walkway_fit_ignores_finite_placeholders_and_checks_final_queries(monkeypatch):
    from audits.wgpd import fit
    n=1000;t=np.arange(n)/100
    ref=np.column_stack((np.sin(4.3*t)+.3*np.cos(8*t),np.cos(3*t)))
    sensor=ref.copy();sv=np.ones(n,bool);rv=sv.copy()
    sv[600:630]=False;rv[240:270]=False
    with configure(monkeypatch,'wgpd'):
        a=fit.walkway_fit(sensor,ref,np.ones(n,bool),.08,sensor_use=sv,ref_use=rv)
        poisoned_s=sensor.copy();poisoned_r=ref.copy()
        poisoned_s[~sv]=1.e9;poisoned_r[~rv]=-1.e9
        b=fit.walkway_fit(poisoned_s,poisoned_r,np.ones(n,bool),.08,sensor_use=sv,ref_use=rv)
        assert a is not None and a['active']==[True]
        np.testing.assert_allclose(a['offsets'],b['offsets'],atol=1e-10)
        np.testing.assert_allclose(a['rates'],b['rates'],atol=1e-8)
        np.testing.assert_allclose(a['ncc'],b['ncc'],atol=1e-14)
        assert P.CP_MIN_COMMON_S == .2  # auxiliary coverage override is local
        tau=fitting.corrected_times(n,100,a)
        valid=sigproc.decision_reference_support(ref,100,rv)
        assert not (a['decision_use'] & (~sv | ~sigproc.valid_on_grid(valid,t,tau))).any()
        assert a['fine_samples'][0] >= 50
        # The fine rectangle may never include the missing interval, even for its extreme cells.
        box=a['search']['support'][0][-1]
        fr=np.flatnonzero(a['use'])
        supported=sigproc.common_reference_support(t[fr],a['centres'][0],box['rates'],box['offsets'],valid,100)
        assert supported.sum()==a['fine_samples'][0]


def test_walkway_pass_minimum_counts_actual_pairs_after_lag(monkeypatch):
    from audits.wgpd import fit
    n=700;t=np.arange(n)/100
    y=np.column_stack((np.sin(4*t),np.cos(7*t)))
    frames=np.zeros(n,bool);frames[200:350]=True
    valid=np.ones(n,bool);valid[210:280]=False
    r=correction(n)|dict(sen=y,ref=y,use=frames,ref_use=valid,max_shift_s=.1)
    with configure(monkeypatch,'wgpd'):
        assert fit.walkway_lags(r,frames)==[]
        r['ref_use']=np.ones(n,bool)
        result=fit.walkway_lags(r,frames)
        assert len(result)==1 and result[0][2] > .999
        expected=sigproc.ncc0(y[frames],sigproc.at_times(y,t[frames]-result[0][1]/1000,100))
        assert result[0][2] == pytest.approx(expected,abs=1e-12)


def test_shank_sync_excludes_shifted_edges_and_requires_actual_coverage(monkeypatch):
    from audits.wgpd import signals
    n=700;t=np.arange(n)/100
    b=np.sin(4.3*t)+.2*np.cos(12*t)
    a=np.sin(4.3*(t-.03))+.2*np.cos(12*(t-.03))
    with configure(monkeypatch,'wgpd'):
        expected=signals.sync_lag(a,b,np.arange(n))
        assert expected[0] == pytest.approx(30.,abs=.5)
        a[:10]=1.e9;a[-10:]=-1.e9
        np.testing.assert_array_equal(signals.sync_lag(a,b,np.arange(n)),expected)
        a[:420]=np.nan
        assert np.isnan(signals.sync_lag(a,b,np.arange(n))).all()
        assert np.isnan(signals.sync_lag(np.ones(n),np.ones(n),np.arange(n))).all()


def test_kedl_native_gap_support_survives_grid_transfer_and_correction(monkeypatch):
    from audits.kedl import fit
    fps=60.;rel=np.arange(360)/fps;native_t=np.arange(600)/100
    valid=np.ones(600,bool);valid[104:165]=False
    y=np.sin(4.3*native_t)+.2*np.cos(9*native_t)
    sensor=np.sin(4.3*rel)+.2*np.cos(9*rel)
    stack=lambda shown,aligned,refs:tuple(v['acc'][:,None] for v in (shown,aligned,refs))
    with configure(monkeypatch,'kedl'):
        monkeypatch.setattr(fit,'OMC_FPS',100.)
        out=fit.fit_channels(fps,rel,0.,{'acc':(sensor,sensor,np.ones(360,bool))},
                             {'acc':(y,valid)},stack)
        assert out is not None
        assert not out['use0'][62]  # 1.033333 s: nearest native frame would wrongly pass
        assert not (out['use'] & ~sigproc.valid_on_grid(valid,native_t,out['tau'])).any()


def test_humaps_native_runs_used_by_extraction_and_audit(monkeypatch):
    from scipy.spatial.transform import Rotation
    from audits.humaps import fit,signals,settings as S
    fps_o,fps_s=100.,60.;n_o,n_s=600,360
    t_o=np.arange(n_o)/fps_o;t_s=np.arange(n_s)/fps_s
    point=np.column_stack((.05*np.sin(4*t_o),.03*np.cos(7*t_o),np.ones(n_o)))
    lost=np.zeros((n_o,len(S.JOINT_NAMES)),bool)
    for foot in sigproc.FEET:
        lost[134,S.JOINT_NAMES.index(signals.reference_joints(foot)[0])]=True
    feet={f:dict(acc=np.column_stack((.2*np.sin(4*t_s),np.zeros(n_s),np.ones(n_s))),
                 gyr=np.zeros((n_s,3)),force=100+np.sin(t_s)) for f in sigproc.FEET}
    data=dict(fps={'omc':fps_o,'insole':fps_s,'imu':fps_s},
        measures={'weight_kg':70.,'gender':'male','height_m':1.75},
        insoles=dict(feet=feet,data=np.ones(n_s,bool),time=t_s),
        skeleton=dict(t=t_o,lost=lost,joints={j:point for j in S.JOINT_NAMES},
                      foot_rot={s:Rotation.identity(n_o) for s in ('Left','Right')}),imu={'acc':{}})
    with configure(monkeypatch,'humaps',IMU_SITES=[],XSENS_SITES=[],NEWTON_REFS=[],
                   FOOT_CHANNELS=['acc'],INSOLE_ACC_SIGNAL='body'):
        monkeypatch.setattr(signals,'foot_point',lambda *a:(point,np.ones(n_o,bool)))
        monkeypatch.setattr(signals,'centre_of_mass',lambda *a:point)
        original_evaluator=pipeline.evaluator
        native_valid=signals.omc_valid(lost.any(axis=1),fps_o)
        evaluated=[]
        def evaluator(*args,**kwargs):
            evaluate=original_evaluator(*args,**kwargs)
            def checked(*args):
                ev=evaluate(*args)
                assert not (ev.use & ~sigproc.valid_on_grid(native_valid,t_o,ev.times)).any()
                evaluated.append(ev)
                return ev
            return checked
        monkeypatch.setattr(pipeline,'evaluator',evaluator)
        sig,res=fit.audit(data)  # real extraction, search, correction and reporting
        assert evaluated
        for foot in sigproc.FEET:
            assert not sig[f'{foot}_omc_ok'][62]
            assert np.isnan(sig[f'{foot}_ref_at0'][62])
            use_ref=sigproc.valid_on_grid(sig[f'{foot}_omc_valid'],t_o,res[foot]['tau'])
            # The decision cohort recorded by selection is also native-gap safe.
            valid=res[foot]['reporting']['pair']['support_runs']
            for a,b in valid:assert use_ref[a:b].all()


def test_wgpd_audit_transfers_raw_masks_to_auxiliary_fit(monkeypatch):
    from audits.wgpd import fit,metrics
    n=1000;t=np.arange(n)/100
    y=np.column_stack((np.sin(4*t)+10,np.cos(7*t)+2))
    sig={};feet={}
    for foot in sigproc.FEET:
        has=np.ones(n,bool);has[500]=False
        raw=100+np.sin(4*t);raw[~has]=np.nan
        walkway=2+np.sin(4*t);walkway[450]=np.nan
        feet[foot]=dict(data=has,force=raw,walkway=walkway,shank=None,ankle=None)
        sig[foot]=dict(fit=y,fit_ref=y,data=has,xsens_ok=np.ones(n,bool),
                       **{c+'_lp':y[:,i] for i,c in enumerate(sigproc.FOOT_CHANNEL_NAMES)},
                       **{'x'+c+'_lp':y[:,i] for i,c in enumerate(sigproc.FOOT_CHANNEL_NAMES)})
    data=dict(n=n,feet=feet,weight_kg=70.,lowerback=None)
    seen=[]
    def search(sensor,reference,fps,evaluate,**kwargs):
        corr=correction(n,10.);tau=fitting.corrected_times(n,fps,corr)
        ref=sigproc.at_times(reference,tau,fps)
        return pipeline.Selection([],[],[10.],pipeline.PairEvaluation(corr,1.,tau,ref,np.isfinite(ref).all(axis=1)),None,[])
    def auxiliary(sensor,reference,passes,shift,**kwargs):
        seen.append(kwargs);return None
    with configure(monkeypatch,'wgpd'):
        monkeypatch.setattr(fit,'extract',lambda _:sig)
        monkeypatch.setattr(pipeline,'fit_pair',search)
        monkeypatch.setattr(fitting,'peak_margin',lambda *a,**kw:.5)
        monkeypatch.setattr(fitting,'residual_breakpoints',lambda *a,**kw:None)
        monkeypatch.setattr(fit,'walkway_fit',auxiliary)
        monkeypatch.setattr(metrics,'update_report',lambda *a:None)
        _,res=fit.audit(data)
        assert len(seen)==1 and not seen[0]['sensor_use'][450]
        expected=fitting.warp(feet['L_Foot']['data'].astype(float),100,correction(n,10.))>1-1e-9
        np.testing.assert_array_equal(seen[0]['ref_use'],expected)
        assert np.isfinite(res['force']['L_Foot']['lp'][500])
        assert not res['force']['L_Foot']['valid'][500]
