"""Fine-search support, gap safety, full-box refresh, and CPU/shared CUDA parity.

Requires pytest and the audit environment; see src/tests/README.md for device-separated commands.
"""
import os
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
from audit_core import accel, correction_costs, fitting, params as P, runner, sigproc
from audit_core.configspec import Grid


def settings(adaptive=False):
    from audits.prism.settings import apply_settings, load_config
    apply_settings(load_config(ROOT / 'cfg/audit_prism.yaml')[1])
    P.RATE_REFINEMENT = dict(P.RATE_REFINEMENT, enabled=adaptive)
    accel._mode=None


def wave(t):
    return np.column_stack([np.sin(5.1*t)+.3*np.cos(11.3*t), np.cos(3.7*t)+.6*np.sin(7.9*t)])


def test_gap_between_valid_corners_and_long_record():
    valid = np.ones(2101, bool)
    valid[1000] = False
    # All four corners read 9 or 11 s, both valid; the centre reads a hole at 10 s.
    assert not sigproc.common_reference_support(np.array([10.]), 10., [-1000, 1000], [-1000, 1000], valid, 100)[0]
    valid[:] = True
    assert sigproc.common_reference_support(np.array([10.]), 10., [-1000, 1000], [-1000, 1000], valid, 100)[0]
    # Rate uncertainty over a long recording removes seconds, not just a few frames.
    t = np.arange(100001)/100
    common = sigproc.common_reference_support(t, 500., [-10000, 10000], [-50, 50], np.ones(len(t), bool), 100)
    assert not common[:500].any() and not common[-500:].any()
    assert common[600:-600].all()
    # Either sign may query across a sensor segment boundary; only reference validity matters.
    for off in [-1000, 1000]:
        assert sigproc.common_reference_support(np.arange(10., 20., .1), 15., [0, 0], [off, off], valid, 100)[:5].all()


def test_reference_never_bridges_a_gap():
    settings()
    x = np.zeros((101, 2));x[61:] = 100
    valid = np.ones(101, bool);valid[40:61] = False
    ref = sigproc.CubicReference.from_samples(x, 10, valid)
    np.testing.assert_array_equal(ref.at(np.arange(40) / 10), 0)
    np.testing.assert_array_equal(ref.at(np.arange(61, 101) / 10), 100)
    assert np.isnan(ref.at(np.arange(40, 61) / 10)).all()


def test_expansion_recomputes_every_cell_and_offset_stays_inside():
    settings();t=np.arange(600)/100;ref=wave(t)
    calls=[]
    def coarse(ref, ts, x, rates, offs, *args):
        return -(rates/1000)**2-offs**2  # deliberately nominates the wrong offset basin
    def fixed(ref, ts, x, xx, rates, offs, *args):
        calls.append((ts.copy(), rates.copy(), offs.copy()))
        return .9-.001*(rates/1000)**2-.002*((offs-18)/10)**2 + len(ts)*1e-6
    with patch.object(accel,'intersection_nccs',side_effect=coarse), \
         patch.object(accel,'cell_nccs',side_effect=fixed), \
         patch.object(P,'CORR_RATES_PPM',Grid(np.arange(-1000.,1001.,100),500.)), \
         patch.object(P,'CORR_OFFSETS_MS',Grid(np.arange(-30.,31.),10.)), \
         patch.object(P,'MIN_ACTIVE_S',0.), patch.object(P,'RATE_PLATEAU_TOL',1e-5), \
         patch.object(P,'ELLIPSE_FIT_DROP',1e-4):
        c=fitting.correct(ref,ref,[],[0.],100)
    h=c['search']['support'][0];fine=c['search']['fine'][0]
    assert len(h)>=2,h
    assert h[-1]['samples'] < h[0]['samples'],h
    assert len(calls)==len(h)+1  # full matrix on every iteration, plus final in-box slice
    for call,entry in zip(calls,h):
        nr=round((entry['rates'][1]-entry['rates'][0])/100)+1
        no=round(entry['offsets'][1]-entry['offsets'][0])+1
        assert len(call[1])==nr*no
        assert len(call[0])==entry['samples']
    expected=.9-.001*(fine['rates'][:,None]/1000)**2-.002*((fine['offsets'][None,:]-18)/10)**2+h[-1]['samples']*1e-6
    np.testing.assert_allclose(fine['grid'],expected,atol=1e-15)
    assert abs(c['offsets'][0]-18)<1e-8
    assert fine['offsets'][0]<=calls[-1][2].min()<=calls[-1][2].max()<=fine['offsets'][-1]


def test_multiple_proposals_share_one_fine_support():
    settings();t=np.arange(600)/100;ref=wave(t)
    def coarse(ref,ts,x,rates,offs,*args):
        return .9-.01*(rates/1000)**2-.01*((np.abs(offs)-20)/10)**2
    with patch.object(accel,'intersection_nccs',side_effect=coarse), \
         patch.object(P,'CORR_RATES_PPM',Grid(np.arange(-1000.,1001.,100),500.)), \
         patch.object(P,'CORR_OFFSETS_MS',Grid(np.arange(-30.,31.),10.)):
        c=fitting.correct(ref,ref,[],[0.],100)
    h=c['search']['support'][0][0]
    assert h['offsets'][0]<=-20 and h['offsets'][1]>=20,h
    assert c['active']==[True]
    from audit_core.alignfile import segments_json
    exported=segments_json(c)[0]
    assert exported['fit_status']=='fitted'
    assert exported['fine_samples']==c['search']['support'][0][-1]['samples']


def test_empty_and_constant_are_explicitly_unfitted():
    settings()
    for ref,mask in [(np.ones((600,2)),np.ones(600,bool)),(wave(np.arange(600)/100),np.zeros(600,bool))]:
        c=fitting.correct(ref,ref,[],[23.],100,ref_use=mask)
        assert c['active']==[False] and np.isnan(c['rates'][0])
        assert c['offsets']==[23.] and c['search']['fine']==[None] and c['ellipses']==[None]
        assert c['fit_status']==['undefined coarse NCC' if mask.any() else 'cannot_normalize']


def _parity_case():
    settings();fps=100.;t=np.arange(1300)/fps;valid=np.ones(len(t),bool);valid[340:370]=False
    y=wave(t);sensor=wave(t-.023+.0004*(t-6.5))
    dense=sigproc.CubicReference.from_samples(y,fps,valid)
    rr,oo=np.meshgrid(np.arange(-1000.,1001.,200),np.arange(-50.,51.,5),indexing='ij')
    rr,oo=rr.ravel(),oo.ravel();x=np.ascontiguousarray(sensor.T)
    args=(dense,t,x,None,rr,oo,6.5)
    coarse=correction_costs.numpy_scores(*args,ref_use=valid)
    support=sigproc.common_reference_support(t,6.5,[-1000,1000],[-50,50],valid,fps)
    ft=np.ascontiguousarray(t[support]);fx=sensor[support];fx=np.ascontiguousarray((fx-fx.mean(0)).T);xx=np.vdot(fx,fx)
    fine=accel._cell_nccs_numpy(dense,ft,fx,xx,rr,oo,6.5)
    return dense,t,x,rr,oo,valid,coarse,ft,fx,xx,fine


@patch.dict(os.environ, {'AUDIT_DEVICE':'cuda'})
def test_cpu_local_and_shared_cuda_objectives():
    if not accel.cuda_available():
        pytest.skip('CUDA/Triton unavailable')
    dense,t,x,rr,oo,valid,coarse,ft,fx,xx,fine=_parity_case()
    def check(expected_mode):
        accel._mode=None
        assert accel.mode() == expected_mode
        ref=accel.reference(dense)
        got=accel.intersection_nccs(ref,t,x,rr,oo,6.5,valid)
        np.testing.assert_allclose(got,coarse,atol=3e-12,rtol=0)
        rejected=accel.intersection_nccs(ref,t,x,rr,oo,6.5,valid,len(t)+1)
        assert np.isneginf(rejected).all()  # explicit support floor reaches local and shared CUDA
        got=accel.cell_nccs(ref,ft,fx,xx,rr,oo,6.5)
        np.testing.assert_allclose(got,fine,atol=3e-12,rtol=0)
        # Same arrays use the remote cache; a new support must replace it.
        np.testing.assert_allclose(accel.cell_nccs(ref,ft,fx,xx,rr,oo,6.5),fine,atol=3e-12,rtol=0)
        np.testing.assert_allclose(accel.intersection_nccs(ref,t,x,rr,oo,6.5,valid),coarse,atol=3e-12,rtol=0)
        np.testing.assert_allclose(accel.cell_nccs(ref,ft,fx,xx,rr,oo,6.5),fine,atol=3e-12,rtol=0)
    check('local')
    with runner.gpu_server():
        try:check('remote')
        finally:
            if accel._client is not None:accel._client.conn.close()
            accel._client=None;accel._mode=None


@patch.dict(os.environ, {'AUDIT_DEVICE':'cuda'})
def test_large_dc_and_bounded_gpu_batches():
    if not accel.cuda_available():
        pytest.skip('CUDA/Triton unavailable')
    accel._mode=None
    dense,t,x,rr,oo,valid,coarse,ft,fx,xx,fine=_parity_case()
    # Large channel means must not cancel the small variance defining NCC.
    coeff=dense.coefficients.copy();coeff[:,3,:]+=1e7
    shifted=replace(dense,coefficients=coeff)
    cpu=accel._cell_nccs_numpy(shifted,ft,fx,xx,rr,oo,6.5)
    gpu=accel._cell_nccs_cuda(accel._gpu_reference(shifted),ft,fx,xx,rr,oo,6.5)
    assert np.isfinite(gpu).all()
    np.testing.assert_allclose(gpu,cpu,atol=1e-9,rtol=0)
    np.testing.assert_allclose(gpu,fine,atol=1e-8,rtol=0)
    with patch.object(accel,'CELL_MOMENT_ELEMENTS',80):
        got=accel._cell_nccs_cuda(accel._gpu_reference(dense),ft,fx,xx,rr,oo,6.5)
        np.testing.assert_allclose(got,fine,atol=3e-12,rtol=0)
        got=correction_costs.cuda_scores(accel._gpu_reference(dense),t,x,None,rr,oo,6.5,
                ref_use=valid)
        np.testing.assert_allclose(got,coarse,atol=3e-12,rtol=0)


def test_real_periodic_modes_are_preserved_without_fake_ellipse():
    from scipy.ndimage import label
    settings();fps=100.;t=np.arange(2000)/fps
    def periodic(t):
        return np.column_stack([np.sin(2*np.pi*t)+.2*np.sin(4*np.pi*t),np.cos(2*np.pi*t)])
    with patch.object(P,'CORR_RATES_PPM',Grid(np.arange(-2000.,2001.,100),500.)), \
         patch.object(P,'CORR_OFFSETS_MS',Grid(np.arange(-1200.,1201.,10),100.)):
        c=fitting.correct(periodic(t-.11),periodic(t),[],[0.],fps)
    fine=c['search']['fine'][0];assert fine is not None
    g=fine['grid'];components=label(g>=g.max()-P.RATE_PLATEAU_TOL,np.ones((3,3)))[1]
    assert components==3,components
    assert c['ellipses']==[None]
    assert min(abs(c['offsets'][0]-off) for off in [-890.,110.,1110.])<.05


def test_no_finite_jump_when_one_query_crosses_record_end():
    settings();fps=100.;t=np.arange(500)/fps;reference=wave(t)
    dense=sigproc.CubicReference.from_samples(reference,fps)
    ts=t[20:480];sensor=wave(ts+.2)+.03*wave(ts*1.17);sensor[-1]+=50
    valid=np.ones(len(t),bool)
    support=sigproc.common_reference_support(ts,2.5,[0,0],[-201,-199],valid,fps)
    x=sensor[support];x=np.ascontiguousarray((x-x.mean(0)).T)
    hard_jumps=[];fixed_jumps=[]
    for eps in [1e-2,1e-3,1e-4]:
        offsets=np.array([-200.-eps,-200.+eps]);rates=np.zeros(2)
        hard=correction_costs.numpy_scores(dense,ts,np.ascontiguousarray(sensor.T),None,rates,offsets,2.5,
                ref_use=valid)
        fixed=accel._cell_nccs_numpy(dense,ts[support],x,np.vdot(x,x),rates,offsets,2.5)
        hard_jumps.append(abs(hard[1]-hard[0]));fixed_jumps.append(abs(fixed[1]-fixed[0]))
    assert min(hard_jumps)>.1,hard_jumps
    assert fixed_jumps[-1]<fixed_jumps[0]*.011,fixed_jumps
    assert fixed_jumps[-1]<1e-8,fixed_jumps


def test_nearly_tied_top_refinement_is_bounded():
    settings()
    # A nearly tied edge must not extrapolate outside the support-defining box.
    v=np.array([.8,.9-2.0001e-12,.9-1e-12,.9,.9-1e-12,.8])
    for j in range(len(v)):
        assert abs(fitting.parabolic_step(v,j))<=.5
    assert 1.5<=fitting.peak_position(v)<=4.5


def test_adaptive_rate_grid_resolves_narrow_peak_and_reuses_rows():
    settings(adaptive=True)
    rr, oo = np.arange(-400., 401., 20), np.arange(-6., 6.01, .5)
    def surface(r):
        return .95 - .0003 * ((r[:, None] + 95.3) / 5.5) ** 2 - .0003 * (oo[None, :] / 2.5) ** 2
    visited = set(rr)
    def score(r):
        assert not visited.intersection(r), 'old rows must be reused'
        visited.update(r)
        return surface(r)
    r, g, levels, diagnostic = fitting.refine_rate_grid(rr, oo, surface(rr), score)
    assert diagnostic['status'] == 'resolved' and diagnostic['plateau_points'] >= 9
    assert .5 <= diagnostic['final_step_ppm'] <= 1.25
    assert len(visited) < (rr[-1] - rr[0]) / diagnostic['final_step_ppm'] / 4
    np.testing.assert_allclose(g, surface(r), atol=1e-15)
    lo, hi, edge = fitting.plateau_span(g.max(axis=1), r)
    assert not edge and abs((hi - lo) - 11) < .1
    assert len(levels) == diagnostic['refinements']


def test_adaptive_rate_grid_skips_broad_plateaus_and_marks_the_limit():
    settings(adaptive=True)
    rr, oo = np.arange(-400., 401., 20), np.array([-1., 0., 1.])
    broad = .9 - .0003 * (rr[:, None] / 200) ** 2 - .001 * oo[None, :] ** 2
    r, g, levels, d = fitting.refine_rate_grid(rr, oo, broad, lambda r: pytest.fail('broad peak refined'))
    assert r is rr and g is broad and levels == [] and d['status'] == 'resolved'
    def narrow(r):
        return .9 - .01 * (r[:, None] / 5) ** 2 - .001 * oo[None, :] ** 2
    _, _, _, d = fitting.refine_rate_grid(rr, oo, narrow(rr), narrow)
    assert d['status'] == 'minimum step reached' and d['final_step_ppm'] >= .5
    from audit_core import alignfile
    result = dict(ncc=(.9, .95), margin=.5, rate_spans=[None], offsets=[0.], rate_search=[d])
    assert fitting.quality_flags(result) == ['rate grid unresolved']
    assert 'rate grid unresolved' in alignfile.FLAG_CAVEATS
    with patch.object(P, 'RATE_REFINEMENT', dict(P.RATE_REFINEMENT, enabled=False)):
        _, _, levels, d = fitting.refine_rate_grid(rr, oo, narrow(rr), lambda r: pytest.fail('disabled'))
    assert levels == [] and d['status'] == 'disabled'


def test_adaptive_rate_grid_preserves_separate_near_top_basins():
    settings(adaptive=True)
    rr, oo = np.arange(-400., 401., 20), np.arange(-6., 6.01, .5)
    def surface(r):
        distance = np.minimum(np.abs(r + 100), np.abs(r - 160))
        return .95 - .0003 * (distance[:, None] / 5.5) ** 2 - .0003 * (oo[None, :] / 2.5) ** 2
    r, g, _, d = fitting.refine_rate_grid(rr, oo, surface(rr), surface)
    assert d['status'] == 'resolved' and r[0] < -100 and r[-1] > 160
    assert fitting.peak_ellipse(g, oo, r) is None


def _adaptive_mock_correction(failure=None, fail_call=2, floating_error=False, floor=.5, expand=False, boundary=False):
    settings(adaptive=True)
    t = np.arange(600) / 100
    calls = []
    centre_r, centre_o = (400. if boundary else -95.3), (18. if expand else 1.3)
    def surface(r, o, samples=0):
        return .95 - .0003*((r-centre_r)/5.5)**2 - .0003*((o-centre_o)/2.5)**2 + samples*1e-6
    def coarse(ref, ts, x, r, o, *args):
        return (-r*r-o*o if expand else surface(r, o))
    def fixed(ref, ts, x, xx, r, o, *args):
        grid_call = len(np.unique(r)) > 1
        calls.append(dict(times=ts.copy(), rates=r.copy(), grid=grid_call))
        count = sum(c['grid'] for c in calls)
        bad = (failure == 'midpoint' and grid_call and count == fail_call
               or failure == 'subgrid' and not grid_call
               or failure == 'common' and grid_call and count == 1)
        if bad and floating_error:
            raise FloatingPointError('synthetic undefined score')
        scores = surface(r, o, len(ts))
        if bad:
            scores[0] = np.nan
        return scores
    offset_grid = Grid(np.arange(-30., 30.01, .5), 10.) if expand else Grid(np.arange(-10., 10.01, .5), 4.)
    with patch.object(P, 'RATE_REFINEMENT', dict(P.RATE_REFINEMENT, min_step_ppm=floor)), \
         patch.object(P, 'CORR_RATES_PPM', Grid(np.arange(-400., 401., 20), 100.)), \
         patch.object(P, 'CORR_OFFSETS_MS', offset_grid), patch.object(P, 'MIN_ACTIVE_S', 0.), \
         patch.object(accel, 'intersection_nccs', side_effect=coarse), \
         patch.object(accel, 'cell_nccs', side_effect=fixed):
        result = fitting.correct(wave(t), wave(t), [], [0.], 100.)
    result.update(ncc=(.9,.95), margin=.5, rms=(1.,.5))
    return result, calls, surface


@pytest.mark.parametrize('fail_call', [2, 3])
@pytest.mark.parametrize('floating_error', [False, True])
def test_undefined_midpoints_keep_the_latest_valid_grid(fail_call, floating_error):
    c, calls, surface = _adaptive_mock_correction('midpoint', fail_call, floating_error)
    d = c['rate_search'][0]
    assert c['active'] == [True] and c['fit_status'] == ['fitted']
    assert d['status'] == 'undefined midpoint NCC' and d['refinements'] == fail_call-2
    assert d['final_step_ppm'] == 20 / 2**(fail_call-2)
    assert d['failures'] == [dict(stage='midpoint', attempted_step_ppm=d['final_step_ppm']/2,
        undefined_cells=None if floating_error else 1,
        reason='floating-point error' if floating_error else 'nonfinite NCC')]
    g = c['search']['fine'][0]
    np.testing.assert_allclose(g['grid'], surface(g['rates'][:,None], g['offsets'][None,:], c['fine_samples'][0]))
    assert c['ellipses'] == [None]
    assert fitting.quality_flags(c) == ['rate refinement undefined']
    for call in calls:
        np.testing.assert_array_equal(call['times'], calls[0]['times'])


def test_undefined_common_cells_keep_the_best_finite_cell():
    c, _, _ = _adaptive_mock_correction('common')
    d, grid = c['rate_search'][0], c['search']['fine'][0]
    i, j = np.unravel_index(np.argmax(np.where(np.isfinite(grid['grid']), grid['grid'], -np.inf)),
                            grid['grid'].shape)
    assert c['active'] == [True] and c['fit_status'] == ['fitted']
    assert d['status'] == 'undefined common cells'
    assert d['failures'] == [dict(stage='common', undefined_cells=1, attempted_step_ppm=None,
                                  reason='nonfinite NCC')]
    assert d['refinements'] == 0 and d['final_step_ppm'] is None
    assert (c['rates'][0], c['offsets'][0]) == (grid['rates'][i], grid['offsets'][j])
    assert c['ellipses'] == [None] and fitting.quality_flags(c) == ['rate refinement undefined']


@pytest.mark.parametrize('floating_error', [False, True])
def test_undefined_subgrid_uses_an_evaluated_joint_grid_point(floating_error):
    c, _, _ = _adaptive_mock_correction('subgrid', floating_error=floating_error)
    d, grid = c['rate_search'][0], c['search']['fine'][0]
    i,j = np.unravel_index(np.argmax(grid['grid']), grid['grid'].shape)
    assert c['active'] == [True] and d['status'] == 'undefined subgrid NCC'
    assert (c['rates'][0], c['offsets'][0]) == (grid['rates'][i], grid['offsets'][j])
    assert d['failures'][0]['stage'] == 'subgrid' and d['failures'][0]['attempted_step_ppm'] is None
    assert c['ellipses'] == [None] and fitting.quality_flags(c) == ['rate refinement undefined']


def test_refined_global_rate_boundary_is_flagged_independently():
    c, _, _ = _adaptive_mock_correction(boundary=True)
    d = c['rate_search'][0]
    assert d['status'] == 'resolved' and d['plateau_points'] >= 9
    assert c['rates'] == [400.] and c['rate_spans'][0][2]
    assert fitting.quality_flags(c) == ['rate at grid end']
    assert d['support_rates_ppm'][1] == 400.


def test_expanded_support_is_frozen_before_adaptive_refinement():
    c, calls, surface = _adaptive_mock_correction(expand=True)
    history = c['search']['support'][0]
    assert len(history) > 1 and history[-1]['samples'] < history[0]['samples']
    assert c['rate_search'][0]['status'] == 'resolved' and c['rate_search'][0]['refinements'] > 0
    for call in calls[len(history)-1:]:
        np.testing.assert_array_equal(call['times'], calls[len(history)-1]['times'])
    grid = c['search']['fine'][0]
    np.testing.assert_allclose(grid['grid'], surface(grid['rates'][:,None], grid['offsets'][None,:], history[-1]['samples']))


def test_adaptive_correction_freezes_support_and_exports_actual_step():
    settings(adaptive=True)
    t = np.arange(600) / 100
    calls = []
    def surface(r, o):
        return .95 - .0003 * ((r + 95) / 5.5) ** 2 - .0003 * (o / 2.5) ** 2
    def fixed(ref, ts, x, xx, r, o, *args):
        calls.append(ts.copy())
        return surface(r, o)
    with patch.object(P, 'CORR_RATES_PPM', Grid(np.arange(-400., 401., 20), 100.)), \
         patch.object(P, 'CORR_OFFSETS_MS', Grid(np.arange(-10., 10.01, .5), 4.)), \
         patch.object(P, 'MIN_ACTIVE_S', 0.), \
         patch.object(accel, 'intersection_nccs', side_effect=lambda ref,ts,x,r,o,*args: surface(r,o)), \
         patch.object(accel, 'cell_nccs', side_effect=fixed):
        c = fitting.correct(wave(t), wave(t), [], [0.], 100.)
    assert c['active'] == [True] and len(c['search']['support'][0]) == 1
    for ts in calls:
        np.testing.assert_array_equal(ts, calls[0])
    d = c['rate_search'][0]
    assert d['status'] == 'resolved' and d['final_step_ppm'] <= 1.25
    assert d['support_rates_ppm'][0] < c['search']['fine'][0]['rates'][0]
    assert len(c['search']['rate_levels'][0]) == d['refinements']
    from audit_core import alignfile, figures
    assert alignfile.segments_json(c)[0]['rate_search'] == d
    assert len(figures.search_heatmap(c['search'], 0)['layers']) == 2 + d['refinements']
    view, marks = figures.fine_window_marks(c['search'], 0)
    assert 'rate step' in marks[0]['label'] and view[0][1] - view[0][0] < 100
    with patch.object(P, 'RATE_REFINEMENT', dict(P.RATE_REFINEMENT, min_step_ppm=20.)), \
         patch.object(P, 'CORR_RATES_PPM', Grid(np.arange(-400., 401., 20), 100.)), \
         patch.object(P, 'CORR_OFFSETS_MS', Grid(np.arange(-10., 10.01, .5), 4.)), \
         patch.object(P, 'MIN_ACTIVE_S', 0.), \
         patch.object(accel, 'intersection_nccs', side_effect=lambda ref,ts,x,r,o,*args: surface(r,o)), \
         patch.object(accel, 'cell_nccs', side_effect=fixed):
        unresolved = fitting.correct(wave(t), wave(t), [], [0.], 100.)
    assert unresolved['rate_search'][0]['status'] == 'minimum step reached'
    assert unresolved['active'] == [True] and unresolved['ellipses'] == [None]


@pytest.mark.parametrize('field,value', [('min_points', 2), ('min_step_ppm', 0), ('min_step_ppm', float('nan'))])
def test_invalid_adaptive_rate_configuration(tmp_path, field, value):
    import yaml
    from audits.prism.settings import load_config
    config = yaml.safe_load((ROOT / 'cfg/audit_prism.yaml').read_text())
    config['correction']['rate_refinement'][field] = value
    path = tmp_path / 'invalid.yaml'
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(SystemExit, match='rate_refinement'):
        load_config(path)


@patch.dict(os.environ, {'AUDIT_DEVICE': 'mps'})
def test_cpu_local_and_shared_mps_objectives():
    accel._mode = None
    if accel.accelerator() != 'mps':
        pytest.skip('MPS unavailable')
    dense, t, x, rr, oo, valid, coarse, ft, fx, xx, fine = _parity_case()
    # Include all-invalid / empty-support candidates to guard index clamping in mps_scores.
    empty = np.zeros_like(valid)
    def check(expected_mode):
        accel._mode = None
        assert accel.mode() == expected_mode
        ref = accel.reference(dense)
        assert np.isneginf(accel.intersection_nccs(ref, t, x, rr, oo, 6.5, empty)).all()
        got = accel.intersection_nccs(ref, t, x, rr, oo, 6.5, valid)
        np.testing.assert_allclose(got, coarse, atol=5e-4, rtol=0)
        rejected = accel.intersection_nccs(ref, t, x, rr, oo, 6.5, valid, len(t) + 1)
        assert np.isneginf(rejected).all()
        got = accel.cell_nccs(ref, ft, fx, xx, rr, oo, 6.5)
        np.testing.assert_allclose(got, fine, atol=5e-4, rtol=0)
    check('local')
    with runner.gpu_server():
        try:
            check('remote')
        finally:
            if accel._client is not None:
                accel._client.conn.close()
            accel._client = None
            accel._mode = None


@patch.dict(os.environ, {'AUDIT_DEVICE': 'cuda'})
def test_adaptive_correction_cpu_local_and_shared_cuda():
    if not accel.cuda_available():
        pytest.skip('CUDA/Triton unavailable')
    settings(adaptive=True)
    fps = 2.
    t = np.arange(4001) / fps
    y = wave(t)
    x = sigproc.at_times(y, t - .023 - 95e-6 * (t - t.mean()), fps)
    def fit():
        with patch.object(P, 'CORR_RATES_PPM', Grid(np.arange(-400., 401., 20), 100.)), \
             patch.object(P, 'CORR_OFFSETS_MS', Grid(np.arange(-40., 40.01, .5), 4.)):
            return fitting.correct(x, y, [], [0.], fps)
    with patch.object(accel, '_mode', 'cpu'):
        cpu = fit()
    assert cpu['rate_search'][0]['refinements'] > 0
    with patch.object(accel, '_mode', 'local'):
        local = fit()
    with runner.gpu_server():
        try:
            accel._mode = None
            assert accel.mode() == 'remote'
            shared = fit()
        finally:
            if accel._client is not None:
                accel._client.conn.close()
            accel._client = None
            accel._mode = None
    for got in (local, shared):
        assert got['rate_search'] == cpu['rate_search']
        np.testing.assert_allclose(got['rates'], cpu['rates'], atol=1e-7, rtol=0)
        np.testing.assert_allclose(got['offsets'], cpu['offsets'], atol=1e-8, rtol=0)


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q']))
