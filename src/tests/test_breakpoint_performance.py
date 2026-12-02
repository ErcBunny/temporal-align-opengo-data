"""Exact-search optimizations: cropped node coordinates, mask losses and bounded scalar reuse.

Requires pytest and the audit environment; see src/tests/README.md for device-separated commands.
"""
import os
import pytest
import sys
from pathlib import Path
from unittest.mock import patch
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'src/tests'))
import numpy as np
from audit_core.breakpoint_costs import BreakpointCosts
from test_breakpoint_costs import enumerate_split


def case():
    rng=np.random.default_rng(917)
    y=rng.normal(size=(3,701));lo=41
    x=y[:,lo:lo+600].copy();x[:,290:]=y[:,lo+290-7:lo+600-7]
    use=rng.random(600)>.08;valid=np.ones(701,bool)
    valid[:17]=False;valid[-13:]=False;valid[72:109]=False;valid[309:335]=False;valid[590:602]=False
    return x,y,lo,use,valid


def test_cropped_nodes_preserve_real_pair_semantics():
    x,y,lo,use,valid=case()
    for bounds in [(0,600),(53,547),(240,600)]:
        for center in [-9,0,11]:
            a,b=bounds;cuts=np.arange(a+45,b-45,3)
            expected=enumerate_split(x,y,lo,use,valid,8,center,13,a,b,cuts)
            c=BreakpointCosts(x,y,lo,use,valid,8)
            got=c.split(center,13,a,b,cuts)
            np.testing.assert_allclose(got[0],expected[0],atol=4e-12,rtol=0)
            assert got[1:]==expected[1:4]
            cut=int(cuts[got[3]])
            np.testing.assert_allclose([c.side_ncc(a,cut,got[1]),c.side_ncc(cut,b,got[2])],expected[4],atol=4e-12)
            assert c._window_data is None


def test_only_node_frames_are_scanned():
    x,y,lo,use,valid=case();c=BreakpointCosts(x,y,lo,use,valid,8)
    widths=[];original=BreakpointCosts.moments
    def observed(obj,*args,**kwargs):
        widths.append(obj.n);return original(obj,*args,**kwargs)
    with patch.object(BreakpointCosts,'moments',observed):
        c.split(0,13,90,390,np.arange(140,340))
        c.best(20,13,90,390)  # distinct search centre, deliberately a cache miss
    assert widths and set(widths)=={300},widths


def test_whole_nomination_is_reused_and_cache_is_bounded():
    x,y,lo,use,valid=case();c=BreakpointCosts(x,y,lo,use,valid,8)
    c.split(0,13,53,547,np.arange(100,500,3))
    with patch.object(BreakpointCosts,'moments',side_effect=AssertionError('redundant scan')):
        lag=c.best(0,13,53,547);assert isinstance(lag,int)
        assert c.best(0,13,53,547)==lag
    assert c._best_cache_hits==2 and c._window_data is None
    for j in range(2000):c._remember_best((j,13,53,547),j)
    assert len(c._best_cache)<=c.BEST_CACHE_ENTRIES
    assert c._best_cache_bytes<=c.BEST_CACHE_BYTES
    assert all(isinstance(v,int) and len(k)==4 for k,v in c._best_cache.items())
    assert (0,13,53,547) not in c._best_cache


def test_region_shares_only_immutable_inputs_and_preserves_coordinates():
    x,y,lo,use,valid=case();c=BreakpointCosts(x,y,lo,use,valid,8)
    c._remember_best((0,13,53,547),7);c._last_sides={(0,10,0):.2}
    names=['x','raw_x','y','raw_y','use','ref_use','frames','next_use','prev_use']
    before={name:getattr(c,name).copy() for name in names}
    a,b=53,547;v=c._region(a,b)
    assert v.lo==lo+a and v.n==b-a and v.ny==c.ny
    assert v.y is c.y and v.raw_y is c.raw_y and v.ref_use is c.ref_use
    np.testing.assert_array_equal(v.frames,lo+np.arange(a,b))
    np.testing.assert_array_equal(v.x,c.x[:,a:b])
    np.testing.assert_array_equal(v.raw_x,c.raw_x[:,a:b])
    ids=np.arange(b-a);u=use[a:b]
    expected_next=np.r_[np.minimum.accumulate(np.where(u,ids,b-a)[::-1])[::-1],b-a]
    expected_prev=np.r_[-1,np.maximum.accumulate(np.where(u,ids,-1))]
    np.testing.assert_array_equal(v.next_use,expected_next)
    np.testing.assert_array_equal(v.prev_use,expected_prev)
    assert v._best_cache is not c._best_cache and v._last_sides is not c._last_sides
    v._remember_best((0,13,0,b-a),99);v._last_sides[(0,1,0)]=.8
    assert (0,13,0,b-a) not in c._best_cache and (0,1,0) not in c._last_sides
    c.split(0,13,a,b,np.arange(100,500))
    for name in names:np.testing.assert_array_equal(getattr(c,name),before[name])


def test_split_cache_matches_cold_whole_ncc_including_invalid_fallback():
    x,y,lo,use,valid=case()
    for mask in [valid,np.ones_like(valid),np.zeros_like(valid)]:
        for center,m,a,b in [(-9,13,53,547),(0,13,240,600),(11,7,53,547)]:
            expected=BreakpointCosts(x,y,lo,use,mask,8).best(center,m,a,b)
            c=BreakpointCosts(x,y,lo,use,mask,8)
            c.split(center,m,a,b,np.arange(a+45,b-45,3))
            with patch.object(BreakpointCosts,'moments',side_effect=AssertionError('cache miss')):
                assert c.best(center,m,a,b)==expected
            if not mask.any():assert expected==center


def test_gapped_side_batch_budget_preserves_all_candidates():
    x,y,lo,use,valid=case();args=(0,13,53,547,np.arange(100,500))
    with patch.object(BreakpointCosts,'GAPPED_SIDE_BYTES',2**60):
        reference=BreakpointCosts(x,y,lo,use,valid,8).split(*args)
    per_lag=8*(2*len(x)+5)*(547-53+1)+9*(547-53)
    for budget in [1,per_lag*2,64*1024*1024]:
        blocks=[];original=BreakpointCosts.moments
        def observed(obj,shifts,extra=None):
            out=original(obj,shifts,extra)
            if extra is not None:blocks.append((len(shifts),sum(a.nbytes for a in out)))
            return out
        with patch.object(BreakpointCosts,'GAPPED_SIDE_BYTES',budget), \
             patch.object(BreakpointCosts,'moments',observed):
            got=BreakpointCosts(x,y,lo,use,valid,8).split(*args)
        assert blocks and all(count==1 or size<=budget for count,size in blocks)
        if budget==1:assert len(blocks)>1 and all(count==1 for count,_ in blocks)
        np.testing.assert_allclose(got[0],reference[0],atol=4e-12,rtol=0)
        assert got[1:]==reference[1:]


@patch.dict(os.environ, {'AUDIT_DEVICE':'cuda'})
def test_cuda_batches_and_shared_cache_in_original_coordinates():
    from audit_core import accel,runner
    if not accel.cuda_available():
        pytest.skip('CUDA/Triton unavailable')
    x,y,lo,use,valid=case();args=(0,13,53,547,np.arange(100,500))
    with patch.object(BreakpointCosts,'GAPPED_SIDE_BYTES',2**60):
        reference=BreakpointCosts(x,y,lo,use,valid,8,cuda=True).split(*args)
    for budget in [1,128*1024]:
        with patch.object(BreakpointCosts,'GAPPED_SIDE_BYTES',budget):
            got=BreakpointCosts(x,y,lo,use,valid,8,cuda=True).split(*args)
        np.testing.assert_allclose(got[0],reference[0],atol=4e-12,rtol=0)
        assert got[1:]==reference[1:]
    expected=BreakpointCosts(x,y,lo,use,valid,8,cuda=True).best(*args[:4])
    with runner.gpu_server():
        accel._mode=None
        try:
            assert os.environ.get('AUDIT_GPU_SERVER'), 'shared CUDA server unavailable'
            assert accel.mode() == 'remote'
            c=accel.breakpoint_costs(x,y,lo,use,valid,8)
            got=c.split(*args)
            np.testing.assert_allclose(got[0],reference[0],atol=4e-12,rtol=0)
            assert c.best(*args[:4])==expected
            assert c.best(*args[:4])==expected
        finally:
            if accel._client is not None:accel._client.conn.close()
            accel._client=None;accel._mode=None


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q']))
