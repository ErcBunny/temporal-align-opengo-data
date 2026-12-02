"""Common-sample split gain against independent enumeration, on CPU/shared CUDA.

Requires pytest and the audit environment; see src/tests/README.md for device-separated commands.
"""
import os
import pytest
import sys
from pathlib import Path
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
from unittest.mock import patch
from audit_core import accel, fitting, runner, sigproc
from audit_core.breakpoint_costs import BreakpointCosts


def rho(x, y):
    if len(x) < 2:
        return -np.inf
    x, y = x - x.mean(0), y - y.mean(0)
    den = np.sqrt((x*x).sum() * (y*y).sum())
    return float((x*y).sum()/den) if den > 0 else -np.inf


def enumerate_split(x, y, lo, use, ref_use, min_count, center, m, a, b, cuts):
    shifts = np.arange(center-m, center+m+1)
    frames = lo + np.arange(x.shape[1])
    ux = use & np.isfinite(x).all(0)
    uy = ref_use & np.isfinite(y).all(0)
    valid, errors = [], []
    for lag in shifts:
        query = frames-lag
        safe = query.clip(0, y.shape[1]-1)
        valid.append(ux & (query >= 0) & (query < y.shape[1]) & uy[safe])
        errors.append(((x-y[:, safe])**2).sum(0))
    valid, errors = np.array(valid), np.array(errors)
    def score(j, start, stop):
        ids = np.arange(start, stop)[valid[j, start:stop]]
        return rho(x[:, ids].T, y[:, frames[ids]-shifts[j]].T) if len(ids) >= min_count else -np.inf
    whole = [score(j,a,b) for j in range(len(shifts))]
    i0 = int(np.argmax(whole))
    gains, nominated, sides = [], [], []
    for cut in cuts:
        il = int(np.argmax([score(j,a,cut) for j in range(len(shifts))]))
        ir = int(np.argmax([score(j,cut,b) for j in range(len(shifts))]))
        common = np.zeros(x.shape[1],bool)
        common[a:cut] = valid[i0,a:cut] & valid[il,a:cut]
        common[cut:b] = valid[i0,cut:b] & valid[ir,cut:b]
        left = np.flatnonzero(common & (np.arange(len(common)) < cut))
        right = np.flatnonzero(common & (np.arange(len(common)) >= cut))
        null = min(errors[j,common].sum() for j in range(len(shifts)) if valid[j,common].all())
        err = errors[il,left].sum()+errors[ir,right].sum()
        lc = rho(x[:,left].T,y[:,frames[left]-shifts[il]].T) if len(left)>=min_count else -np.inf
        rc = rho(x[:,right].T,y[:,frames[right]-shifts[ir]].T) if len(right)>=min_count else -np.inf
        good = np.isfinite(whole[i0]) and np.isfinite(lc) and np.isfinite(rc) and null>0
        gains.append(1-err/null if good else -np.inf)
        nominated.append((int(shifts[il]),int(shifts[ir])))
        sides.append((lc,rc))
    j = int(np.argmax(gains))
    return np.array(gains), *nominated[j], j, sides[j]


def case(gapped):
    rng=np.random.default_rng(614)
    y=rng.normal(size=(2,251));lo=7
    x=y[:,lo:lo+210].copy()
    x[:,93:]=y[:,lo+93-6:lo+210-6]
    x += .02*rng.normal(size=x.shape)
    use=rng.random(210)>.07
    valid=np.ones(251,bool);valid[:3]=False;valid[-4:]=False
    if gapped:valid[45:51]=False;valid[168:171]=False
    return x,y,lo,use,valid


def _cpu_against_enumeration(gapped,center):
    x,y,lo,use,valid=case(gapped)
    cuts=np.arange(37,172,3);a,b=11,201;m=12
    expected=enumerate_split(x,y,lo,use,valid,7,center,m,a,b,cuts)
    c=BreakpointCosts(x,y,lo,use,valid,7)
    got=c.split(center,m,a,b,cuts)
    np.testing.assert_allclose(got[0],expected[0],atol=2e-12,rtol=0)
    assert got[1:]==expected[1:4]
    cut=cuts[got[3]]
    np.testing.assert_allclose([c.side_ncc(a,int(cut),got[1]),c.side_ncc(int(cut),b,got[2])],expected[4],atol=2e-12)


def test_cpu_against_enumeration():
    for gap in (False, True):
        for center in (0, 9):
            _cpu_against_enumeration(gap, center)


def test_no_clip_and_no_numeric_side_boundary():
    rng=np.random.default_rng(2);y=rng.normal(size=(2,500))
    x=y[:,50:350].copy()
    c=BreakpointCosts(x,y,100,min_count=20)
    # Sensor frames 200..249 query reference 150..199, outside the numeric sensor side.
    assert abs(c.scores([50],100,150)[0]-1)<1e-12
    # A lag requiring only nonexistent reference frames is unavailable, never endpoint-filled.
    assert np.isneginf(c.scores([1000],0,100)[0])


def test_minimum_common_and_degenerate_cases():
    for x,y,use in [(np.ones((2,200)),np.ones((2,200)),np.ones(200,bool)),
                    (np.zeros((2,200)),np.zeros((2,200)),np.zeros(200,bool))]:
        c=BreakpointCosts(x,y,0,use,min_count=10)
        assert np.isneginf(c.split(0,5,0,200,np.arange(50,150))[0]).all()
        assert c.best(3,5,0,200)==3
    rng=np.random.default_rng(9);y=rng.normal(size=(2,200));x=y.copy()
    for gap in [False,True]:
        valid=np.ones(200,bool)
        if gap:valid[30:80]=False
        c=BreakpointCosts(x,y,0,ref_use=valid,min_count=101)
        assert np.isneginf(c.split(0,3,0,200,np.arange(20,180))[0]).all()


@patch.dict(os.environ, {'AUDIT_DEVICE': 'cpu'})
def test_search_and_decisions_keep_edge_samples_without_a_lag_margin():
    from audits.prism.settings import apply_settings,load_config
    apply_settings(load_config(ROOT/'cfg/audit_prism.yaml')[1])
    accel._mode=None
    t=np.arange(1600)/100
    def f(t):return np.stack([np.sin(5*t)+.7*np.sin(11.3*t),np.cos(3.1*t)+.4*np.sin(8*t)],axis=1)
    ref=f(t);x=f(t-np.where(t<3.2,0,.1))
    _,bps,_=fitting.find_breakpoints(x,ref,100)
    assert bps and abs(bps[0][0]-3.2)<.1,bps
    assert sigproc.scored(1600,100).start==20
    assert sigproc.breakpoint_scored(1600,100).start==20


@patch.dict(os.environ, {'AUDIT_DEVICE': 'cuda'})
def test_cuda_and_shared_server():
    if not accel.cuda_available():
        pytest.skip('CUDA/Triton unavailable')
    accel._mode=None
    for gap in [False,True]:
        x,y,lo,use,valid=case(gap);cuts=np.arange(37,172,3)
        expected=enumerate_split(x,y,lo,use,valid,7,0,12,11,201,cuts)
        c=BreakpointCosts(x,y,lo,use,valid,7,cuda=True)
        got=c.split(0,12,11,201,cuts)
        np.testing.assert_allclose(got[0],expected[0],atol=2e-12,rtol=0)
        assert got[1:]==expected[1:4]
        assert c._window_data is None  # shared workers must not retain full moment tensors
        c.best(0,12,11,201)
        assert c._window_data is None
    with runner.gpu_server():
        accel._mode=None
        try:
            assert os.environ.get('AUDIT_GPU_SERVER'), 'shared CUDA server unavailable'
            assert accel.mode() == 'remote'
            c=accel.breakpoint_costs(x,y,lo,use,valid,7)
            got=c.split(0,12,11,201,cuts)
            np.testing.assert_allclose(got[0],expected[0],atol=2e-12,rtol=0)
            assert got[1:]==expected[1:4]
            c.side_ncc(11,int(cuts[got[3]]),got[1])
        finally:
            if accel._client is not None:accel._client.conn.close()
            accel._client=None;accel._mode=None


@patch.dict(os.environ, {'AUDIT_DEVICE': 'mps'})
def test_mps_and_shared_server():
    accel._mode = None
    if accel.accelerator() != 'mps':
        pytest.skip('MPS unavailable')
    for gap in [False, True]:
        x, y, lo, use, valid = case(gap)
        cuts = np.arange(37, 172, 3)
        expected = enumerate_split(x, y, lo, use, valid, 7, 0, 12, 11, 201, cuts)
        c = BreakpointCosts(x, y, lo, use, valid, 7, device='mps')
        got = c.split(0, 12, 11, 201, cuts)
        np.testing.assert_allclose(got[0], expected[0], atol=1e-4, rtol=0)
        assert got[1:] == expected[1:4]
    with runner.gpu_server():
        accel._mode = None
        try:
            assert os.environ.get('AUDIT_GPU_SERVER'), 'shared MPS server unavailable'
            assert accel.mode() == 'remote'
            c = accel.breakpoint_costs(x, y, lo, use, valid, 7)
            got = c.split(0, 12, 11, 201, cuts)
            np.testing.assert_allclose(got[0], expected[0], atol=1e-4, rtol=0)
            assert got[1:] == expected[1:4]
            c.side_ncc(11, int(cuts[got[3]]), got[1])
        finally:
            if accel._client is not None:
                accel._client.conn.close()
            accel._client = None
            accel._mode = None


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q']))
