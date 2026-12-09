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
from audit_core import params as P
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
    j = sigproc.median_plateau_index(np.array(gains))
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


def gate_case():
    """A step at frame 200 whose reference is missing from 190 to 215: the raw best cut lies inside that gap."""
    n = 400
    t = np.arange(n, dtype=float)
    ref = (np.sin(.13*t) + .4*np.sin(.31*t))[None, :]
    x = ref.copy()
    x[0, 200:] = ref[0, 194:n-6]
    rng = np.random.default_rng(7)
    x = x + .01*rng.normal(size=x.shape)
    ref = ref + .01*rng.normal(size=ref.shape)
    use = np.ones(n, bool)
    ref_use = np.ones(n, bool)
    ref_use[190:215] = False
    return x, ref, 0, use, ref_use, 10, np.arange(40, 360)


def test_local_support_gate_excludes_cuts_in_a_sampling_gap():
    """A cut needs local_support_fraction of min_count side pairs beside it; the candidate leaves the gap."""
    x, ref, lo, use, ref_use, min_count, cuts = gate_case()
    raw = BreakpointCosts(x, ref, lo, use, ref_use, min_count).split(0, 8, 40, 360, cuts)
    gated = BreakpointCosts(x, ref, lo, use, ref_use, min_count, local_fraction=.75).split(0, 8, 40, 360, cuts)
    assert 190 <= cuts[raw[3]] < 215, cuts[raw[3]]
    selected = int(cuts[gated[3]])
    assert not 190 <= selected < 215, selected
    assert np.isfinite(gated[0][gated[3]])
    # Cuts well inside the hole have neither side's adjacent window supported.
    inside = (cuts >= 195) & (cuts < 210)
    assert np.isneginf(gated[0][inside]).all()
    # Cuts outside the gate keep the ungated gain.
    outside = (cuts < 185) | (cuts >= 230)
    np.testing.assert_allclose(gated[0][outside], raw[0][outside], atol=1e-12, rtol=0)
    with pytest.raises(ValueError):
        BreakpointCosts(x, ref, lo, use, ref_use, min_count, local_fraction=1.5)


def test_median_plateau_selection_removes_spikes_and_centres_plateaus():
    """The filtered maximum's first exactly tied run is taken at its midpoint; filtering drops a spike."""
    v = np.full(101, .1)
    v[30:41], v[60] = .5, .9
    assert sigproc.median_plateau_index(v, 2) == 35
    assert sigproc.median_plateau_index(v, 0) == 60
    two = np.full(21, .2)
    two[2:5] = two[14:17] = .7
    assert sigproc.median_plateau_index(two, 1) == 3
    even = np.full(10, 0.)
    even[2:6] = 1.
    assert sigproc.median_plateau_index(even, 0) == 4
    assert sigproc.median_plateau_index(np.full(9, -np.inf), 2) == 0


def test_binary_segmentation_passes_the_configured_median_window():
    """The split receives half the configured window in frames, rounded to the nearest frame."""
    calls = []

    class Costs:
        def split(self, center, m, a, b, k, median_half=0):
            calls.append(median_half)
            gain = np.zeros(len(k))
            gain[5] = 1.
            return gain, 0, 0, 5

        def best(self, center, m, a, b):
            return center

    with P.scope(dict(CP_MAX_SHIFT_S=.2, CP_MIN_SPLIT_S=1., CP_MIN_GAIN=.2, CP_MIN_SHIFT_MS=40.,
                      CP_MIN_SIDE_NCC=.5, CP_MEDIAN_WINDOW_S=.5)):
        fitting.binary_segmentation(Costs(), lambda a, b, s: 1., 1000, np.arange(1001) / 100, 100.)
    assert calls == [25]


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
    gx, gy, glo, guse, gvalid, gmin, gcuts = gate_case()
    want = BreakpointCosts(gx, gy, glo, guse, gvalid, gmin, local_fraction=.75).split(0, 8, 40, 360, gcuts)
    got = BreakpointCosts(gx, gy, glo, guse, gvalid, gmin, cuda=True, local_fraction=.75).split(
        0, 8, 40, 360, gcuts)
    np.testing.assert_allclose(got[0], want[0], atol=4e-12, rtol=0)
    assert got[1:] == want[1:]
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
            gated = accel.breakpoint_costs(gx, gy, glo, guse, gvalid, gmin, .75)
            got = gated.split(0, 8, 40, 360, gcuts)
            np.testing.assert_allclose(got[0], want[0], atol=4e-12, rtol=0)
            assert got[1:] == want[1:]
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
    gx, gy, glo, guse, gvalid, gmin, gcuts = gate_case()
    want = BreakpointCosts(gx, gy, glo, guse, gvalid, gmin, local_fraction=.75).split(
        0, 8, 40, 360, gcuts)
    got = BreakpointCosts(gx, gy, glo, guse, gvalid, gmin, device='mps', local_fraction=.75).split(
        0, 8, 40, 360, gcuts)
    np.testing.assert_allclose(got[0], want[0], atol=1e-4, rtol=0)
    assert got[1:] == want[1:]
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
            gated = accel.breakpoint_costs(gx, gy, glo, guse, gvalid, gmin, .75)
            got = gated.split(0, 8, 40, 360, gcuts)
            np.testing.assert_allclose(got[0], want[0], atol=1e-4, rtol=0)
            assert got[1:] == want[1:]
        finally:
            if accel._client is not None:
                accel._client.conn.close()
            accel._client = None
            accel._mode = None


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q']))
