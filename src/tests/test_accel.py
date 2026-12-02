"""The GPU paths of audit_core.accel against the NumPy ones (skipped without a GPU): python src/tests/test_accel.py,
or pytest. The cell NCCs must agree to ~1e-12; the breakpoint search's costs must pick the same shifts and split, also
when the shifts are taken in chunks of one.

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

from audit_core import accel, fitting
from audit_core.reference import CubicReference


def gpu():
    return accel.cuda_available()


def cells_case(rng, c, m, ref_fps, n_ref=None):
    """A segment (channels c, m frames) against a smooth reference, at random cells around its true offset."""
    n_ref = n_ref or int((m / 100 + 4) * ref_fps)
    ref = np.cumsum(rng.standard_normal((c, n_ref)), axis=1)
    ref = np.ascontiguousarray(np.apply_along_axis(lambda v: np.convolve(v, np.ones(25) / 25, 'same'), 1, ref))
    t = 1.0 + np.arange(m) / 100.0 + rng.uniform(0, 1e-3)
    ref = CubicReference.from_samples(ref.T, ref_fps)
    x = ref.at(t).T + 0.1 * rng.standard_normal((c, m))
    x = np.ascontiguousarray(x - x.mean(axis=1, keepdims=True))
    k = 300
    rates, offs, tc = rng.uniform(-2000, 2000, k), rng.uniform(-50, 50, k), float(t.mean() + rng.uniform(-1, 1))
    return ref, t, x, float(np.vdot(x, x)), rates, offs, tc


def test_cell_nccs():
    if not gpu():
        pytest.skip('CUDA/Triton unavailable')
    rng = np.random.default_rng(1)
    worst = 0.0
    for c in (1, 3, 6):
        for m in (1, 17, 1024, 1025, 3000):
            for ref_fps in (400.0, 239.76):
                ref, t, x, xx, rates, offs, tc = cells_case(rng, c, m, ref_fps)
                if m == 1:
                    continue                                  # one frame has no NCC
                cpu = accel._cell_nccs_numpy(ref, t, x, xx, rates, offs, tc)
                cuda = accel._cell_nccs_cuda(accel._gpu_reference(ref), t, x, xx, rates, offs, tc)
                finite = np.isfinite(cpu)
                np.testing.assert_array_equal(finite, np.isfinite(cuda))
                if finite.any():
                    worst = max(worst, float(np.max(np.abs(cpu[finite] - cuda[finite]))))
    print(f'cell NCCs: max |GPU - NumPy| {worst:.1e}')
    assert worst < 1e-12, worst


def test_costs():
    if not gpu():
        pytest.skip('CUDA/Triton unavailable')
    rng = np.random.default_rng(2)
    n, lo, L, m = 6000, 200, 5600, 50
    omc = np.cumsum(rng.standard_normal((n, 2)), axis=0)
    ins = omc[np.clip(np.arange(n) - 7, 0, n - 1)] + 0.3 * rng.standard_normal((n, 2))
    ins[3000:] = omc[np.clip(np.arange(3000, n) - 20, 0, n - 1)]          # a step of 13 frames
    ins_ch, omc_ch = np.ascontiguousarray(ins[lo:lo + L].T), np.ascontiguousarray(omc.T)
    frames = np.arange(lo, lo + L)
    data = rng.random(L) > 0.05
    cases = [('ramp', None), ('data', data)]
    for name, use in cases:
        def cumulative(s, use=use):
            idx = np.clip(frames - s, 0, n - 1)
            r = sum((ins_ch[c] - omc_ch[c, idx]) ** 2 for c in range(2))
            return np.concatenate([[0], np.cumsum(r if use is None else r * use)])
        cpu = fitting.CumulativeCosts(cumulative)
        k = np.arange(300, L - 300)
        ref = cpu.split(0, m, 0, L, k)
        for chunk in (1, 37, accel.GPU_CHUNK_ELEMENTS):
            saved, accel.GPU_CHUNK_ELEMENTS = accel.GPU_CHUNK_ELEMENTS, chunk
            try:
                g = accel.GpuCosts(ins_ch, omc_ch, lo, use)
                out = g.split(0, m, 0, L, k)
                best = g.best(0, m, 0, L), cpu.best(0, m, 0, L)
            finally:
                accel.GPU_CHUNK_ELEMENTS = saved
            assert out[1:] == ref[1:], (name, chunk, out[1:], ref[1:])
            assert best[0] == best[1], (name, chunk, best)
            assert np.max(np.abs(out[0] - ref[0])) < 1e-9, (name, chunk)
    # a tie: a constant pair has the same residual at every shift
    flat = np.ones((2, 400))
    cpu = fitting.CumulativeCosts(lambda s: np.zeros(401))
    g = accel.GpuCosts(flat, np.ones((2, 600)), 100, None)
    assert g.best(0, 20, 0, 400) == cpu.best(0, 20, 0, 400)
    print('breakpoint costs: the same shifts and splits')


def test_mps_cell_nccs_and_unsupported_samples():
    from unittest.mock import patch
    with patch.dict(os.environ, {'AUDIT_DEVICE': 'mps'}):
        accel._mode = None
        if accel.accelerator() != 'mps':
            pytest.skip('MPS unavailable')
        rng = np.random.default_rng(1)
        worst = 0.0
        for c in (1, 3):
            for m in (17, 1025):
                ref, t, x, xx, rates, offs, tc = cells_case(rng, c, m, 239.76)
                cpu = accel._cell_nccs_numpy(ref, t, x, xx, rates, offs, tc)
                mps = accel._cell_nccs_mps(accel._gpu_reference(ref), t, x, xx, rates, offs, tc)
                finite = np.isfinite(cpu)
                np.testing.assert_array_equal(finite, np.isfinite(mps))
                if finite.any():
                    worst = max(worst, float(np.max(np.abs(cpu[finite] - mps[finite]))))
        assert worst < 5e-5, worst
        # Partially supported queries must yield NaN in fixed-support cell_nccs, matching NumPy/CUDA.
        ref, t, x, xx, _, _, tc = cells_case(rng, 2, 100, 100.0)
        rates = np.array([0., 0.])
        offs = np.array([0., (ref.end_s - t[0] + 0.05) * 1000.])
        cpu = accel._cell_nccs_numpy(ref, t, x, xx, rates, offs, tc)
        mps = accel._cell_nccs_mps(accel._gpu_reference(ref), t, x, xx, rates, offs, tc)
        assert np.isfinite(mps[0]) and np.isnan(cpu[1]) and np.isnan(mps[1])
        accel._mode = None


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q']))
