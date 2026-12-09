"""NCC candidate-side lags and SSE gain against direct enumeration, including the shared GPU.

Run with python src/tests/test_ncc_costs.py or pytest. GPU checks are skipped without CUDA/Triton.


Requires pytest and the audit environment; see src/tests/README.md for device-separated commands.
"""

import os
import pytest
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from audit_core import accel, fitting, runner, sigproc
from audit_core.ncc_costs import GpuNccCosts, NccBestCosts, NumpyNccCosts


def settings():
    from audits.prism.settings import apply_settings, load_config

    apply_settings(load_config(ROOT / "cfg" / "audit_prism.yaml")[1])


def pair(channels=2, n=1600, seed=71):
    rng = np.random.default_rng(seed)
    ref = np.cumsum(rng.standard_normal((channels, n + 200)), axis=1)
    ins = ref[:, 93 : 93 + n].copy()
    ins[:, n // 2 :] = ref[:, 100 + n // 2 - 19 : 100 + n - 19]
    ins += 0.01 * rng.standard_normal(ins.shape)
    data = rng.random(n) > 0.1
    return ins, ref, data


def residual_costs(ins, ref, lo, data):
    frames = lo + np.arange(ins.shape[1])

    def cumulative(shift):
        y = ref[:, np.clip(frames - shift, 0, ref.shape[1] - 1)]
        return np.r_[0, np.cumsum(np.square(ins - y).sum(axis=0) * data)]

    return fitting.CumulativeCosts(cumulative)


def test_scores_match_direct_ncc():
    ins, ref, data = pair()
    # Positive gain and channel-specific DC offsets do not change NCC.
    ins = ins * 3.7 + np.array([[60.0], [-25.0]])
    costs = NumpyNccCosts(ins, ref, 100, data)
    shifts = np.arange(-110, 111)
    for a, b in [(0, 1600), (37, 777), (811, 1593)]:
        use = data[a:b]
        expected = [
            sigproc.ncc0(
                ins[:, a:b][:, use].T,
                ref[:, np.clip(100 + np.arange(a, b) - s, 0, ref.shape[1] - 1)][:, use].T,
            )
            for s in shifts
        ]
        np.testing.assert_allclose(costs.scores(shifts, a, b), expected, atol=5e-12, rtol=0)
    assert costs.best(0, 30, 0, 800) == 7
    assert costs.best(0, 30, 800, 1600) == 19


def test_undefined_ncc():
    for data in (None, np.zeros(100, bool), np.arange(100) == 4):
        costs = NumpyNccCosts(np.ones((2, 100)), np.ones((2, 300)), 100, data)
        assert costs.best(5, 20, 0, 100) == 5


def direct_split(ins, ref, lo, data, center, m, a, b, cuts):
    shifts = np.arange(center - m, center + m + 1)

    def samples(start, stop, shift):
        keep = data[start:stop]
        x = ins[:, start:stop][:, keep].T
        y = ref[:, np.clip(lo + np.arange(start, stop) - shift, 0, ref.shape[1] - 1)][:, keep].T
        return x, y

    def sse(start, stop, shift):
        x, y = samples(start, stop, shift)
        return np.square(x - y).sum()

    total = min(sse(a, b, shift) for shift in shifts)
    gain, left, right = [], [], []
    for cut in cuts:
        l = np.array([sigproc.ncc0(*samples(a, cut, shift)) for shift in shifts])
        r = np.array([sigproc.ncc0(*samples(cut, b, shift)) for shift in shifts])
        l, r = np.where(np.isfinite(l), l, -np.inf), np.where(np.isfinite(r), r, -np.inf)
        sl, sr = shifts[l.argmax()], shifts[r.argmax()]
        good = np.isfinite(l.max()) and np.isfinite(r.max()) and total > 0
        gain.append(1 - (sse(a, cut, sl) + sse(cut, b, sr)) / total if good else -np.inf)
        left.append(sl)
        right.append(sr)
    gain = np.array(gain)
    j = sigproc.median_plateau_index(gain)
    return gain, int(left[j]), int(right[j]), j


def assert_split(actual, expected, atol=5e-11):
    np.testing.assert_allclose(actual[0], expected[0], atol=atol, rtol=0)
    assert actual[1:] == expected[1:], (actual[1:], expected[1:])


def test_split_candidates_use_ncc():
    ins, ref, data = pair(n=450)
    ins = 3.7 * ins + np.array([[60.0], [-25.0]])
    # NCC and SSE select different whole-segment lags: the denominator must stay min SSE.
    residual = residual_costs(ins, ref, 100, data)
    ncc = NumpyNccCosts(ins, ref, 100, data)
    assert residual.best(0, 30, 0, 450) != ncc.best(0, 30, 0, 450)
    made = []

    def factory():
        made.append(True)
        return ncc

    costs = NccBestCosts(residual, factory)
    for a, b in [(0, 450), (17, 417)]:
        cuts = np.arange(a + 50, b - 50, 7)
        assert_split(costs.split(0, 30, a, b, cuts), direct_split(ins, ref, 100, data, 0, 30, a, b, cuts))
    assert np.any(costs.split(0, 30, 0, 450, np.arange(50, 400))[0] < 0)
    assert len(made) == 1
    assert costs.best(0, 30, 0, 225) == 7


def test_split_degenerate():
    for ins, ref, data in (
        (np.ones((2, 100)), np.ones((2, 150)), np.ones(100, bool)),
        (np.ones((2, 100)), np.zeros((2, 150)), np.ones(100, bool)),
        (np.ones((2, 100)), np.ones((2, 150)), np.zeros(100, bool)),
    ):
        ncc = NumpyNccCosts(ins, ref, 0, data)
        costs = NccBestCosts(residual_costs(ins, ref, 0, data), lambda: ncc)
        assert np.isneginf(costs.split(0, 3, 0, 100, np.arange(20, 80))[0]).all()


def test_split_ties_and_zero_sse():
    # All even lags tie exactly; retain the first (lowest) lag, including across GPU chunks.
    ref = np.tile([[-1.0, 1.0]], (1, 70))
    ins = 2 * ref[:, 10:110]
    data = np.ones(100, bool)
    cuts = np.array([20, 40, 60, 80])
    cpu = NumpyNccCosts(ins, ref, 10, data)
    residual = residual_costs(ins, ref, 10, data)
    expected = cpu.split(residual, 0, 2, 0, 100, cuts)
    assert expected[1:3] == (-2, -2)
    assert_split(expected, direct_split(ins, ref, 10, data, 0, 2, 0, 100, cuts))
    if accel.cuda_available():
        gpu = GpuNccCosts(ins, ref, 10, data)
        gr = accel.GpuCosts(ins, ref, 10, data)
        saved, accel.GPU_CHUNK_ELEMENTS = accel.GPU_CHUNK_ELEMENTS, 1
        try:
            assert_split(gpu.split(gr, 0, 2, 0, 100, cuts), expected)
        finally:
            accel.GPU_CHUNK_ELEMENTS = saved
    # Nonconstant identical signals: NCC is defined but the SSE denominator is zero.
    ins = ref[:, 10:110].copy()
    cpu = NumpyNccCosts(ins, ref, 10, data)
    residual = residual_costs(ins, ref, 10, data)
    assert np.isneginf(cpu.split(residual, 0, 2, 0, 100, cuts)[0]).all()
    if accel.cuda_available():
        gpu = GpuNccCosts(ins, ref, 10, data)
        gr = accel.GpuCosts(ins, ref, 10, data)
        assert np.isneginf(gpu.split(gr, 0, 2, 0, 100, cuts)[0]).all()


def test_weak_segment_keeps_finite_ncc_fit():
    settings()
    rng = np.random.default_rng(14)
    ref = 0.001 * rng.standard_normal((3000, 2))
    ins = 1.7 * np.roll(ref, 7, axis=0) + np.array([1.0, -2.0])
    _, cuts, shifts = fitting.find_breakpoints(ins, ref, 100)
    assert cuts == [] and shifts == [70.0], (cuts, shifts)
    corr = fitting.correct(ins, ref, cuts, shifts, 100)
    assert corr["active"] == [True]
    atol = 1e-3 if accel.accelerator() == 'mps' else 1e-5
    np.testing.assert_allclose(corr["offsets"], [70.], atol=atol)
    assert corr["motion_evidence"][0]["status"] == "weak motion"


def test_gpu_scores_and_chunks():
    if not accel.cuda_available():
        pytest.skip('CUDA/Triton unavailable')
    worst = 0.0
    for channels in (1, 2, 3, 6):
        ins, ref, data = pair(channels, 3000)
        for mask in (None, data):
            cpu = NumpyNccCosts(ins, ref, 100, mask)
            gpu = GpuNccCosts(ins, ref, 100, mask)
            shifts = np.arange(-110, 111)
            device_shifts = gpu.torch.as_tensor(shifts, device="cuda")
            for a, b in [(0, 3000), (37, 2134)]:
                expected = cpu.scores(shifts, a, b)
                actual = gpu.scores_tensor(device_shifts, a, b).cpu().numpy()
                worst = max(worst, float(np.max(np.abs(actual - expected))))
                np.testing.assert_allclose(actual, expected, atol=5e-11, rtol=0)
            for chunk in (500, accel.GPU_CHUNK_ELEMENTS):
                saved, accel.GPU_CHUNK_ELEMENTS = accel.GPU_CHUNK_ELEMENTS, chunk
                try:
                    assert gpu.best(0, 30, 0, 3000) == cpu.best(0, 30, 0, 3000)
                finally:
                    accel.GPU_CHUNK_ELEMENTS = saved
    ins, ref, data = pair(2, 450)
    ins = 3.7 * ins + np.array([[60.0], [-25.0]])
    for mask in (None, data):
        keep = np.ones(450, bool) if mask is None else mask
        cpu = NumpyNccCosts(ins, ref, 0, mask)
        cr = residual_costs(ins, ref, 0, keep)
        gpu = GpuNccCosts(ins, ref, 0, mask)
        gr = accel.GpuCosts(ins, ref, 0, mask)
        for chunk in (1, 100_000, accel.GPU_CHUNK_ELEMENTS):
            saved, accel.GPU_CHUNK_ELEMENTS = accel.GPU_CHUNK_ELEMENTS, chunk
            try:
                cuts = np.arange(31, 397, 5)
                expected = direct_split(ins, ref, 0, keep, 0, 30, 11, 419, cuts)
                assert_split(cpu.split(cr, 0, 30, 11, 419, cuts), expected)
                assert_split(gpu.split(gr, 0, 30, 11, 419, cuts), expected)
            finally:
                accel.GPU_CHUNK_ELEMENTS = saved
    for mask in (None, np.zeros(100, bool), np.arange(100) == 4):
        gpu = GpuNccCosts(np.ones((2, 100)), np.ones((2, 300)), 100, mask)
        assert gpu.best(5, 20, 0, 100) == 5
    print(f"integer-lag NCC: max |GPU - NumPy| {worst:.1e}")


def server_case():
    ins, ref, data = pair()
    cpu = residual_costs(ins, ref, 100, data)
    ncc = NumpyNccCosts(ins, ref, 100, data)
    with runner.gpu_server():
        if not os.environ.get("AUDIT_GPU_SERVER"):
            raise RuntimeError("CUDA shared server did not start")
        assert accel.mode() == "remote"
        residual = accel.residual_costs(ins, ref, 100, data)

        def unused_factory():
            raise AssertionError("the GPU path must reuse the residual input tensors")

        costs = NccBestCosts(residual, unused_factory)
        k = np.arange(300, 1300)
        assert_split(costs.split(0, 30, 0, 1600, k), ncc.split(cpu, 0, 30, 0, 1600, k))
        for a, b in [(0, 1600), (0, 800), (800, 1600)]:
            assert costs.best(0, 30, a, b) == ncc.best(0, 30, a, b)
        k = np.arange(300, 1300)
        got, want = costs.split(0, 30, 0, 1600, k), ncc.split(cpu, 0, 30, 0, 1600, k)
        np.testing.assert_allclose(got[0], want[0], atol=1e-12, rtol=0)
        assert got[1:] == want[1:]
        print("GPU server: NCC side lags, SSE gains and cached NCC lag refits agree with NumPy")


def test_gpu_server():
    if not accel.cuda_available():
        pytest.skip('CUDA/Triton unavailable')
    env = dict(os.environ, AUDIT_DEVICE="cuda")
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "--server"], env=env, check=True)


if __name__ == "__main__":
    if "--server" in sys.argv:
        server_case()
    else:
        raise SystemExit(pytest.main([__file__, '-q']))
