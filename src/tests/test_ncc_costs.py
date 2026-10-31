"""Integer-lag NCC refits against direct scores, with the original SSE split search and shared GPU.

Run with python src/tests/test_ncc_costs.py or pytest. GPU checks are skipped without CUDA/Triton.
"""

import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("AUDIT_DEVICE", "cpu")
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


def test_split_candidates_stay_sse_based():
    settings()
    ins, ref, data = pair(n=3000)
    n = ins.shape[1]
    side = lambda a, b, s: sigproc.ncc0(
        ins[:, a:b][:, data[a:b]].T,
        ref[:, np.clip(100 + np.arange(a, b) - s, 0, ref.shape[1] - 1)][:, data[a:b]].T,
    )
    original = residual_costs(ins, ref, 100, data)
    made = []

    def ncc_factory():
        made.append(True)
        return NumpyNccCosts(ins, ref, 100, data)

    wrapped = NccBestCosts(original, ncc_factory)
    cuts = np.arange(300, n - 300)
    expected, actual = original.split(0, 30, 0, n, cuts), wrapped.split(0, 30, 0, n, cuts)
    np.testing.assert_array_equal(actual[0], expected[0])
    assert actual[1:] == expected[1:]
    assert not made  # The split search does not even construct NCC statistics.

    def run(cost):
        seen = []

        class Recorded:
            def split(self, *args):
                out = cost.split(*args)
                seen.append((args[:4], np.asarray(args[4]).copy(), out[0].copy(), out[1:]))
                return out

            def best(self, *args):
                return cost.best(*args)

        fitting.binary_segmentation(Recorded(), side, n, (100 + np.arange(n + 1)) / 100, 100)
        return seen

    a, b = run(original), run(wrapped)
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert x[0] == y[0] and x[3] == y[3]
        np.testing.assert_array_equal(x[1], y[1])
        np.testing.assert_array_equal(x[2], y[2])
    assert len(made) == 1


def test_inactive_segment_keeps_ncc_lag():
    settings()
    rng = np.random.default_rng(14)
    ref = 0.001 * rng.standard_normal((3000, 2))
    ins = 1.7 * np.roll(ref, 7, axis=0) + np.array([1.0, -2.0])
    _, cuts, shifts = fitting.find_breakpoints(ins, ref, 100)
    assert cuts == [] and shifts == [70.0], (cuts, shifts)
    corr = fitting.correct(ins, ref, cuts, shifts, 100)
    assert corr["active"] == [False] and corr["offsets"] == [70.0], corr["offsets"]


def test_gpu_scores_and_chunks():
    if not accel.gpu_available():
        print("skipped: no GPU")
        return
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
            print("skipped: no GPU server")
            return
        assert accel.mode() == "remote"
        residual = accel.residual_costs(ins, ref, 100, data)

        def unused_factory():
            raise AssertionError("the GPU path must reuse the residual input tensors")

        costs = NccBestCosts(residual, unused_factory)
        for a, b in [(0, 1600), (0, 800), (800, 1600)]:
            assert costs.best(0, 30, a, b) == ncc.best(0, 30, a, b)
        k = np.arange(300, 1300)
        got, want = costs.split(0, 30, 0, 1600, k), cpu.split(0, 30, 0, 1600, k)
        np.testing.assert_allclose(got[0], want[0], atol=1e-12, rtol=0)
        assert got[1:] == want[1:]
        print("GPU server: original SSE splits and cached NCC lag refits agree with NumPy")


def test_gpu_server():
    env = dict(os.environ, AUDIT_DEVICE="cuda")
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "--server"], env=env, check=True)


if __name__ == "__main__":
    if "--server" in sys.argv:
        server_case()
    else:
        for test in (
            test_scores_match_direct_ncc,
            test_undefined_ncc,
            test_split_candidates_stay_sse_based,
            test_inactive_segment_keeps_ncc_lag,
            test_gpu_scores_and_chunks,
            test_gpu_server,
        ):
            test()
