"""The breakpoint search, the correction and their conventions on synthetic pairs whose truth is known: python
src/tests/test_fitting.py (each test also runs under pytest). The settings are PRISM's (cfg/audit_prism.yaml); NumPy
unless AUDIT_DEVICE says otherwise.

A pair: the reference F(t) on the frames, the sensor F(t - d(t) / 1000) (d in ms, positive: the sensor late), F a sum
of sinusoids (0.3-3 Hz, incommensurate) on two channels."""

import os
import sys
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

import numpy as np

from audit_core import fitting, pipeline, sigproc
from audit_core import params as P

FPS = 100.0


def settings():
    from audits.prism.settings import apply_settings, load_config
    apply_settings(load_config(ROOT / 'cfg' / 'audit_prism.yaml')[1])


def signal(seed, k=8, channels=2):
    """F(t): (times) -> (times, channels)."""
    rng = np.random.default_rng(seed)
    f, a, p = rng.uniform(0.3, 3, (k, channels)), rng.uniform(1, 3, (k, channels)), rng.uniform(0, 2 * np.pi, (k, channels))
    return lambda t: (a * np.sin(2 * np.pi * f * np.asarray(t)[:, None, None] + p)).sum(axis=1)


def pair(d_ms, seconds, seed=0, noise=0.05):
    """(sensor, reference) on the frames, the sensor at offset d_ms(t) (ms, an array over t)."""
    F, t = signal(seed), np.arange(int(seconds * FPS)) / FPS
    rng = np.random.default_rng(seed + 100)
    return F(t - d_ms(t) / 1000) + noise * rng.standard_normal((len(t), 2)), F(t)


def fit(ins, ref):
    """The pipeline the audits run: breakpoint search, drift merge, misfit check, correction. Returns the
    breakpoints and the correction."""
    n = len(ins)
    sl = sigproc.scored(n, FPS)

    def one(breakpoints, shifts):
        corr = fitting.correct(ins, ref, breakpoints, shifts, FPS)
        tau = fitting.corrected_times(n, FPS, corr)
        ref_at = sigproc.at_times(ref, tau, FPS)
        use = np.zeros(n, bool)
        use[sl] = True
        use &= np.isfinite(ref_at).all(axis=1)
        return pipeline.PairEvaluation(corr, sigproc.ncc0(ins[use], ref_at[use]), tau, ref_at, use)

    tests, breakpoints, shifts = fitting.find_breakpoints(ins, ref, FPS)
    selected = pipeline.select_candidates(tests, breakpoints, shifts, one, sensor=ins, fps=FPS)
    return selected.breakpoints, selected.best.correction


def test_offset_and_rate():
    """T1: one segment at a known offset and rate; the offset is read at the segment's centre."""
    settings()
    d0, rate, tc = 23.0, -150.0, 37.0
    d = lambda t: d0 + rate * 1e-3 * (t - tc)
    ins, ref = pair(d, 90)
    corr = fitting.correct(ins, ref, [], [0.0], FPS)
    c = corr['centres'][0]
    assert abs(corr['offsets'][0] - d(np.array([c]))[0]) < 0.25, (corr['offsets'], d(np.array([c])))
    assert abs(corr['rates'][0] - rate) < 10, corr['rates']
    print(f'T1 offset {corr["offsets"][0]:.2f} ms (true {d(np.array([c]))[0]:.2f}), rate {corr["rates"][0]:.1f} ppm')


def test_step_found():
    """T2a: a +60 ms step (the sensor later by 60 ms after it) at 100 s is found there, with its step."""
    settings()
    ins, ref = pair(lambda t: np.where(t < 100, 0.0, 60.0), 200)
    breakpoints, corr = fit(ins, ref)
    assert len(breakpoints) == 1, breakpoints
    assert abs(breakpoints[0][0] - 100) < 0.5, breakpoints
    step = fitting.breakpoint_steps(corr)[0]
    assert abs(step - 60) < 1, step
    print(f'T2 step found at {breakpoints[0][0]:.2f} s, {step:.1f} ms')


def test_drift_merged():
    """T2b: a steady drift (1000 ppm over 200 s: 200 ms in all) needs no breakpoint: any the search proposes is
    merged, and the rate takes it up."""
    settings()
    ins, ref = pair(lambda t: 1.0 * (t - 100), 200, seed=3)
    breakpoints, corr = fit(ins, ref)
    assert breakpoints == [], breakpoints
    assert abs(corr['rates'][0] - 1000) < 10, corr['rates']
    print(f'T2 drift: no breakpoint, rate {corr["rates"][0]:.1f} ppm')


def hand_correction():
    """Two segments of 10 s at 100 fps, by hand."""
    return dict(segs=[(0, 1000), (1000, 2000)], offsets=[10.0, 50.0], centres=[5.0, 15.0], rates=[100.0, -200.0],
                cut_times=[10.0])


def test_conventions():
    """T3: corrected_times(), breakpoint_steps() and warp() agree with the model t' = t - d / 1000 - rate 1e-6 (t - tc)
    and with each other; a negative step leaves a gap of its size."""
    corr = hand_correction()
    tau = fitting.corrected_times(2000, FPS, corr)
    assert abs(tau[500] - (5.0 - 0.010)) < 1e-12
    assert abs(tau[1500] - (15.0 - 0.050)) < 1e-12
    assert abs(tau[1999] - (19.99 - 0.050 + 200e-6 * (19.99 - 15.0))) < 1e-12
    # the step: d jumps at 10 s from 10 + 100e-3 * 5 = 10.5 ms to 50 - 200e-3 * (-5) = 51 ms
    assert abs(fitting.breakpoint_steps(corr)[0] - 40.5) < 1e-9
    # warp(): the sensor value at each OMC frame is the sample whose corrected time is there
    x = np.arange(2000) / FPS
    w = fitting.warp(x, FPS, corr)
    k = np.flatnonzero(np.isfinite(w))
    assert np.max(np.abs(np.interp(w[k], x, tau) - k / FPS)) < 1e-9
    # a negative step (the sensor lost time): the OMC frames between the two segments' corrected times stay empty
    corr['offsets'] = [50.0, 10.0]
    corr['rates'] = [0.0, 0.0]
    step = fitting.breakpoint_steps(corr)[0]
    w = fitting.warp(x, FPS, corr)
    gap = np.flatnonzero(~np.isfinite(w[900:1100])) + 900
    assert step == -40.0 and len(gap) == 4, (step, gap)
    print(f'T3 conventions hold; a {step:.0f} ms step leaves {len(gap)} empty frames')


def test_masked_ncc_curve():
    """T4: the masked NCC curve against a loop over the windows, with both masks."""
    rng = np.random.default_rng(4)
    n, m, ch = 120, 400, 2
    x, y = rng.standard_normal((n, ch)), rng.standard_normal((m, ch))
    for x_valid in (None, rng.random(n) > 0.3):
        valid = rng.random(m) > 0.2
        vx = np.ones(n, bool) if x_valid is None else x_valid
        r = sigproc.masked_ncc_curve(np.where(vx[:, None], x, 0.0), np.where(valid[:, None], y, 0.0), valid, x_valid)
        for j in range(m - n + 1):
            both = vx & valid[j:j + n]
            if both.sum() < vx.sum() / 2:
                assert np.isnan(r[j])
                continue
            a, b = x[both], y[j:j + n][both]
            a, b = a - a.mean(axis=0), b - b.mean(axis=0)
            want = (a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum())
            assert abs(r[j] - want) < 1e-9, (j, r[j], want)
    print('T4 masked NCC curve: as the loop over the windows')


def test_session_shift():
    """T5: ImbalanSense's convention. A session whose right foot is R'[i] = R[i + d] has the curve c(s + d) of the
    unshifted one, so score.features(curve, d) reads it: its zero-lag score c(d), and its best shift (the shifted
    session's own) is -d where L and R are in sync; fit.correction()'s R''[i] = R'[i + c] then puts it back at c = -d.
    A stand-in score (the NCC of L against R at each shift) replaces the encoder."""
    from audits.imbalansense.score import features
    rng = np.random.default_rng(5)
    T, W, span, d = 600, 60, 25, 17
    L = np.convolve(rng.standard_normal(T + 4 * W), np.ones(9) / 9, 'same')
    R = L + 0.3 * rng.standard_normal(len(L))
    a = 2 * W

    def curve(R, half):
        return np.array([np.corrcoef(L[a:a + T // 2], R[a + s:a + s + T // 2])[0, 1] for s in range(-half, half + 1)])

    wide = curve(R, span + d)
    shifted = np.roll(R, -d)                                     # R'[i] = R[i + d]
    f, g = features(wide, d, span, 10), features(curve(shifted, span), 0, span, 10)
    assert all(abs(f[k] - g[k]) < 1e-12 for k in f), (f, g)
    assert f['best_ms'] == -d * 10, f
    print(f'T5 a session shifted by {d} frames: s0 {f["s0"]:.3f}, best shift {f["best_ms"]:.0f} ms (-d)')


def test_peak_shape():
    """T6: peak_ellipse() on an exact quadratic peak, offset x rate correlated by rho: its tilt is rho and its area
    pi tol sx sy / (k sqrt(1 - rho^2)); plateau_span() on a parabola gives +/- sqrt(tol / curvature)."""
    settings()
    offsets, rates = np.arange(-6, 6.01, 0.5), np.arange(-240, 241, 20.0)
    sx, sy, k = 2.0, 80.0, 0.001
    for rho in (0.6, -0.6, 0.0):
        X, Y = np.meshgrid(offsets / sx, rates / sy)
        g = 0.5 - k * (X ** 2 + Y ** 2 - 2 * rho * X * Y)
        e = fitting.peak_ellipse(g, offsets, rates)
        area = np.pi * P.RATE_PLATEAU_TOL * sx * sy / (k * np.sqrt(1 - rho ** 2))
        assert abs(e['tilt'] - rho) < 1e-6 and abs(e['area'] / area - 1) < 1e-6, (rho, e['tilt'], e['area'], area)
    x = np.arange(-50, 50.01, 0.5)
    curv = 1e-5
    lo, hi, edge = fitting.plateau_span(0.3 - curv * (x - 1.3) ** 2, x)
    half = np.sqrt(P.RATE_PLATEAU_TOL / curv)
    assert not edge and abs(lo - (1.3 - half)) < 0.05 and abs(hi - (1.3 + half)) < 0.05, (lo, hi, half)
    print(f'T6 ellipse tilt and area exact; plateau {lo:.2f} to {hi:.2f} (true {1.3 - half:.2f} to {1.3 + half:.2f})')


def test_correct_needs_one_shift_per_segment():
    try:
        fitting.correct(np.zeros((10, 1)), np.zeros((10, 1)), [], [], FPS)
    except ValueError as exc:
        assert 'one entering shift' in str(exc)
    else:
        raise AssertionError('correct() accepted a segment without an entering shift')


if __name__ == '__main__':
    for test in (test_conventions, test_masked_ncc_curve, test_session_shift, test_peak_shape, test_offset_and_rate,
                 test_step_found, test_drift_merged, test_correct_needs_one_shift_per_segment):
        test()
