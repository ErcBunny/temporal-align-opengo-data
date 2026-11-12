"""Native-grid cubic references shared by search and reporting.

Each continuous run admitted by the construction mask gets its own not-a-knot spline.
Coefficients use seconds from the left native knot, in channel/degree/frame
order. The construction mask defines the knots; additional query eligibility
masks do not change the stored coefficients.
Singletons support only their exact time; gaps and recording ends never
extrapolate. CPU and CUDA directly evaluate the same stored coefficients.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.interpolate import CubicSpline, PPoly


def box_support(times, tc, rates, offsets, starts, ends):
    """Sensor samples whose affine query box lies wholly inside one run.

    ``starts`` and ``ends`` are the inclusive native timestamps of each valid
    run. The affine query's extrema are at the four offset/rate corners; its
    ENTIRE interval must stay in a single run (valid corners alone miss holes).
    Times and offsets are seconds and milliseconds, rates ppm, as in warp().
    """
    corners = np.array([times-off/1000-rate*1e-6*(times-tc)
                        for rate in (rates[0], rates[-1]) for off in (offsets[0], offsets[-1])])
    lo, hi = corners.min(axis=0), corners.max(axis=0)
    if not len(starts):
        return np.zeros(len(times), bool)
    run = np.searchsorted(starts, lo, side='right')-1
    # Conservative float64 roundoff guard: no gap placeholder can enter at a
    # boundary because of a different evaluation order in an accelerator.
    guard = 32*np.finfo(float).eps*(np.maximum(abs(times), abs(tc))+np.maximum(abs(lo), abs(hi))+1)
    return (run >= 0) & (lo > starts[np.maximum(run, 0)]+guard) & (hi < ends[np.maximum(run, 0)]-guard)


@dataclass(frozen=True, eq=False)
class CubicReference:
    """A prepared reference with identity equality, not array-value equality.

    Frozen attributes do not make the arrays immutable. Treat their contents as
    read-only; dataclasses.replace() shares any arrays not explicitly replaced.
    """
    coefficients: np.ndarray
    valid: np.ndarray
    fps: float
    sample_shape: tuple
    knots: np.ndarray
    origin_s: float = 0.
    construction_valid: np.ndarray | None = None

    @classmethod
    def from_samples(cls, values, fps, valid=None, *, origin_s=0.):
        values = np.asarray(values, dtype=np.float64)
        if values.ndim < 1 or not np.isfinite(fps) or fps <= 0 or not np.isfinite(origin_s):
            raise ValueError('Reference needs sampled values and a positive finite frame rate')
        n = len(values)
        shape = values.shape[1:]
        channels = int(np.prod(shape)) if shape else 1
        x = values.reshape(n, channels)
        observed = np.isfinite(x).all(axis=1)
        if valid is not None:
            mask = np.asarray(valid, dtype=bool)
            if mask.shape != (n,):
                raise ValueError('Reference validity must match its native frames')
            observed &= mask
        coefficients = np.zeros((channels, 4, n), dtype=np.float64)
        knots = origin_s + np.arange(n) / fps
        starts = np.flatnonzero(observed & ~np.r_[False, observed[:-1]]) if n else []
        ends = np.flatnonzero(observed & ~np.r_[observed[1:], False]) + 1 if n else []
        for a, b in zip(starts, ends):
            if b - a > 1:
                spline = CubicSpline(knots[a:b], x[a:b], axis=0)
                coefficients[:, :, a:b - 1] = spline.c.transpose(2, 0, 1)
            # Exact end knots, including isolated samples, retain their observation.
            coefficients[:, 3, b - 1] = x[b - 1]
        return cls(coefficients, observed, float(fps), shape, knots, float(origin_s), observed.copy())

    @property
    def end_s(self):
        return self.origin_s + (len(self.valid) - 1) / self.fps

    def guard(self, valid=None, *, edge_s=0.):
        """Restrict query eligibility without changing any polynomial or knot."""
        if not np.isfinite(edge_s) or edge_s < 0:
            raise ValueError('Reference edge guard must be finite and nonnegative')
        keep = self.valid.copy()
        if valid is not None:
            mask = np.asarray(valid, dtype=bool)
            if mask.shape != keep.shape:
                raise ValueError('Reference guard must match native frames')
            keep &= mask
        frame = np.arange(len(keep))
        keep &= (frame >= edge_s*self.fps) & (len(keep)-1-frame >= edge_s*self.fps)
        return replace(self, valid=keep)

    def retime(self, *, origin_s=0., scale=1.):
        """Express native coefficients on the affine clock origin_s + scale*t."""
        if not np.isfinite(scale) or scale <= 0 or not np.isfinite(origin_s):
            raise ValueError('Reference clock must have finite origin and positive scale')
        coefficients = self.coefficients / np.array([scale**3, scale**2, scale, 1.])[None, :, None]
        return replace(self, coefficients=coefficients, fps=self.fps/scale,
                       knots=origin_s + scale*self.knots, origin_s=origin_s + scale*self.origin_s)

    def query_valid(self, times):
        return self.coordinates(times)[2]

    def common_support(self, times, tc, rates, offsets):
        """Sensor samples whose complete affine query box stays in one native run."""
        starts = self.knots[self.valid & ~np.r_[False, self.valid[:-1]]]
        ends = self.knots[self.valid & ~np.r_[self.valid[1:], False]]
        return box_support(times, tc, rates, offsets, starts, ends)

    def coordinates(self, query, valid=None):
        """Native interval, local seconds and support, with exact knot ownership."""
        q = np.asarray(query, dtype=np.float64)
        n = len(self.valid)
        observed = self.valid
        if valid is not None:
            mask = np.asarray(valid, dtype=bool)
            if mask.shape != (n,):
                raise ValueError('Query eligibility must match the native reference frames')
            observed = observed & mask
        if not n:
            return np.zeros(q.shape, np.intp), np.zeros(q.shape), np.zeros(q.shape, bool)
        finite = np.isfinite(q)
        i = np.floor(np.clip((np.where(finite, q, self.origin_s)-self.origin_s)*self.fps, 0, n-1)).astype(np.intp)
        # q*fps can round across a knot. Compare with the actual native timestamps
        # used by SciPy, without admitting queries outside an observed run.
        i = np.where((i > 0) & (q < self.knots[i]), i - 1, i)
        right = np.minimum(i + 1, n - 1)
        i = np.where((i < n - 1) & (q >= self.knots[right]), right, i)
        left = self.knots[i]
        supported = (finite & (q >= self.origin_s) & (q <= self.knots[-1]) & observed[i]
                     & ((q == left) | ((i < n - 1) & observed[np.minimum(i + 1, n - 1)])))
        return i, q - left, supported

    def at(self, query):
        q = np.asarray(query, dtype=np.float64)
        if not len(self.valid):
            return np.full(q.shape + self.sample_shape, np.nan)
        i, dt, valid = self.coordinates(q)
        dt = np.where(valid, dt, 0.)
        a, b, c, d = (self.coefficients[:, degree, i] for degree in range(4))
        values = ((a * dt + b) * dt + c) * dt + d
        values = np.where(valid, values, np.nan)
        return np.moveaxis(values, 0, -1).reshape(q.shape + self.sample_shape)

    def numpy_evaluator(self):
        """Compile the same coefficients for repeated CPU score queries.

        PPoly locates native intervals and evaluates them in compiled code.
        Undefined intervals remain NaN; exact run ends, including singletons,
        retain their observations. Working buffers belong to this callable,
        so they are never copied into a CUDA reference or sent to the server.
        """
        if not len(self.valid):
            return lambda q: np.full(np.shape(q) + self.sample_shape, np.nan)
        coefficients = self.coefficients.transpose(1, 2, 0).copy(order='C')
        intervals = self.valid & np.r_[self.valid[1:], False]
        coefficients[:, ~intervals] = np.nan
        # Match one coefficient slot per native frame; exact ends are restored below.
        polynomial = PPoly.construct_fast(coefficients, np.r_[self.knots, self.knots[-1]], extrapolate=False)
        ends = np.flatnonzero(self.valid & ~np.r_[self.valid[1:], False])
        end_times, end_values = self.knots[ends], self.coefficients[:, 3, ends].T

        def evaluate(query):
            q = np.asarray(query, dtype=np.float64)
            values = polynomial(q)
            if len(ends):
                i = np.minimum(np.searchsorted(end_times, q), len(ends) - 1)
                exact = q == end_times[i]
                values[exact] = end_values[i[exact]]
            return values.reshape(q.shape + self.sample_shape)
        return evaluate


_cuda_ops = None


def cuda_ops():
    """Lazy Triton versions of coordinates and polynomial evaluation."""
    global _cuda_ops
    if _cuda_ops is None:
        import triton
        import triton.language as tl

        @triton.jit
        def coordinates(q, valid, knots, n, fps: tl.float64, end: tl.float64):
            finite = tl.abs(q) < float('inf')
            start = tl.load(knots)
            pos = tl.minimum(tl.maximum((tl.where(finite, q, start)-start)*fps, 0.), n-1)
            i = tl.floor(pos).to(tl.int64)
            i = tl.where((i > 0) & (q < tl.load(knots + i)), i - 1, i)
            right = tl.minimum(i + 1, n - 1)
            i = tl.where((i < n - 1) & (q >= tl.load(knots + right)), right, i)
            left = tl.load(knots + i)
            v0 = tl.load(valid + i) != 0
            v1 = tl.load(valid + tl.minimum(i + 1, n - 1)) != 0
            good = (finite & (q >= start) & (q <= end) & v0
                    & ((q == left) | ((i < n - 1) & v1)))
            return i, q - left, good

        @triton.jit
        def value(coefficients, channel, i, dt, n):
            base = coefficients + channel * 4 * n + i
            a = tl.load(base)
            b = tl.load(base + n)
            c = tl.load(base + 2 * n)
            d = tl.load(base + 3 * n)
            return ((a * dt + b) * dt + c) * dt + d

        _cuda_ops = coordinates, value
    return _cuda_ops
