"""Fixed-support integer-lag NCC utilities.

Breakpoint estimation uses breakpoint_costs.BreakpointCosts.

Candidate sides maximize NCC; their SSE is compared with the whole segment's minimum SSE.
Undefined correlations are unavailable; an interval with none retains its search centre.
"""

import numpy as np

from .ncc_best_gpu import FusedGpuNccCosts as GpuNccCosts
from .sigproc import median_plateau_index


def _prefix(x):
    return np.pad(np.cumsum(x, axis=-1), [(0, 0)] * (x.ndim - 1) + [(1, 0)])


class NumpyNccCosts:
    """Fixed-support NumPy interval statistics; not the split objective."""

    def __init__(self, ins_ch, omc_ch, lo, data):
        self.x = np.asarray(ins_ch, np.float64)
        self.y = np.asarray(omc_ch, np.float64)
        self.frames = lo + np.arange(self.x.shape[1])
        self.use = np.ones(self.x.shape[1], bool) if data is None else np.asarray(data, bool)
        # Fixed centering reduces cancellation in interval moments; interval means are still recomputed.
        self.x = self.x - (self.x[:, self.use].mean(axis=1, keepdims=True) if self.use.any() else 0.0)
        self.y = self.y - self.y.mean(axis=1, keepdims=True)
        self.count = _prefix(self.use.astype(float))
        self.sx = _prefix(np.where(self.use, self.x, 0.0))
        self.xx = _prefix(np.where(self.use, np.square(self.x).sum(axis=0), 0.0))
        self.cache = {}

    def _moments(self, shift):
        if shift not in self.cache:
            y = self.y[:, np.clip(self.frames - shift, 0, self.y.shape[1] - 1)]
            yy = np.square(y).sum(axis=0)
            xy = (self.x * y).sum(axis=0)
            self.cache[shift] = _prefix(np.where(self.use, np.concatenate([y, yy[None], xy[None]]), 0.0))
        return self.cache[shift]

    def counts(self, a, b):
        return self.count[b] - self.count[a]

    def scores(self, shifts, a, b):
        scalar = np.ndim(a) == 0 and np.ndim(b) == 0
        a, b = np.broadcast_arrays(np.atleast_1d(a), np.atleast_1d(b))
        n = self.counts(a, b)
        sx = self.sx[:, b] - self.sx[:, a]
        ex = self.xx[b] - self.xx[a] - (sx * sx).sum(axis=0) / np.maximum(n, 1)
        d = np.stack([self._moments(int(s))[:, b] - self._moments(int(s))[:, a] for s in shifts])
        sy, yy, xy = d[:, :-2], d[:, -2], d[:, -1]
        ey = yy - (sy * sy).sum(axis=1) / np.maximum(n, 1)
        cov = xy - (sy * sx).sum(axis=1) / np.maximum(n, 1)
        den = np.sqrt(np.maximum(ex, 0) * np.maximum(ey, 0))
        with np.errstate(invalid="ignore", divide="ignore"):
            rho = cov / den
        out = np.where((n >= 2) & (den > 0) & np.isfinite(rho), np.clip(rho, -1, 1), -np.inf)
        return out[:, 0] if scalar else out

    def split(self, residual, center, m, a, b, k, median_half=0):
        """NCC-optimal side lags, scored against the minimum whole-segment SSE; the cut follows
        sigproc.median_plateau_index() on the gain curve."""
        shifts, C = residual.window(center, m)
        total = (C[:, b] - C[:, a]).min()
        gain = np.full(len(k), -np.inf)
        left, right = np.full(len(k), center), np.full(len(k), center)
        # Bound the shifts x candidates score matrices independently of take length.
        step = max(1, 1_000_000 // len(shifts))
        for start in range(0, len(k), step):
            kk = k[start:start + step]
            l, r = self.scores(shifts, a, kk), self.scores(shifts, kk, b)
            il, ir = l.argmax(axis=0), r.argmax(axis=0)
            cols = np.arange(len(kk))
            good = np.isfinite(l[il, cols]) & np.isfinite(r[ir, cols])
            error = C[il, kk] - C[il, a] + C[ir, b] - C[ir, kk]
            stop = start + len(kk)
            if np.isfinite(total) and total > 0:
                gain[start:stop] = np.where(good, 1 - error / total, -np.inf)
            left[start:stop], right[start:stop] = shifts[il], shifts[ir]
        j = median_plateau_index(gain, median_half)
        return gain, int(left[j]), int(right[j]), j

    def best(self, center, m, a, b):
        shifts = np.arange(center - m, center + m + 1)
        rho = self.scores(shifts, a, b)
        return int(shifts[np.argmax(rho)]) if np.isfinite(rho).any() else int(center)


class NccBestCosts:
    """NCC side lags with SSE gain and fixed-support coarse refits."""

    def __init__(self, residual, ncc_factory):
        self.residual, self.ncc_factory, self.ncc = residual, ncc_factory, None

    def split(self, *args):
        return self._context().split(self.residual, *args)

    def best(self, *args):
        return self._context().best(*args)

    def _context(self):
        if self.ncc is None:
            from . import accel

            if isinstance(self.residual, (accel.GpuCosts, accel._RemoteCosts)):
                self.ncc = accel.correlation_for_residual(self.residual)
            else:
                self.ncc = self.ncc_factory()
        return self.ncc
