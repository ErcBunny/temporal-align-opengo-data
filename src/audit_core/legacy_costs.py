"""Residual-only and fixed-support objectives used by regression tests and direct callers.

Reference-pair estimation uses BreakpointCosts. The fitting/accel aliases below
expose these objectives to those callers.
"""

import numpy as np

from .sigproc import median_plateau_index


def coarse_ncc_costs(ins, omc, fps, sl=None, use=None):
    """Fixed-support integer-lag NCC utility; breakpoint search uses breakpoint_costs()."""
    from . import accel
    from .sigproc import scored
    from .ncc_costs import NumpyNccCosts
    sl = scored(len(omc), fps) if sl is None else sl
    x, y = (np.ascontiguousarray(v.T) for v in (ins[sl], omc))
    data = None if use is None else use[sl]
    return (accel.correlation_costs(x, y, sl.start, data) if accel.device() == 'cuda'
            else NumpyNccCosts(x, y, sl.start, data))


class CumulativeCosts:
    """Residual-only adapter for binary_segmentation(), used by regression tests.

    Built from ``cumulative(s)``, the cumulative per-frame
    squared residual (L + 1 values) at a shift of s frames; accel.residual_costs() is the same on the GPU."""

    def __init__(self, cumulative):
        self.cumulative = cumulative

    def window(self, center, m):
        S = np.arange(center - m, center + m + 1)
        return S, np.array([self.cumulative(s) for s in S])

    def split(self, center, m, a, b, k, median_half=0):
        """The removed fraction of the residual at each split k (array) of [a, b), each side at its best shift
        within +/- m of ``center``; the chosen split's index into k (sigproc.median_plateau_index()) and its
        two sides' shifts."""
        S, C = self.window(center, m)
        before, after = C[:, k] - C[:, [a]], C[:, [b]] - C[:, k]
        gain = 1 - (before.min(axis=0) + after.min(axis=0)) / (C[:, b] - C[:, a]).min()
        j = median_plateau_index(gain, median_half)
        return gain, int(S[np.argmin(before[:, j])]), int(S[np.argmin(after[:, j])]), j

    def best(self, center, m, a, b):
        """The shift within +/- m of ``center`` with the least residual over [a, b)."""
        S, C = self.window(center, m)
        return int(S[np.argmin(C[:, b] - C[:, a])])


class GpuCosts:
    """Residual-only GPU costs for direct callers: ``ins_ch`` (channels,
    L frames from ``lo``) against ``omc_ch`` (channels, n frames) at frame - s for whole-frame shifts s (clamped to
    the ends), the per-frame squared residual summed over the channels and weighted by ``data`` (bool per frame or
    None), its sums over a segment's frames taken chunk by chunk of shifts; only the results leave the GPU."""

    def __init__(self, ins_ch, omc_ch, lo, data):
        import torch
        from .accel import _gpu
        self.torch = torch
        self.ins, self.omc = _gpu(ins_ch), _gpu(omc_ch)
        self.frames = lo + torch.arange(self.ins.shape[1], device='cuda')
        self.data = None if data is None else _gpu(np.asarray(data, np.float64))

    def _cumulative(self, shifts, a, b):
        """Per shift (rows) the cumulative residual over the frames [a, b), from 0 at a: (shifts, b - a + 1)."""
        torch = self.torch
        idx = (self.frames[a:b][None, :] - shifts[:, None]).clamp(0, self.omc.shape[1] - 1)
        r = sum((self.ins[c, a:b][None, :] - self.omc[c][idx]) ** 2 for c in range(self.ins.shape[0]))
        if self.data is not None:
            r = r * self.data[a:b]
        return torch.nn.functional.pad(torch.cumsum(r, dim=1), (1, 0))

    def _chunks(self, center, m, width):
        from .accel import GPU_CHUNK_ELEMENTS
        shifts = self.torch.arange(center - m, center + m + 1, device='cuda')
        step = max(1, GPU_CHUNK_ELEMENTS // max(width, 1))
        return [shifts[i:i + step] for i in range(0, len(shifts), step)]

    def split(self, center, m, a, b, k, median_half=0):
        """As fitting.CumulativeCosts.split()."""
        torch = self.torch
        kk = torch.as_tensor(np.asarray(k) - a, device='cuda')
        best_b = None
        for shifts in self._chunks(center, m, b - a):
            C = self._cumulative(shifts, a, b)
            Ck = C[:, kk]
            vb, ib = Ck.min(dim=0)
            va, ia = (C[:, -1:] - Ck).min(dim=0)
            vt = C[:, -1].min()
            if best_b is None:
                best_b, s_b, best_a, s_a, total = vb, shifts[ib], va, shifts[ia], vt
            else:
                ub, ua = vb < best_b, va < best_a
                best_b, s_b = torch.where(ub, vb, best_b), torch.where(ub, shifts[ib], s_b)
                best_a, s_a = torch.where(ua, va, best_a), torch.where(ua, shifts[ia], s_a)
                total = torch.minimum(total, vt)
        gain = (1 - (best_b + best_a) / total).cpu().numpy()
        j = median_plateau_index(gain, median_half)
        return gain, int(s_b[j]), int(s_a[j]), j

    def best(self, center, m, a, b):
        """As fitting.CumulativeCosts.best()."""
        best, s_best = None, None
        for shifts in self._chunks(center, m, b - a):
            v, i = self._cumulative(shifts, a, b)[:, -1].min(dim=0)
            if best is None or v < best:
                best, s_best = v, shifts[i]
        return int(s_best)
