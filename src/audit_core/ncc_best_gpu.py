"""Fixed-support float64 NCC utilities on the shared GPU.

Real-pair breakpoint estimation uses breakpoint_costs.BreakpointCosts.
"""

import numpy as np

from .sigproc import median_plateau_index

_kernels = None


def kernels():
    global _kernels
    if _kernels is None:
        import triton
        import triton.language as tl

        @triton.jit
        def totals(X, Y, U, F, S, P, NX, NY, A, M, NB, C: tl.constexpr, B: tl.constexpr):
            p, z = tl.program_id(0), tl.program_id(1)
            j = z * B + tl.arange(0, B)
            inside = j < M
            keep = inside & (tl.load(U + A + j, mask=inside, other=0.0) != 0)
            frame = tl.load(F + A + j, mask=inside, other=0)
            lag = tl.load(S + p)
            idx = tl.minimum(tl.maximum(frame - lag, 0), NY - 1)
            out = P + (p * NB + z) * (2 * C + 4)
            xx = tl.zeros([B], tl.float64)
            yy = tl.zeros([B], tl.float64)
            xy = tl.zeros([B], tl.float64)
            for c in tl.static_range(C):
                x = tl.load(X + c * NX + A + j, mask=keep, other=0.0)
                y = tl.load(Y + c * NY + idx, mask=keep, other=0.0)
                tl.store(out + 1 + c, tl.sum(x, 0))
                tl.store(out + 2 + C + c, tl.sum(y, 0))
                xx += x * x
                yy += y * y
                xy += x * y
            tl.store(out, tl.sum(keep.to(tl.float64), 0))
            tl.store(out + 1 + C, tl.sum(xx, 0))
            tl.store(out + 2 + 2 * C, tl.sum(yy, 0))
            tl.store(out + 3 + 2 * C, tl.sum(xy, 0))

        @triton.jit
        def finish(P, R, NB, C: tl.constexpr, B: tl.constexpr):
            p = tl.program_id(0)
            j = tl.arange(0, B)
            mask = j < NB
            base = P + (p * NB + j) * (2 * C + 4)
            n = tl.sum(tl.load(base, mask=mask, other=0.0), 0)
            ex = tl.sum(tl.load(base + 1 + C, mask=mask, other=0.0), 0)
            ey = tl.sum(tl.load(base + 2 + 2 * C, mask=mask, other=0.0), 0)
            cov = tl.sum(tl.load(base + 3 + 2 * C, mask=mask, other=0.0), 0)
            for c in tl.static_range(C):
                sx = tl.sum(tl.load(base + 1 + c, mask=mask, other=0.0), 0)
                sy = tl.sum(tl.load(base + 2 + C + c, mask=mask, other=0.0), 0)
                ex -= sx * sx / tl.maximum(n, 1.0)
                ey -= sy * sy / tl.maximum(n, 1.0)
                cov -= sx * sy / tl.maximum(n, 1.0)
            den = tl.sqrt(tl.maximum(ex, 0.0) * tl.maximum(ey, 0.0))
            rho = cov / den
            good = (n >= 2.0) & (den > 0.0) & (rho == rho) & (tl.abs(rho) < float("inf"))
            tl.store(R + p, tl.where(good, tl.minimum(tl.maximum(rho, -1.0), 1.0), -float("inf")))

        _kernels = totals, finish
    return _kernels


class FusedGpuNccCosts:
    """Fixed-support integer-lag NCC from interval moments."""

    def __init__(self, ins_ch, omc_ch, lo, data):
        import torch
        from . import accel

        x, y = accel._gpu(ins_ch), accel._gpu(omc_ch)
        use = None if data is None else accel._gpu(np.asarray(data, np.float64))
        frames = lo + torch.arange(x.shape[1], device="cuda")
        self._init(x, y, use, frames)

    @classmethod
    def from_residual(cls, residual):
        obj = cls.__new__(cls)
        obj._init(residual.ins, residual.omc, residual.data, residual.frames)
        return obj

    def _init(self, x, y, use, frames):
        import torch

        self.torch = torch
        self.use = torch.ones(x.shape[1], dtype=torch.float64, device="cuda") if use is None else use
        if use is None:
            mean = x.mean(dim=1, keepdim=True)
        else:
            valid = self.use != 0
            # Keep the masked reduction at a fixed shape to avoid host synchronization.
            mean = torch.where(valid, x, 0.0).sum(dim=1, keepdim=True) / valid.sum().clamp(min=1)
        self.x = x - mean
        self.y = y - y.mean(dim=1, keepdim=True)
        self.frames = frames

    def scores_tensor(self, shifts, a, b):
        import triton
        from . import accel

        torch = self.torch
        if b <= a:
            return torch.full((len(shifts),), -torch.inf, dtype=torch.float64, device="cuda")
        block = 1024
        nb = triton.cdiv(b - a, block)
        c = self.x.shape[0]
        # Bound temporary storage by the number of partial sufficient statistics.
        chunk = max(1, accel.GPU_CHUNK_ELEMENTS // max(nb * (2 * c + 4), 1))
        out = []
        scan, finish = kernels()
        for start in range(0, len(shifts), chunk):
            ss = shifts[start : start + chunk]
            part = torch.empty((len(ss), nb, 2 * c + 4), dtype=torch.float64, device="cuda")
            rho = torch.empty(len(ss), dtype=torch.float64, device="cuda")
            scan[(len(ss), nb)](
                self.x,
                self.y,
                self.use,
                self.frames,
                ss,
                part,
                NX=self.x.shape[1],
                NY=self.y.shape[1],
                A=a,
                M=b - a,
                NB=nb,
                C=c,
                B=block,
                enable_fp_fusion=False,
            )
            finish[(len(ss),)](part, rho, NB=nb, C=c, B=triton.next_power_of_2(nb), enable_fp_fusion=False)
            out.append(rho)
        return torch.cat(out)

    def split(self, residual, center, m, a, b, k, median_half=0):
        """Batched interval NCCs on the GPU; only the gain curve and winning lags leave it."""
        from . import accel

        torch = self.torch
        width = b - a
        kk = torch.as_tensor(np.asarray(k) - a, device="cuda")

        def prefix(v):
            return torch.nn.functional.pad(torch.cumsum(v, dim=-1), (1, 0))

        def intervals(v):
            return v[..., kk], v[..., -1:] - v[..., kk]

        use = self.use[a:b] != 0
        count = prefix(use.to(torch.float64))
        nl, nr = intervals(count)
        x = self.x[:, a:b]
        sx = prefix(torch.where(use, x, 0.0))
        sxl, sxr = intervals(sx)
        xx = prefix(torch.where(use, (x * x).sum(dim=0), 0.0))
        exl, exr = intervals(xx)
        exl = exl - (sxl * sxl).sum(dim=0) / nl.clamp(min=1)
        exr = exr - (sxr * sxr).sum(dim=0) / nr.clamp(min=1)
        best_l = torch.full((len(k),), -torch.inf, dtype=torch.float64, device="cuda")
        best_r = best_l.clone()
        sl = torch.full((len(k),), center, dtype=torch.int64, device="cuda")
        sr = sl.clone()
        el, er = torch.zeros_like(best_l), torch.zeros_like(best_r)
        total = torch.full((), torch.inf, dtype=torch.float64, device="cuda")
        shifts = torch.arange(center - m, center + m + 1, device="cuda")
        # Prefixes and candidate matrices are bounded even for long takes and wide windows.
        chunk = max(1, accel.GPU_CHUNK_ELEMENTS // max(12 * width, 1))
        for start in range(0, len(shifts), chunk):
            ss = shifts[start:start + chunk]
            idx = (self.frames[a:b][None, :] - ss[:, None]).clamp(0, self.y.shape[1] - 1)
            yy = torch.zeros((len(ss), width), dtype=torch.float64, device="cuda")
            xy = torch.zeros_like(yy)
            mean_l = torch.zeros((len(ss), len(k)), dtype=torch.float64, device="cuda")
            mean_r, cross_l, cross_r = mean_l.clone(), mean_l.clone(), mean_l.clone()
            for c in range(x.shape[0]):
                y = torch.where(use, self.y[c][idx], 0.0)
                yl, yr = intervals(prefix(y))
                mean_l += yl * yl / nl.clamp(min=1)
                mean_r += yr * yr / nr.clamp(min=1)
                cross_l += yl * sxl[c] / nl.clamp(min=1)
                cross_r += yr * sxr[c] / nr.clamp(min=1)
                yy += y * y
                xy += torch.where(use, x[c], 0.0) * y
            eyl, eyr = intervals(prefix(yy))
            covl, covr = intervals(prefix(xy))

            def score(cov, cross, ey, mean, ex, n):
                den = torch.sqrt(ex.clamp(min=0) * (ey - mean).clamp(min=0))
                rho = (cov - cross) / den
                good = (n >= 2) & (den > 0) & torch.isfinite(rho)
                return torch.where(good, rho.clamp(-1, 1), -torch.inf)

            vl, il = score(covl, cross_l, eyl, mean_l, exl, nl).max(dim=0)
            vr, ir = score(covr, cross_r, eyr, mean_r, exr, nr).max(dim=0)
            C = residual._cumulative(ss, a, b)
            total = torch.minimum(total, C[:, -1].min())
            # Strict comparison preserves the first (lowest) lag on ties across chunks.
            ul, ur = vl > best_l, vr > best_r
            el = torch.where(ul, C[il, kk], el)
            er = torch.where(ur, C[ir, -1] - C[ir, kk], er)
            sl, sr = torch.where(ul, ss[il], sl), torch.where(ur, ss[ir], sr)
            best_l, best_r = torch.maximum(best_l, vl), torch.maximum(best_r, vr)
        good = torch.isfinite(best_l) & torch.isfinite(best_r) & torch.isfinite(total) & (total > 0)
        gain = torch.where(good, 1 - (el + er) / total, -torch.inf).cpu().numpy()
        j = median_plateau_index(gain, median_half)
        return gain, int(sl[j]), int(sr[j]), j

    def best(self, center, m, a, b):
        torch = self.torch
        shifts = torch.arange(center - m, center + m + 1, device="cuda")
        rho = self.scores_tensor(shifts, a, b)
        v, i = rho.max(dim=0)
        return int(torch.where(torch.isfinite(v), shifts[i], center).item())
