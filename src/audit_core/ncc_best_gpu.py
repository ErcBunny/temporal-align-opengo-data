"""Fused float64 sufficient statistics for integer-lag NCC on the shared GPU."""

import numpy as np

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
    """Integer-lag NCC from channel-wise means, covariance and energies on scored samples."""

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

    def best(self, center, m, a, b):
        torch = self.torch
        shifts = torch.arange(center - m, center + m + 1, device="cuda")
        rho = self.scores_tensor(shifts, a, b)
        v, i = rho.max(dim=0)
        return int(torch.where(torch.isfinite(v), shifts[i], center).item())
