"""Coarse offset/rate proposals on real pairs, with independent reference validity.

Fine inference uses a frozen support and accel.cell_nccs(), not this varying objective."""

import numpy as np

_kernel = None
_reduce_kernel = None


def numpy_scores(ref, t_seg, x, xx, rates_ppm, offsets_ms, tc, per_s,
                 bounds=None, min_count=2, ref_use=None, ref_fps=None):
    last = ref.shape[1] - 1
    lower, upper = (0., last / per_s) if bounds is None else bounds
    out = np.full(len(rates_ppm), -np.inf)
    for p, (rate, off) in enumerate(zip(rates_ppm, offsets_ms)):
        q = t_seg - off / 1000 - rate * 1e-6 * (t_seg - tc)
        keep = (q >= lower) & (q <= upper) & (q >= 0) & (q <= last / per_s)
        if ref_use is not None:
            pos = np.clip(q * ref_fps, 0, len(ref_use) - 1)
            keep &= ref_use[np.floor(pos).astype(np.intp)] & ref_use[np.ceil(pos).astype(np.intp)]
        if keep.sum() < min_count:
            continue
        pos = q[keep] * per_s
        i = np.minimum(pos.astype(np.intp), last - 1)
        f = pos - i
        y = ref[:, i] + f * (ref[:, i + 1] - ref[:, i])
        a = x[:, keep] - x[:, keep][:, :1]
        a -= a.mean(axis=1, keepdims=True)
        y -= y[:, :1]
        y -= y.mean(axis=1, keepdims=True)
        den = np.sqrt(np.vdot(a, a) * np.vdot(y, y))
        if den > 0:
            out[p] = np.clip(np.vdot(a, y) / den, -1, 1)
    return out


def kernel():
    global _kernel
    if _kernel is None:
        import triton
        import triton.language as tl

        @triton.jit(do_not_specialize=['M', 'L', 'NV', 'NB'])
        def cells(T, X, Y, V, R, O, P, M, L, NV, NB, tc: tl.float64, per_s: tl.float64,
                  ref_fps: tl.float64, lower: tl.float64, upper: tl.float64,
                  C: tl.constexpr, BLOCK: tl.constexpr):
            p, b = tl.program_id(0), tl.program_id(1)
            j = b * BLOCK + tl.arange(0, BLOCK)
            inside = j < M
            t = tl.load(T + j, mask=inside, other=0.)
            q = t - tl.load(O + p) / 1000. - tl.load(R + p) * 1e-6 * (t - tc)
            keep = inside & (q >= lower) & (q <= upper) & (q >= 0.) & (q <= (L - 1) / per_s)
            vp = tl.minimum(tl.maximum(q * ref_fps, 0.), NV - 1)
            va, vb = tl.floor(vp).to(tl.int64), tl.ceil(vp).to(tl.int64)
            keep &= (tl.load(V + va, mask=inside, other=0) != 0) & (tl.load(V + vb, mask=inside, other=0) != 0)
            pos = tl.minimum(tl.maximum(q * per_s, 0.), L - 1)
            i = tl.minimum(pos.to(tl.int64), L - 2)
            f = pos - i.to(tl.float64)
            # Store anchored block moments; constant decimal samples then have exactly zero energy.
            count = tl.sum(keep.to(tl.float64), 0)
            n = tl.maximum(count, 1.)
            first = tl.min(tl.where(keep, j, M), 0)
            have = first < M
            t0 = tl.load(T + first, have, other=0.)
            q0 = t0 - tl.load(O + p) / 1000. - tl.load(R + p) * 1e-6 * (t0 - tc)
            pos0 = tl.minimum(tl.maximum(q0 * per_s, 0.), L - 1)
            i0 = tl.minimum(pos0.to(tl.int64), L - 2)
            f0 = pos0 - i0.to(tl.float64)
            out = P + (p * NB + b) * (4 * C + 4)
            ex, ey, cov = tl.full((), 0., tl.float64), tl.full((), 0., tl.float64), tl.full((), 0., tl.float64)
            for c in tl.static_range(C):
                x = tl.load(X + c * M + j, mask=keep, other=0.)
                lo = tl.load(Y + c * L + i, mask=keep, other=0.)
                hi = tl.load(Y + c * L + i + 1, mask=keep, other=0.)
                y = tl.where(keep, lo + f * (hi - lo), 0.)
                ax = tl.load(X + c * M + first, have, other=0.)
                yl = tl.load(Y + c * L + i0, have, other=0.)
                yh = tl.load(Y + c * L + i0 + 1, have, other=0.)
                ay = tl.where(have, yl + f0 * (yh - yl), 0.)
                dx, dy = tl.where(keep, x - ax, 0.), tl.where(keep, y - ay, 0.)
                sx, sy = tl.sum(dx, 0), tl.sum(dy, 0)
                tl.store(out + 1 + c, ax)
                tl.store(out + 1 + C + c, sx)
                tl.store(out + 2 + 2 * C + c, ay)
                tl.store(out + 2 + 3 * C + c, sy)
                ex += tl.sum(dx * dx, 0) - sx * sx / n
                ey += tl.sum(dy * dy, 0) - sy * sy / n
                cov += tl.sum(dx * dy, 0) - sx * sy / n
            tl.store(out, count)
            tl.store(out + 1 + 2 * C, ex)
            tl.store(out + 2 + 4 * C, ey)
            tl.store(out + 3 + 4 * C, cov)
        _kernel = cells
    return _kernel


def cuda_scores(ref, t_seg, x, xx, rates_ppm, offsets_ms, tc, per_s,
                bounds=None, min_count=2, ref_use=None, ref_fps=None):
    import torch
    from . import accel
    c, m = x.shape
    if m == 0:
        return np.full(len(rates_ppm), -np.inf)
    L = ref.shape[1]
    lower, upper = (0., (L - 1) / per_s) if bounds is None else bounds
    valid = torch.ones(L, dtype=torch.bool, device='cuda') if ref_use is None else accel._gpu(ref_use)
    vf = per_s if ref_fps is None else ref_fps
    nblk = -(-m // accel.CELL_BLOCK)
    # Bound temporary moments for long recordings and wide grids.
    batch = max(1, accel.CELL_MOMENT_ELEMENTS // max(nblk * (4 * c + 4), 1))
    if len(rates_ppm) > batch:
        return np.concatenate([cuda_scores(ref, t_seg, x, xx, rates_ppm[a:a + batch],
            offsets_ms[a:a + batch], tc, per_s, bounds, min_count, valid, vf)
            for a in range(0, len(rates_ppm), batch)])
    part = torch.empty((len(rates_ppm), nblk, 4 * c + 4), dtype=torch.float64, device='cuda')
    kernel()[(len(rates_ppm), nblk)](accel._gpu(t_seg), accel._gpu(x), ref, valid,
        accel._gpu(np.asarray(rates_ppm, np.float64)), accel._gpu(np.asarray(offsets_ms, np.float64)), part,
        m, L, len(valid), nblk, float(tc), float(per_s), float(vf), float(lower), float(upper),
        C=c, BLOCK=accel.CELL_BLOCK, enable_fp_fusion=False)
    import triton
    out = torch.empty(len(rates_ppm), dtype=torch.float64, device='cuda')
    reduce_kernel()[(len(rates_ppm),)](part, out, nblk, min_count, C=c,
        BLOCK=triton.next_power_of_2(nblk), enable_fp_fusion=False)
    return out.cpu().numpy()


def reduce_kernel():
    """Finish all candidate moments in one launch, including unavailable cells."""
    global _reduce_kernel
    if _reduce_kernel is None:
        import triton
        import triton.language as tl

        @triton.jit(do_not_specialize=['NB', 'MIN'])
        def finish(P, O, NB, MIN, C: tl.constexpr, BLOCK: tl.constexpr):
            p = tl.program_id(0)
            j = tl.arange(0, BLOCK)
            base = P + (p * NB + j) * (4 * C + 4)
            counts = tl.load(base, j < NB, other=0.)
            count = tl.sum(counts, 0)
            n = tl.maximum(count, 1.)
            first = tl.min(tl.where((j < NB) & (counts > 0), j, NB), 0)
            anchor = P + (p * NB + first) * (4 * C + 4)
            ex = tl.sum(tl.load(base + 1 + 2 * C, j < NB, other=0.), 0)
            ey = tl.sum(tl.load(base + 2 + 4 * C, j < NB, other=0.), 0)
            cov = tl.sum(tl.load(base + 3 + 4 * C, j < NB, other=0.), 0)
            for c in tl.static_range(C):
                ax = tl.load(anchor + 1 + c, first < NB, other=0.)
                ay = tl.load(anchor + 2 + 2 * C + c, first < NB, other=0.)
                dx = tl.load(base + 1 + c, j < NB, other=0.) - ax
                dy = tl.load(base + 2 + 2 * C + c, j < NB, other=0.) - ay
                dx += tl.load(base + 1 + C + c, j < NB, other=0.) / tl.maximum(counts, 1.)
                dy += tl.load(base + 2 + 3 * C + c, j < NB, other=0.) / tl.maximum(counts, 1.)
                dx, dy = tl.where(counts > 0, dx, 0.), tl.where(counts > 0, dy, 0.)
                sx, sy = tl.sum(counts * dx, 0), tl.sum(counts * dy, 0)
                ex += tl.sum(counts * dx * dx, 0) - sx * sx / n
                ey += tl.sum(counts * dy * dy, 0) - sy * sy / n
                cov += tl.sum(counts * dx * dy, 0) - sx * sy / n
            den = tl.sqrt(tl.maximum(ex, 0.) * tl.maximum(ey, 0.))
            rho = cov / den
            good = (count >= MIN) & (den > 0.) & (tl.abs(rho) < float('inf'))
            tl.store(O + p, tl.where(good, tl.minimum(tl.maximum(rho, -1.), 1.), -float('inf')))
        _reduce_kernel = finish
    return _reduce_kernel
