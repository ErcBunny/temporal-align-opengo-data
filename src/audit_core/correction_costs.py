"""Coarse offset/rate proposals on real pairs, with independent reference validity.

Fine inference uses a frozen support and accel.cell_nccs(), not this varying objective.
The unused xx argument is retained for call compatibility; each coarse cell's
sensor energy must be recomputed on its own real pairs.
"""

import numpy as np

_kernel = None
_reduce_kernel = None


def numpy_scores(ref, t_seg, x, xx, rates_ppm, offsets_ms, tc,
                 bounds=None, min_count=2, ref_use=None):
    lower, upper = (0., (len(ref.valid) - 1) / ref.fps) if bounds is None else bounds
    out = np.full(len(rates_ppm), -np.inf)
    if not len(ref.valid):
        return out
    evaluate = ref.numpy_evaluator()
    for p, (rate, off) in enumerate(zip(rates_ppm, offsets_ms)):
        q = t_seg - off / 1000 - rate * 1e-6 * (t_seg - tc)
        _, _, keep = ref.coordinates(q, ref_use)
        keep &= (q >= lower) & (q <= upper)
        if keep.sum() < min_count:
            continue
        y = evaluate(q[keep]).reshape(int(keep.sum()), -1).T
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
        from .reference import cuda_ops
        coordinates, value = cuda_ops()

        @triton.jit(do_not_specialize=['M', 'L', 'NB'])
        def cells(T, X, Y, V, K, R, O, P, M, L, NB, tc: tl.float64, fps: tl.float64,
                  end: tl.float64, lower: tl.float64, upper: tl.float64,
                  C: tl.constexpr, BLOCK: tl.constexpr):
            p, b = tl.program_id(0), tl.program_id(1)
            j = b * BLOCK + tl.arange(0, BLOCK)
            inside = j < M
            t = tl.load(T + j, mask=inside, other=0.)
            q = t - tl.load(O + p) / 1000. - tl.load(R + p) * 1e-6 * (t - tc)
            i, dt, supported = coordinates(q, V, K, L, fps, end)
            keep = inside & supported & (q >= lower) & (q <= upper)
            # Store anchored block moments; constant decimal samples then have exactly zero energy.
            count = tl.sum(keep.to(tl.float64), 0)
            n = tl.maximum(count, 1.)
            first = tl.min(tl.where(keep, j, M), 0)
            have = first < M
            t0 = tl.load(T + first, have, other=0.)
            q0 = t0 - tl.load(O + p) / 1000. - tl.load(R + p) * 1e-6 * (t0 - tc)
            i0, dt0, _ = coordinates(q0, V, K, L, fps, end)
            out = P + (p * NB + b) * (4 * C + 4)
            ex, ey, cov = tl.full((), 0., tl.float64), tl.full((), 0., tl.float64), tl.full((), 0., tl.float64)
            for c in tl.static_range(C):
                x = tl.load(X + c * M + j, mask=keep, other=0.)
                y = tl.where(keep, value(Y, c, i, dt, L), 0.)
                ax = tl.load(X + c * M + first, have, other=0.)
                ay = tl.where(have, value(Y, c, i0, dt0, L), 0.)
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


def cuda_scores(ref, t_seg, x, xx, rates_ppm, offsets_ms, tc,
                bounds=None, min_count=2, ref_use=None):
    import torch
    from . import accel
    c, m = x.shape
    if m == 0 or not len(ref.valid) or not len(rates_ppm):
        return np.full(len(rates_ppm), -np.inf)
    L = len(ref.valid)
    lower, upper = (0., (L - 1) / ref.fps) if bounds is None else bounds
    valid = ref.valid if ref_use is None else ref.valid & accel._gpu(ref_use)
    nblk = -(-m // accel.CELL_BLOCK)
    # Bound temporary moments for long recordings and wide grids.
    batch = max(1, accel.CELL_MOMENT_ELEMENTS // max(nblk * (4 * c + 4), 1))
    if len(rates_ppm) > batch:
        return np.concatenate([cuda_scores(ref, t_seg, x, xx, rates_ppm[a:a + batch],
            offsets_ms[a:a + batch], tc, bounds, min_count, valid)
            for a in range(0, len(rates_ppm), batch)])
    part = torch.empty((len(rates_ppm), nblk, 4 * c + 4), dtype=torch.float64, device='cuda')
    kernel()[(len(rates_ppm), nblk)](accel._gpu(t_seg), accel._gpu(x), ref.coefficients, valid, ref.knots,
        accel._gpu(np.asarray(rates_ppm, np.float64)), accel._gpu(np.asarray(offsets_ms, np.float64)), part,
        m, L, nblk, float(tc), ref.fps, (L - 1) / ref.fps, float(lower), float(upper),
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
