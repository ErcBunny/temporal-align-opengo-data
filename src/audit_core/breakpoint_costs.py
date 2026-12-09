"""Integer-lag proposals on real pairs, with split gains checked on common sensor samples.

A node nominates its whole lag and each candidate's two side lags by NCC on their
own valid pairs. For that candidate, the whole nomination and the piecewise model
must both cover every evaluation sample. A cut is eligible only when each side's
nominated lag has enough common support in the window adjacent to the cut
(local_fraction of min_count), so a cut inside a sampling gap is not nominated.
The null is then refitted by minimum SSE among constant lags covering that entire frozen set.
The cut is chosen on the gain curve after a centre-anchored median filter: the first maximum
plateau of the filtered curve is taken at its midpoint. Reference times need not stay inside the
sensor side's numeric time interval. NumPy and the shared CUDA server
use the same calculations; the reference and sensor retain independent masks.
"""

from collections import OrderedDict
import sys

import numpy as np

from .sigproc import median_plateau_index


class BreakpointCosts:
    """Vectorized interval moments and common-sample gains, on CPU or CUDA.

    ``ins`` / ``ref`` are channel-major; sensor column zero is reference frame
    ``lo``. ``min_count`` applies to each side's real pairs and common samples;
    ``local_fraction`` of it must lie in the ``min_count``-long window adjacent
    to a cut on each side (0 disables that gate).
    The contiguous-reference path uses interval queries only. Gapped references
    batch nominated side lags on the whole nomination's support, then correct
    null SSE/validity only at samples each side loses. Node views share immutable
    inputs and scan only their sensor interval. Only bounded scalar best-lag
    results are cached; no moment tensors persist between public calls. Prefix
    storage within a call grows with node length, lag count and channels;
    batching temporaries does not bound total memory independently of the input.
    """

    BEST_CACHE_BYTES = 64 * 1024
    BEST_CACHE_ENTRIES = 128
    # Returned prefix/valid/error arrays for nominated side lags, not the whole
    # search workspace. One lag is the minimum even if its prefix exceeds this.
    GAPPED_SIDE_BYTES = 64 * 1024 * 1024

    def __init__(self, ins, ref, lo, use=None, ref_use=None, min_count=2, local_fraction=0.,
                 cuda=False, device=None):
        if not (0. <= local_fraction <= 1.):
            raise ValueError('local_fraction must be within [0, 1]')
        x, y = np.asarray(ins, np.float64), np.asarray(ref, np.float64)
        ux, uy = np.isfinite(x).all(axis=0), np.isfinite(y).all(axis=0)
        if use is not None:
            ux &= np.asarray(use, bool)
        if ref_use is not None:
            uy &= np.asarray(ref_use, bool)
        if device is None and cuda:
            device = 'cuda'
        self.device = device
        self.cuda = device is not None
        if self.cuda:
            import torch
            self.xp = torch
            self.dtype = torch.float64 if device == 'cuda' else torch.float32
        else:
            self.xp = np
        self.lo, self.n, self.ny, self.c = lo, x.shape[1], y.shape[1], len(x)
        self.min_count = max(2, int(min_count))
        self.local_fraction = float(local_fraction)
        mx = x[:, ux].mean(axis=1, keepdims=True) if ux.any() else 0.
        my = y[:, uy].mean(axis=1, keepdims=True) if uy.any() else 0.
        self.raw_x = self.array(np.where(ux, x, 0.))
        self.raw_y = self.array(np.where(uy, y, 0.))
        self.x = self.array(np.where(ux, x - mx, 0.))
        self.y = self.array(np.where(uy, y - my, 0.))
        self.use, self.ref_use = self.array(ux), self.array(uy)
        self.frames = self.array(lo + np.arange(self.n))
        ii = np.arange(self.n)
        self.next_use = self.array(np.r_[np.minimum.accumulate(np.where(ux, ii, self.n)[::-1])[::-1], self.n])
        self.prev_use = self.array(np.r_[-1, np.maximum.accumulate(np.where(ux, ii, -1))])
        valid = np.flatnonzero(uy)
        self.ref_span = ((int(valid[0]), int(valid[-1]) + 1)
                         if len(valid) and uy[valid[0]:valid[-1] + 1].all() else None)
        self._window_key, self._window_data, self._last_sides = None, None, {}
        # Scalar keys/results only: at most 64 KiB / 128 entries of host cache,
        # with no retained moment arrays or GPU tensors.
        self._best_cache = OrderedDict()
        self._best_cache_hits = 0
        self._best_cache_bytes = sys.getsizeof(self._best_cache)

    def array(self, value):
        if not self.cuda:
            return np.asarray(value)
        if isinstance(value, np.ndarray):
            if value.dtype.kind == 'f':
                value = value.astype(np.float32 if self.dtype == self.xp.float32 else np.float64)
            return self.xp.as_tensor(np.ascontiguousarray(value), device=self.device)
        value = self.xp.as_tensor(value, device=self.device)
        return value.to(self.dtype) if value.dtype.is_floating_point else value

    def numpy(self, value):
        return value.detach().cpu().numpy() if self.cuda else np.asarray(value)

    def searchsorted(self, sorted_values, values):
        """Insertion indices; MPS versions without searchsorted fall back to the host for this small scan."""
        if not self.cuda:
            return np.searchsorted(sorted_values, values)
        try:
            return self.xp.searchsorted(sorted_values, values)
        except (RuntimeError, NotImplementedError):
            return self.array(np.searchsorted(self.numpy(sorted_values), self.numpy(values)))

    def zeros(self, shape, dtype=None):
        if self.cuda:
            if dtype is None:
                dtype = self.dtype
            elif isinstance(dtype, str):
                dtype = getattr(self.xp, dtype)
            return self.xp.zeros(shape, dtype=dtype, device=self.device)
        return np.zeros(shape, dtype=dtype or 'float64')

    def prefix(self, value):
        if self.cuda:
            return self.xp.cat([self.zeros((*value.shape[:-1], 1), value.dtype),
                                value.cumsum(-1, dtype=value.dtype)], dim=-1)
        return np.concatenate([np.zeros((*value.shape[:-1], 1), value.dtype),
                               value.cumsum(-1, dtype=value.dtype)], axis=-1)

    def floor_zero(self, value):
        return value.clamp_min(0) if self.cuda else np.maximum(value, 0)

    def maximum(self, a, b):
        return self.xp.maximum(self.array(a), self.array(b))

    def minimum(self, a, b):
        return self.xp.minimum(self.array(a), self.array(b))

    def moments(self, shifts, extra=None):
        """Bound moment-construction temporaries independently of lag count."""
        chunk = max(1, (2 ** 22) // max((2 * self.c + 5) * self.n, 1))
        if len(shifts) <= chunk:
            return self._moments(shifts, extra)
        prefix = self.zeros((len(shifts), 2 * self.c + 5, self.n + 1))
        valid = self.zeros((len(shifts), self.n), 'bool')
        error = self.zeros((len(shifts), self.n))
        for start in range(0, len(shifts), chunk):
            stop = min(start + chunk, len(shifts))
            p, v, e = self._moments(shifts[start:stop], extra)
            prefix[start:stop], valid[start:stop], error[start:stop] = p, v, e
        return prefix, valid, error

    def _moments(self, shifts, extra=None):
        """Prefix [count, sx, xx, sy, yy, xy, raw SSE] and paired validity."""
        idx = self.frames[None, :] - shifts[:, None]
        safe = idx.clip(0, self.ny - 1)
        keep = self.use[None, :] & (idx >= 0) & (idx < self.ny) & self.ref_use[safe]
        if extra is not None:
            keep &= extra[None, :]
        y = self.y[:, safe].transpose(0, 1) if self.cuda else self.y[:, safe].transpose(1, 0, 2)
        raw_y = self.raw_y[:, safe].transpose(0, 1) if self.cuda else self.raw_y[:, safe].transpose(1, 0, 2)
        x = self.x[None, :, :]
        raw_error = ((self.raw_x[None, :, :] - raw_y) ** 2).sum(axis=1)
        values = [keep * 1.]
        values += [x[:, c, :] + self.zeros(keep.shape) for c in range(self.c)]
        values += [(x ** 2).sum(axis=1) + self.zeros(keep.shape)]
        values += [y[:, c, :] for c in range(self.c)]
        values += [(y ** 2).sum(axis=1), (x * y).sum(axis=1), raw_error]
        vals = self.xp.stack(values, dim=1) if self.cuda else np.stack(values, axis=1)
        vals = self.xp.where(keep[:, None, :], vals, 0.)
        return self.prefix(vals), keep, self.xp.where(keep, raw_error, 0.)

    def window(self, center, m):
        key = (center, m)
        if self._window_key != key:
            shifts = self.array(np.arange(center - m, center + m + 1))
            pre, valid, error = self.moments(shifts)
            self._window_key, self._window_data = key, (shifts, pre, valid, error)
        return self._window_data

    def finish(self, d):
        """Statistics on (..., moments, intervals); keep a separate interval axis."""
        n = d[..., 0, :]
        count = self.maximum(n, 1.)
        sx = d[..., 1:1 + self.c, :]
        sy = d[..., 2 + self.c:2 + 2 * self.c, :]
        ex = d[..., 1 + self.c, :] - (sx * sx).sum(axis=-2) / count
        ey = d[..., 2 + 2 * self.c, :] - (sy * sy).sum(axis=-2) / count
        cov = d[..., 3 + 2 * self.c, :] - (sx * sy).sum(axis=-2) / count
        den = self.xp.sqrt(self.floor_zero(ex) * self.floor_zero(ey))
        if self.cuda:
            rho = cov / den
        else:
            with np.errstate(invalid='ignore', divide='ignore'):
                rho = cov / den
        good = (n >= self.min_count) & (den > 0) & self.xp.isfinite(rho)
        return self.xp.where(good, rho.clip(-1., 1.), -float('inf')), d[..., -1, :], n

    def scores(self, shifts, a, b):
        ss = self.array(np.asarray(shifts, np.int64))
        aa, bb = np.broadcast_arrays(np.atleast_1d(a), np.atleast_1d(b))
        pre, _, _ = self.moments(ss)
        out = self.finish(pre[:, :, self.array(bb)] - pre[:, :, self.array(aa)])[0]
        value = self.numpy(out)
        return value[:, 0] if np.ndim(a) == np.ndim(b) == 0 else value

    def _remember_best(self, key, value):
        self._best_cache[key] = int(value)
        self._best_cache.move_to_end(key)
        def size():
            # Includes the dictionary/node storage and all scalar keys/values;
            # shared small integers are counted repeatedly, conservatively.
            return sys.getsizeof(self._best_cache) + sum(
                sys.getsizeof(k) + sum(sys.getsizeof(v) for v in k) + sys.getsizeof(value)
                for k, value in self._best_cache.items())
        self._best_cache_bytes = size()
        while self._best_cache and (len(self._best_cache) > self.BEST_CACHE_ENTRIES
                                   or self._best_cache_bytes > self.BEST_CACHE_BYTES):
            self._best_cache.popitem(last=False)
            self._best_cache_bytes = size()

    def _region(self, a, b):
        """A private sensor view with global reference coordinates/normalization.

        Read-only input arrays are shared: slicing y/ref_use or recomputing the
        channel means would change the search. frames stays global, while the
        next/previous sensor-use indices are rebased and clipped to this node.
        Mutable query state is private. Public split()/best() cache only on the
        parent with original (center, radius, start, stop) coordinates; a view
        must never insert its local interval keys into the parent's cache.
        """
        if a == 0 and b == self.n:
            return self
        view = object.__new__(type(self))
        view.__dict__ = self.__dict__.copy()
        view.lo, view.n = self.lo + a, b - a
        for name in ('x', 'raw_x'):
            setattr(view, name, getattr(self, name)[:, a:b])
        view.use, view.frames = self.use[a:b], self.frames[a:b]
        view.next_use = (self.next_use[a:b + 1] - a).clip(0, view.n)
        view.prev_use = (self.prev_use[a:b + 1] - a).clip(-1, view.n - 1)
        view._window_key, view._window_data, view._last_sides = None, None, {}
        view._best_cache = OrderedDict()
        view._best_cache_hits = 0
        view._best_cache_bytes = sys.getsizeof(view._best_cache)
        return view

    def best(self, center, m, a, b):
        key = (int(center), int(m), int(a), int(b))
        if key in self._best_cache:
            self._best_cache_hits += 1
            self._best_cache.move_to_end(key)
            return self._best_cache[key]
        node = self._region(a, b)
        try:
            shifts, pre, _, _ = node.window(center, m)
            rho = node.finish((pre[:, :, -1] - pre[:, :, 0])[:, :, None])[0][:, 0]
            result = int(shifts[int(rho.argmax())]) if bool(self.xp.isfinite(rho).any()) else int(center)
            self._remember_best(key, result)
            return result
        finally:
            node._window_key, node._window_data = None, None

    def side_ncc(self, a, b, shift):
        return self._last_sides[(a, b, shift)]

    def _contiguous(self, shifts, pre, s0, il, ir, a, b, cuts):
        ref_lo, ref_hi = self.ref_span
        sl, sr = shifts[il], shifts[ir]
        def limits(lag, start, stop):
            lo = self.maximum(start, ref_lo + self.maximum(s0, lag) - self.lo).clip(0, self.n)
            hi = self.minimum(stop, ref_hi + self.minimum(s0, lag) - self.lo).clip(0, self.n)
            return lo, self.maximum(hi, lo)
        la, lb = limits(sl, a, cuts)
        ra, rb = limits(sr, cuts, b)
        # Indexing a different row for every cut gives (cuts, moments).
        left = (pre[il, :, lb] - pre[il, :, la]).T
        right = (pre[ir, :, rb] - pre[ir, :, ra]).T
        lc, le, ln = self.finish(left)
        rc, re, rn = self.finish(right)
        error = pre[:, -1, lb] - pre[:, -1, la] + pre[:, -1, rb] - pre[:, -1, ra]
        first = self.minimum(self.next_use[la], self.next_use[ra]) + self.lo
        last = self.maximum(self.prev_use[lb], self.prev_use[rb]) + self.lo
        feasible = (first[None, :] - shifts[:, None] >= ref_lo) \
            & (last[None, :] - shifts[:, None] < ref_hi)
        null = self.xp.where(feasible, error, float('inf')).min(axis=0)
        if self.cuda:
            null = null.values
        return null, le + re, lc, rc, ln, rn

    def _gapped(self, shifts, pre, valid, error, i0, il, ir, a, b, cuts):
        """Same common samples as a full masked rescan, using sparse losses.

        For any side lag p its common mask is V[whole] & V[p]. Its moments are
        batched on V[whole]. A null lag starts on V[whole], then subtracts only
        the samples lost by that side; invalid-pair counts are corrected in the
        same way, so no null may discard additional samples.
        """
        nc, ns = len(cuts), len(shifts)
        whole = valid[i0]
        il_np, ir_np = self.numpy(il), self.numpy(ir)
        used = np.unique(np.r_[il_np, ir_np])
        lc, rc, le, re, ln, rn = (self.zeros((nc,)) for _ in range(6))
        side_rows = [np.searchsorted(used, side) for side in (il_np, ir_np)]
        per_lag = 8 * (2 * self.c + 5) * (self.n + 1) + 9 * self.n
        batch = max(1, self.GAPPED_SIDE_BYTES // max(per_lag, 1))
        for start in range(0, len(used), batch):
            stop = min(start + batch, len(used))
            side_pre, side_valid, side_error = self.moments(shifts[self.array(used[start:stop])], whole)
            del side_valid, side_error
            for rows, is_left, co, eo, no in ((side_rows[0], True, lc, le, ln),
                                             (side_rows[1], False, rc, re, rn)):
                choose = np.flatnonzero((rows >= start) & (rows < stop))
                if not len(choose):
                    continue
                jj, local = self.array(choose), self.array(rows[choose] - start)
                at = cuts[jj]
                d = ((side_pre[local, :, at] - side_pre[local, :, a]).T if is_left else
                     (side_pre[local, :, b] - side_pre[local, :, at]).T)
                co[jj], eo[jj], no[jj] = self.finish(d)
                del d
            del side_pre
        weighted = self.prefix(self.xp.where(whole[None, :], error, 0.))
        bad = self.prefix((whole[None, :] & ~valid).to(self.xp.int32) if self.cuda
                          else (whole[None, :] & ~valid).astype(np.int32))
        base_error = weighted[:, b:b + 1] - weighted[:, a:a + 1]
        base_bad = bad[:, b:b + 1] - bad[:, a:a + 1]
        null_error = base_error + self.zeros((ns, nc))
        null_bad = base_bad + self.zeros((ns, nc), 'int32')
        del weighted, bad
        for ip in used:
            missing = whole & ~valid[int(ip)]
            lost = (self.xp.nonzero(missing, as_tuple=True)[0] if self.cuda else np.flatnonzero(missing))
            if len(lost) == 0:
                continue
            weighted = self.prefix(error[:, lost])
            bad = self.prefix((~valid[:, lost]).to(self.xp.int32) if self.cuda
                              else (~valid[:, lost]).astype(np.int32))
            for side, is_left in ((il_np, True), (ir_np, False)):
                jj = self.array(np.flatnonzero(side == int(ip)))
                if len(jj) == 0:
                    continue
                at = self.searchsorted(lost, cuts[jj])
                if is_left:
                    null_error[:, jj] -= weighted[:, at]
                    null_bad[:, jj] -= bad[:, at]
                else:
                    null_error[:, jj] -= weighted[:, -1:] - weighted[:, at]
                    null_bad[:, jj] -= bad[:, -1:] - bad[:, at]
        null = self.xp.where(null_bad == 0, null_error, float('inf')).min(axis=0)
        if self.cuda:
            null = null.values
        return null, le + re, lc, rc, ln, rn

    def split(self, center, m, a, b, k, median_half=0):
        """Gains at the cuts ``k``, each side at its best lag; the chosen index follows
        sigproc.median_plateau_index() on the gain curve."""
        node = self._region(a, b)
        try:
            result, s0 = node._split_node(center, m, np.asarray(k, np.int64) - a, median_half)
            # s0 is the whole-node maximum NCC on each lag's own real pairs,
            # exactly the objective of an uncached best() for this key. It is
            # NOT the minimum-SSE null refit on a cut's common samples. Preserve
            # the same ascending-lag tie order and all-invalid centre fallback.
            self._remember_best((int(center), int(m), int(a), int(b)), s0)
            self._last_sides = {(x + a, y + a, lag): value
                                for (x, y, lag), value in node._last_sides.items()}
            return result
        finally:
            node._window_key, node._window_data = None, None

    def _split_node(self, center, m, k, median_half=0):
        a, b = 0, self.n
        shifts, pre, valid, error = self.window(center, m)
        cuts = self.array(k)
        left = self.finish(pre[:, :, cuts] - pre[:, :, a:a + 1])[0]
        right = self.finish(pre[:, :, b:b + 1] - pre[:, :, cuts])[0]
        il, ir = left.argmax(axis=0), right.argmax(axis=0)
        whole = self.finish((pre[:, :, b] - pre[:, :, a])[:, :, None])[0][:, 0]
        i0 = int(whole.argmax())
        s0 = int(shifts[i0]) if bool(self.xp.isfinite(whole[i0])) else int(center)
        del left, right
        if self.local_fraction > 0:
            # A cut is eligible only where both nominated side shifts have
            # enough common support in the window adjacent to it: a cut inside
            # a long sampling gap cannot locate the change.
            window = self.min_count
            need = max(2, int(np.ceil(self.local_fraction * window)))
            start = self.maximum(cuts - window, 0)
            stop = self.minimum(cuts + window, self.n)
            counts = pre[:, 0, :]
            near = (counts[il, cuts] - counts[il, start] >= need) \
                & (counts[ir, stop] - counts[ir, cuts] >= need)
        else:
            near = None
        if self.ref_span is not None:
            null, split, lc, rc, ln, rn = self._contiguous(shifts, pre, shifts[i0], il, ir, a, b, cuts)
        else:
            # The original moment window has served lag nomination. Release it
            # before building common-support moments in the shared GPU process.
            self._window_key, self._window_data = None, None
            del pre
            null, split, lc, rc, ln, rn = self._gapped(shifts, None, valid, error, i0, il, ir, a, b, cuts)
        good = self.xp.isfinite(whole[i0]) & self.xp.isfinite(lc) & self.xp.isfinite(rc) \
            & (ln >= self.min_count) & (rn >= self.min_count) & self.xp.isfinite(null) \
            & self.xp.isfinite(split) & (null > 0)
        if near is not None:
            good = good & near
        gain = self.xp.where(good, 1. - split / self.xp.where(good, null, 1.), -float('inf'))
        gain = self.numpy(gain)
        j = median_plateau_index(gain, median_half)
        s1, s2, cut = int(shifts[il[j]]), int(shifts[ir[j]]), int(k[j])
        self._last_sides = {(a, cut, s1): float(lc[j]), (cut, b, s2): float(rc[j])}
        return (gain, s1, s2, j), s0
