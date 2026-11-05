"""CPU, local CUDA and shared CUDA implementations of audit fitting objectives.

BreakpointCosts supplies real-pair NCC lag proposals and common-sample SSE split
checks. Coarse correction cells use their own real pairs with a minimum count;
fine cells use fixed common samples. CUDA kernels accumulate float64 moments.
Moment workspaces are batched, but breakpoint prefix storage still grows with
node length, lag count and channels. Residual-only and fixed-support NCC adapters
are legacy utilities; current segmentation uses breakpoint_costs().

An audit creates its workers inside runner.gpu_server(), so one spawned process
owns CUDA and workers submit batches. Direct fitting calls can use local CUDA.
Without CUDA, PyTorch or Triton, or with AUDIT_DEVICE=cpu, fitting uses NumPy.
"""

import importlib.util
import itertools
import os
import threading
import traceback

import numpy as np

# The shifts x frames of one chunk of the breakpoint search's residuals on the GPU (float64): bounds its GPU memory.
GPU_CHUNK_ELEMENTS = 2 ** 22
# The frames each GPU program of the cell kernel sums over.
CELL_BLOCK = 1024
# Bound temporary cell moments independently of recording length or grid width.
CELL_MOMENT_ELEMENTS = 2 ** 22
# The references and residual searches the server keeps per worker (the latest; a worker uses one at a time).
SERVER_KEEP = 2

_mode = None            # 'remote' (the server's GPU), 'local' (this process's GPU) or 'cpu'
_kernel = None
_client = None


def gpu_available():
    """Whether this process can use a GPU: PyTorch finds one and Triton is installed (initializes CUDA)."""
    if importlib.util.find_spec('torch') is None or importlib.util.find_spec('triton') is None:
        return False
    import torch
    return torch.cuda.is_available()


def mode():
    """Where the work runs, decided on first use (see the module docstring)."""
    global _mode
    if _mode is None:
        if os.environ.get('AUDIT_DEVICE', '').lower() == 'cpu':
            _mode = 'cpu'
        elif os.environ.get('AUDIT_GPU_SERVER'):
            _mode = 'remote'
        elif gpu_available():
            import torch
            torch.set_num_threads(1)
            _mode = 'local'
        else:
            _mode = 'cpu'
    return _mode


def device():
    """'cuda' or 'cpu'."""
    return 'cpu' if mode() == 'cpu' else 'cuda'


# --- the public calls: on this process's GPU, through the server, or with NumPy ---

def reference(omc_ch):
    """The dense reference (channels, samples; sigproc.dense_reference(), channel-major) where cell_nccs() reads
    it: on the GPU (or the server's), copied there once per correction."""
    if mode() == 'local':
        return _gpu(omc_ch)
    if mode() == 'remote':
        return _Remote(client().call('ref', omc_ch))
    return omc_ch


def cell_nccs(ref, t_seg, x, xx, rates_ppm, offsets_ms, tc, per_s):
    """Per cell (rates_ppm[k], offsets_ms[k]) the NCC of a segment's sensor side ``x`` (channels, frames; demeaned;
    ``xx`` its energy) against the reference ``ref`` (reference()) read by linear interpolation at the frames'
    times ``t_seg`` (s) less offset + rate (t - tc), on its grid of ``per_s`` samples per s, clamped to its ends.
    As x is demeaned, x . (y - mean y) = x . y, and |y - mean y|^2 = |y|^2 - |channel sums|^2 / frames."""
    if mode() == 'local':
        return _cell_nccs_cuda(ref, t_seg, x, xx, rates_ppm, offsets_ms, tc, per_s)
    if mode() == 'remote':
        return client().cells(ref.key, t_seg, x, xx, rates_ppm, offsets_ms, tc, per_s)
    return _cell_nccs_numpy(ref, t_seg, x, xx, rates_ppm, offsets_ms, tc, per_s)


def intersection_nccs(ref, t_seg, x, rates, offsets, tc, per_s, ref_use, fps, min_count=2):
    """Coarse proposals only: every candidate uses its own real reference pairs."""
    from . import correction_costs as costs
    if mode() == 'remote':
        return client().call('intersection_cells', ref.key, t_seg, x, rates, offsets, tc,
                             per_s, ref_use, fps, min_count)
    fn = costs.cuda_scores if mode() == 'local' else costs.numpy_scores
    return fn(ref, t_seg, x, None, rates, offsets, tc, per_s,
              min_count=min_count, ref_use=ref_use, ref_fps=fps)


def residual_costs(ins_ch, omc_ch, lo, data):
    """Legacy residual-only GPU adapter with split()/best(); see GpuCosts.

    Current breakpoint estimation uses breakpoint_costs(), including independent
    reference validity. The CPU compatibility adapter is fitting.CumulativeCosts.
    """
    if mode() == 'cpu':
        raise RuntimeError('residual_costs() runs on the GPU; on the CPU use fitting.CumulativeCosts')
    if mode() == 'remote':
        return _RemoteCosts(client().call('costs', ins_ch, omc_ch, lo, data))
    return GpuCosts(ins_ch, omc_ch, lo, data)


def correlation_costs(ins_ch, omc_ch, lo, data):
    """Legacy fixed-support NCC coarse-lag selection on the shared GPU."""
    from .ncc_costs import GpuNccCosts
    if mode() == 'remote':
        return _RemoteCosts(client().call('ncc_best_costs', ins_ch, omc_ch, lo, data))
    if mode() == 'cpu':
        raise RuntimeError('Use NumpyNccCosts on the CPU')
    return GpuNccCosts(ins_ch, omc_ch, lo, data)


def correlation_for_residual(residual):
    """Reuse the existing GPU input tensors; no second host transfer of the same pair."""
    from .ncc_costs import GpuNccCosts
    if isinstance(residual, _RemoteCosts):
        return _RemoteNccBest(residual.key)
    return GpuNccCosts.from_residual(residual)


def breakpoint_costs(ins_ch, omc_ch, lo, data, ref_use, min_count):
    """Real-pair proposals and common-sample SSE checks, on CPU or the one shared GPU."""
    from .breakpoint_costs import BreakpointCosts
    args = (ins_ch, omc_ch, lo, data, ref_use, min_count)
    if mode() == 'remote':
        return _RemoteBreakpointCosts(client().call('breakpoint_costs', *args))
    return BreakpointCosts(*args, cuda=mode() == 'local')


# --- NumPy ---

def _cell_nccs_numpy(ref, t_seg, x, xx, rates_ppm, offsets_ms, tc, per_s):
    # One cell at a time: the arrays stay in cache, which matters with a process per core. The dense grid is
    # even: each sample's point and fraction directly (np.interp's search is slower).
    last = ref.shape[1] - 1
    m = x.shape[1]
    y = np.empty_like(x)
    out = np.empty(len(rates_ppm))
    for p, (rate, off) in enumerate(zip(rates_ppm, offsets_ms)):
        pos = np.clip((t_seg - off / 1000 - rate * 1e-6 * (t_seg - tc)) * per_s, 0, last)
        i = np.minimum(pos.astype(np.intp), last - 1)
        f = pos - i
        for k in range(len(y)):
            lo = ref[k, i]
            y[k] = lo + f * (ref[k, i + 1] - lo)
        y -= y[:, :1]  # anchor before moments: large channel DC must not erase variance
        ys = y.sum(axis=1)
        out[p] = np.vdot(x, y) / np.sqrt(xx * (np.vdot(y, y) - np.vdot(ys, ys) / m))
    return out


# --- the GPU (in the process holding it) ---

def _gpu(v):
    """An array on the GPU (float64 where it is floating point); a tensor already there as it is."""
    import torch
    if isinstance(v, torch.Tensor):
        return v
    v = np.ascontiguousarray(v)
    return torch.as_tensor(v.astype(np.float64) if v.dtype.kind == 'f' else v, device='cuda')


def _cell_kernel():
    """The Triton kernel of cell_nccs(), compiled on first use: program (cell p, block b) writes the sums over its
    frames of x . y, y . y and, per channel, y."""
    global _kernel
    if _kernel is None:
        import triton
        import triton.language as tl

        # tc and per_s float64: Triton binds a Python float as float32 unless told otherwise (7 digits: t - tc and
        # the position on the dense grid would lose the sub-sample fraction)
        @triton.jit(do_not_specialize=['m', 'L', 'nblk', 'last'])
        def cells(t_ptr, x_ptr, ref_ptr, rate_ptr, off_ptr, part_ptr, m, L, nblk, tc: tl.float64, per_s: tl.float64,
                  last, C: tl.constexpr, BLOCK: tl.constexpr):
            p = tl.program_id(0)
            b = tl.program_id(1)
            j = b * BLOCK + tl.arange(0, BLOCK)
            mask = j < m
            t = tl.load(t_ptr + j, mask=mask, other=0.0)
            pos = (t - tl.load(off_ptr + p) / 1000.0 - tl.load(rate_ptr + p) * 1e-6 * (t - tc)) * per_s
            pos = tl.minimum(tl.maximum(pos, 0.0), last)
            i = tl.minimum(pos.to(tl.int64), last - 1)
            f = pos - i.to(tl.float64)
            t0 = tl.load(t_ptr)
            pos0 = (t0 - tl.load(off_ptr + p) / 1000.0 - tl.load(rate_ptr + p) * 1e-6 * (t0 - tc)) * per_s
            pos0 = tl.minimum(tl.maximum(pos0, 0.0), last)
            i0 = tl.minimum(pos0.to(tl.int64), last - 1)
            f0 = pos0 - i0.to(tl.float64)
            sxy = tl.zeros([BLOCK], dtype=tl.float64)
            syy = tl.zeros([BLOCK], dtype=tl.float64)
            out = part_ptr + (p * nblk + b) * (2 + C)
            for c in tl.static_range(C):
                lo = tl.load(ref_ptr + c * L + i, mask=mask, other=0.0)
                hi = tl.load(ref_ptr + c * L + i + 1, mask=mask, other=0.0)
                a0 = tl.load(ref_ptr + c * L + i0)
                b0 = tl.load(ref_ptr + c * L + i0 + 1)
                anchor = a0 + f0 * (b0 - a0)
                y = tl.where(mask, lo + f * (hi - lo) - anchor, 0.0)
                sxy += tl.load(x_ptr + c * m + j, mask=mask, other=0.0) * y
                syy += y * y
                tl.store(out + 2 + c, tl.sum(y, axis=0))
            tl.store(out, tl.sum(sxy, axis=0))
            tl.store(out + 1, tl.sum(syy, axis=0))

        _kernel = cells
    return _kernel


def _cell_nccs_cuda(ref, t_seg, x, xx, rates_ppm, offsets_ms, tc, per_s):
    import torch
    c, m = x.shape
    L = ref.shape[1]
    rates, offs = _gpu(rates_ppm), _gpu(offsets_ms)
    nblk = -(-m // CELL_BLOCK)
    batch = max(1, CELL_MOMENT_ELEMENTS // max(nblk * (2 + c), 1))
    if len(rates) > batch:
        return np.concatenate([_cell_nccs_cuda(ref, t_seg, x, xx, rates[a:a + batch],
            offs[a:a + batch], tc, per_s) for a in range(0, len(rates), batch)])
    part = torch.empty((len(rates), nblk, 2 + c), dtype=torch.float64, device='cuda')
    _cell_kernel()[(len(rates), nblk)](_gpu(t_seg), _gpu(x), ref, rates, offs, part, m, L, nblk, float(tc),
                                       float(per_s), L - 1, C=c, BLOCK=CELL_BLOCK, enable_fp_fusion=False)
    s = part.sum(dim=1)
    return (s[:, 0] / torch.sqrt(xx * (s[:, 1] - (s[:, 2:] ** 2).sum(dim=1) / m))).cpu().numpy()


class GpuCosts:
    """Legacy residual-only GPU costs for compatibility callers: ``ins_ch`` (channels,
    L frames from ``lo``) against ``omc_ch`` (channels, n frames) at frame - s for whole-frame shifts s (clamped to
    the ends), the per-frame squared residual summed over the channels and weighted by ``data`` (bool per frame or
    None), its sums over a segment's frames taken chunk by chunk of shifts; only the results leave the GPU."""

    def __init__(self, ins_ch, omc_ch, lo, data):
        import torch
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
        shifts = self.torch.arange(center - m, center + m + 1, device='cuda')
        step = max(1, GPU_CHUNK_ELEMENTS // max(width, 1))
        return [shifts[i:i + step] for i in range(0, len(shifts), step)]

    def split(self, center, m, a, b, k):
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
        j = int(np.argmax(gain))
        return gain, int(s_b[j]), int(s_a[j]), j

    def best(self, center, m, a, b):
        """As fitting.CumulativeCosts.best()."""
        best, s_best = None, None
        for shifts in self._chunks(center, m, b - a):
            v, i = self._cumulative(shifts, a, b)[:, -1].min(dim=0)
            if best is None or v < best:
                best, s_best = v, shifts[i]
        return int(s_best)


# --- the server and its client ---

class _Remote:
    """A reference held by the server."""

    def __init__(self, key):
        self.key = key


class _RemoteCosts:
    """GpuCosts held by the server."""

    def __init__(self, key):
        self.key = key

    def split(self, center, m, a, b, k):
        return client().call('split', self.key, center, m, a, b, np.asarray(k))

    def best(self, center, m, a, b):
        return client().call('best', self.key, center, m, a, b)


class _RemoteBreakpointCosts(_RemoteCosts):
    """Common-sample breakpoint context on the shared server."""

    def side_ncc(self, a, b, shift):
        return client().call('breakpoint_side_ncc', self.key, a, b, shift)

    def scores(self, shifts, a, b):
        return client().call('breakpoint_scores', self.key, np.asarray(shifts), a, b)


class _RemoteNccBest:
    """Lazy NCC attachment: candidate searches and refits reuse the server's input tensors."""

    def __init__(self, key):
        self.key = key

    def split(self, residual, center, m, a, b, k):
        return client().call('ncc_split_on_residual', self.key, center, m, a, b, np.asarray(k))

    def best(self, center, m, a, b):
        return client().call('ncc_best_on_residual', self.key, center, m, a, b)


class _Client:
    """A worker's connection to the server. A segment's frames and sensor side go once: while cell_nccs() is
    called with the same arrays (the same objects, held here), the server uses its copies."""

    def __init__(self, address, authkey):
        from multiprocessing.connection import Client
        self.conn = Client(address, family='AF_UNIX', authkey=authkey)
        self.last = None

    def call(self, *msg):
        try:
            self.conn.send(msg)
            ok, out = self.conn.recv()
        except (EOFError, OSError) as e:
            raise RuntimeError('GPU server died (rerun with AUDIT_DEVICE=cpu to go without it)') from e
        if not ok:
            raise RuntimeError(f'GPU server:\n{out}')
        return out

    def cells(self, key, t_seg, x, xx, rates_ppm, offsets_ms, tc, per_s):
        same = self.last is not None and self.last[0] is t_seg and self.last[1] is x
        self.last = (t_seg, x)
        return self.call('cells', key, None if same else (t_seg, x), xx, np.asarray(rates_ppm, np.float64),
                         np.asarray(offsets_ms, np.float64), tc, per_s)


def client():
    global _client
    if _client is None:
        _client = _Client(os.environ['AUDIT_GPU_SERVER'], bytes.fromhex(os.environ['AUDIT_GPU_KEY']))
    return _client


def serve(address, authkey, ready):
    """The GPU server (runner.gpu_server()): sends ``ready`` whether it has a GPU; with one, serves the workers
    connecting to ``address`` (a Unix socket), a thread per worker, one request at a time on the GPU."""
    if not gpu_available():
        ready.send(False)
        return
    import torch
    from multiprocessing.connection import Listener
    torch.set_num_threads(1)
    global _mode
    _mode = 'local'
    listener = Listener(address, family='AF_UNIX', authkey=authkey)
    ready.send(True)
    lock, keys = threading.Lock(), itertools.count()

    def handle(conn):
        held, segment = {}, None
        while True:
            try:
                msg = conn.recv()
            except (EOFError, OSError):
                return
            op, args = msg[0], msg[1:]
            try:
                with lock:
                    if op == 'ref':
                        out = next(keys)
                        held[out] = _gpu(args[0])
                    elif op == 'costs':
                        out = next(keys)
                        held[out] = GpuCosts(*args)
                    elif op == 'ncc_best_costs':
                        from .ncc_costs import GpuNccCosts
                        out = next(keys)
                        held[out] = GpuNccCosts(*args)
                    elif op == 'breakpoint_costs':
                        from .breakpoint_costs import BreakpointCosts
                        out = next(keys)
                        held[out] = BreakpointCosts(*args, cuda=True)
                    elif op == 'breakpoint_side_ncc':
                        out = held[args[0]].side_ncc(*args[1:])
                    elif op == 'breakpoint_scores':
                        out = held[args[0]].scores(*args[1:])
                    elif op in ('ncc_best_on_residual', 'ncc_split_on_residual'):
                        from .ncc_costs import GpuNccCosts
                        residual = held[args[0]]
                        if not hasattr(residual, '_ncc_best'):
                            residual._ncc_best = GpuNccCosts.from_residual(residual)
                        if op == 'ncc_split_on_residual':
                            out = residual._ncc_best.split(residual, *args[1:])
                        else:
                            out = residual._ncc_best.best(*args[1:])
                    elif op == 'intersection_cells':
                        from .correction_costs import cuda_scores
                        key, times, x, rates, offsets, tc, per_s, valid, fps, min_count = args
                        out = cuda_scores(held[key], _gpu(times), _gpu(x), None, rates, offsets,
                                          tc, per_s, min_count=min_count, ref_use=_gpu(valid), ref_fps=fps)
                    elif op == 'cells':
                        key, arrays, *rest = args
                        if arrays is not None:
                            segment = tuple(_gpu(v) for v in arrays)
                        out = _cell_nccs_cuda(held[key], segment[0], segment[1], *rest)
                    elif op == 'split':
                        out = held[args[0]].split(*args[1:])
                    elif op == 'best':
                        out = held[args[0]].best(*args[1:])
                    else:
                        raise ValueError(f'unknown request {op!r}')
                    for old in sorted(held)[:-SERVER_KEEP]:
                        del held[old]
                conn.send((True, out))
            except Exception:                                           # the worker raises it
                conn.send((False, traceback.format_exc()))

    while True:
        threading.Thread(target=handle, args=(listener.accept(),), daemon=True).start()
