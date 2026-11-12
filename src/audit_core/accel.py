"""CPU, local CUDA and shared CUDA implementations of audit fitting objectives.

BreakpointCosts supplies real-pair NCC lag proposals and common-sample SSE split
checks. Coarse correction cells use their own real pairs with a minimum count;
fine cells use fixed common samples. CUDA kernels accumulate float64 moments.
Moment workspaces are batched, but breakpoint prefix storage still grows with
node length, lag count and channels. Residual-only and fixed-support NCC adapters
are auxiliary utilities; segmentation uses breakpoint_costs().

An audit creates its workers inside runner.gpu_server(), so one spawned process
owns CUDA and workers submit batches. Direct fitting calls can use local CUDA.
Without CUDA, PyTorch or Triton, or with AUDIT_DEVICE=cpu, fitting uses NumPy.
"""

from dataclasses import replace
import importlib.util
import itertools
import os
import threading
import traceback

import numpy as np

from .legacy_costs import GpuCosts
from .reference import CubicReference, cuda_ops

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
_cell_reduce = None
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
        from .device import requested
        if requested() == 'cpu':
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

def reference(cubic):
    """Transfer native cubic coefficients once per correction, retaining run validity."""
    if not isinstance(cubic, CubicReference):
        raise TypeError('reference() requires a CubicReference')
    if mode() == 'local':
        return _gpu_reference(cubic)
    if mode() == 'remote':
        return _Remote(client().call('ref', cubic))
    return cubic


def cell_nccs(ref, t_seg, x, xx, rates_ppm, offsets_ms, tc):
    """Fixed-support NCC cells, evaluating the report's native cubic polynomials.

    x is channel-major and demeaned. Unsupported queries yield undefined NCC;
    neither endpoint copies nor gap placeholders enter a score.
    """
    if mode() == 'local':
        return _cell_nccs_cuda(ref, t_seg, x, xx, rates_ppm, offsets_ms, tc)
    if mode() == 'remote':
        return client().cells(ref.key, t_seg, x, xx, rates_ppm, offsets_ms, tc)
    return _cell_nccs_numpy(ref, t_seg, x, xx, rates_ppm, offsets_ms, tc)


def intersection_nccs(ref, t_seg, x, rates, offsets, tc, ref_use=None, min_count=2):
    """Coarse proposals only: each candidate retains its eligible real pairs."""
    from . import correction_costs as costs
    if mode() == 'remote':
        return client().call('intersection_cells', ref.key, t_seg, x, rates, offsets, tc,
                             ref_use, min_count)
    fn = costs.cuda_scores if mode() == 'local' else costs.numpy_scores
    return fn(ref, t_seg, x, None, rates, offsets, tc,
              min_count=min_count, ref_use=ref_use)


def residual_costs(ins_ch, omc_ch, lo, data):
    """Residual-only GPU adapter with split()/best(); see GpuCosts.

    Current breakpoint estimation uses breakpoint_costs(), including independent
    reference validity. The CPU adapter is fitting.CumulativeCosts.
    """
    if mode() == 'cpu':
        raise RuntimeError('residual_costs() runs on the GPU; on the CPU use fitting.CumulativeCosts')
    if mode() == 'remote':
        return _RemoteCosts(client().call('costs', ins_ch, omc_ch, lo, data))
    return GpuCosts(ins_ch, omc_ch, lo, data)


def correlation_costs(ins_ch, omc_ch, lo, data):
    """Fixed-support NCC coarse-lag selection on the shared GPU."""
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

def _cell_nccs_numpy(ref, t_seg, x, xx, rates_ppm, offsets_ms, tc):
    # Keep each cell's working arrays in cache, independently of grid width.
    m = x.shape[1]
    out = np.full(len(rates_ppm), np.nan)
    if m < 2 or xx <= 0 or not len(ref.valid) or not len(rates_ppm):
        return out
    evaluate = ref.numpy_evaluator()
    for p, (rate, off) in enumerate(zip(rates_ppm, offsets_ms)):
        q = t_seg - off / 1000 - rate * 1e-6 * (t_seg - tc)
        y = evaluate(q).reshape(m, -1).T
        if not np.isfinite(y).all():
            continue
        y = y - y[:, :1]  # anchor before moments, protecting small variance at large DC
        ys = y.sum(axis=1)
        den = xx * (np.vdot(y, y) - np.vdot(ys, ys) / m)
        if den > 0:
            out[p] = np.vdot(x, y) / np.sqrt(den)
    return out


# --- the GPU (in the process holding it) ---

def _gpu(v):
    """An array on the GPU (float64 where it is floating point); a tensor already there as it is."""
    import torch
    if isinstance(v, torch.Tensor):
        return v
    v = np.ascontiguousarray(v)
    return torch.as_tensor(v.astype(np.float64) if v.dtype.kind == 'f' else v, device='cuda')


def _gpu_reference(ref):
    return replace(ref, coefficients=_gpu(ref.coefficients), valid=_gpu(ref.valid), knots=_gpu(ref.knots))


def _cell_kernel():
    """Float64 anchored cubic moments, one program per candidate/sample block."""
    global _kernel
    if _kernel is None:
        import triton
        import triton.language as tl
        coordinates, value = cuda_ops()

        @triton.jit(do_not_specialize=['m', 'L', 'nblk'])
        def cells(t_ptr, x_ptr, ref_ptr, valid_ptr, knot_ptr, rate_ptr, off_ptr, part_ptr, m, L, nblk,
                  tc: tl.float64, fps: tl.float64, end: tl.float64, C: tl.constexpr, BLOCK: tl.constexpr):
            p, b = tl.program_id(0), tl.program_id(1)
            j = b * BLOCK + tl.arange(0, BLOCK)
            mask = j < m
            t = tl.load(t_ptr + j, mask=mask, other=0.)
            q = t - tl.load(off_ptr + p) / 1000. - tl.load(rate_ptr + p) * 1e-6 * (t - tc)
            i, dt, supported = coordinates(q, valid_ptr, knot_ptr, L, fps, end)
            t0 = tl.load(t_ptr)
            q0 = t0 - tl.load(off_ptr + p) / 1000. - tl.load(rate_ptr + p) * 1e-6 * (t0 - tc)
            i0, dt0, supported0 = coordinates(q0, valid_ptr, knot_ptr, L, fps, end)
            sxy, syy = tl.zeros([BLOCK], tl.float64), tl.zeros([BLOCK], tl.float64)
            out = part_ptr + (p * nblk + b) * (2 + C)
            for c in tl.static_range(C):
                anchor = value(ref_ptr, c, i0, dt0, L)
                y = tl.where(mask, tl.where(supported & supported0,
                    value(ref_ptr, c, i, dt, L) - anchor, float('nan')), 0.)
                sxy += tl.load(x_ptr + c * m + j, mask=mask, other=0.) * y
                syy += y * y
                tl.store(out + 2 + c, tl.sum(y, 0))
            tl.store(out, tl.sum(sxy, 0))
            tl.store(out + 1, tl.sum(syy, 0))
        _kernel = cells
    return _kernel


def _cell_nccs_cuda(ref, t_seg, x, xx, rates_ppm, offsets_ms, tc):
    import torch
    import triton
    c, m = x.shape
    L = len(ref.valid)
    if m < 2 or xx <= 0 or L == 0 or not len(rates_ppm):
        return np.full(len(rates_ppm), np.nan)
    rates, offs = _gpu(rates_ppm), _gpu(offsets_ms)
    nblk = -(-m // CELL_BLOCK)
    batch = max(1, CELL_MOMENT_ELEMENTS // max(nblk * (2 + c), 1))
    if len(rates) > batch:
        return np.concatenate([_cell_nccs_cuda(ref, t_seg, x, xx, rates[a:a + batch],
            offs[a:a + batch], tc) for a in range(0, len(rates), batch)])
    part = torch.empty((len(rates), nblk, 2 + c), dtype=torch.float64, device='cuda')
    _cell_kernel()[(len(rates), nblk)](_gpu(t_seg), _gpu(x), ref.coefficients, ref.valid, ref.knots,
        rates, offs, part, m, L, nblk, float(tc), ref.fps,
        ref.end_s, C=c, BLOCK=CELL_BLOCK, enable_fp_fusion=False)
    out = torch.empty(len(rates), dtype=torch.float64, device='cuda')
    _cell_reduce_kernel()[(len(rates),)](part, out, nblk, m, float(xx), C=c,
        BLOCK=triton.next_power_of_2(nblk), enable_fp_fusion=False)
    return out.cpu().numpy()


def _cell_reduce_kernel():
    """Reduce anchored moments and normalize NCC in one launch per batch."""
    global _cell_reduce
    if _cell_reduce is None:
        import triton
        import triton.language as tl

        @triton.jit(do_not_specialize=['NB', 'M'])
        def finish(P, O, NB, M, xx: tl.float64, C: tl.constexpr, BLOCK: tl.constexpr):
            p = tl.program_id(0)
            j = tl.arange(0, BLOCK)
            base = P + (p * NB + j) * (2 + C)
            xy = tl.sum(tl.load(base, j < NB, other=0.), 0)
            yy = tl.sum(tl.load(base + 1, j < NB, other=0.), 0)
            means = tl.full((), 0., tl.float64)
            for c in tl.static_range(C):
                total = tl.sum(tl.load(base + 2 + c, j < NB, other=0.), 0)
                means += total * total
            den = xx * (yy - means / M)
            score = xy / tl.sqrt(tl.maximum(den, 0.))
            tl.store(O + p, tl.where(den > 0., score, float('nan')))
        _cell_reduce = finish
    return _cell_reduce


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
        self.identity = (os.getpid(), address, authkey)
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

    def cells(self, key, t_seg, x, xx, rates_ppm, offsets_ms, tc):
        same = self.last is not None and self.last[0] is t_seg and self.last[1] is x
        self.last = (t_seg, x)
        return self.call('cells', key, None if same else (t_seg, x), xx, np.asarray(rates_ppm, np.float64),
                         np.asarray(offsets_ms, np.float64), tc)


def client():
    global _client
    address, authkey = os.environ['AUDIT_GPU_SERVER'], bytes.fromhex(os.environ['AUDIT_GPU_KEY'])
    if _client is None or _client.identity != (os.getpid(), address, authkey):
        if _client is not None:
            _client.conn.close()
        _client = _Client(address, authkey)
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
                        held[out] = _gpu_reference(args[0])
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
                        key, times, x, rates, offsets, tc, valid, min_count = args
                        out = cuda_scores(held[key], _gpu(times), _gpu(x), None, rates, offsets,
                                          tc, min_count=min_count,
                                          ref_use=None if valid is None else _gpu(valid))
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
