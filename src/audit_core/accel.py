"""CPU, local CUDA, shared CUDA and Apple MPS implementations of audit fitting objectives.

BreakpointCosts supplies real-pair NCC lag proposals and common-sample SSE split
checks. Coarse correction cells use their own real pairs with a minimum count;
fine cells use fixed common samples. CUDA kernels accumulate float64 moments.
MPS has no float64, so its kernels run in float32; the cell batches are fused
with torch.compile when MPS Inductor supports them. Moment workspaces are batched,
but breakpoint prefix storage still grows with node length, lag count and channels.
Residual-only and fixed-support NCC adapters are auxiliary utilities; segmentation
uses breakpoint_costs().

An audit creates its workers inside runner.gpu_server(), so one spawned process
owns the accelerator and workers submit batches. Direct fitting calls can use
the local accelerator. Without CUDA, MPS, PyTorch or Triton, or with
AUDIT_DEVICE=cpu, fitting uses NumPy.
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
# MPS has unified memory; larger candidate batches amortize kernel launch and host-sync latency.
MPS_MOMENT_ELEMENTS = 2 ** 29
# The references and residual searches the server keeps per worker (the latest; a worker uses one at a time).
SERVER_KEEP = 2

_mode = None            # 'remote' (the server's GPU), 'local' (this process's GPU) or 'cpu'
_accelerator = None     # 'cuda', 'mps' or '' (not available)
_accelerator_choice = None
_kernel = None
_cell_reduce = None
_client = None


def accelerator():
    """The usable GPU backend: 'cuda' (PyTorch CUDA with Triton), 'mps' (Apple GPU) or None.

    Initializes CUDA when checking it. MPS needs no Triton: its kernels are ordinary PyTorch ops."""
    global _accelerator, _accelerator_choice
    from .device import requested
    choice = requested()
    if _accelerator is None or _accelerator_choice != choice:
        _accelerator_choice = choice
        if choice == 'cpu' or importlib.util.find_spec('torch') is None:
            _accelerator = ''
        else:
            import torch
            cuda = (choice in ('auto', 'cuda') and importlib.util.find_spec('triton') is not None
                    and torch.cuda.is_available())
            mps = (choice in ('auto', 'mps') and torch.backends.mps.is_available())
            _accelerator = 'cuda' if cuda else ('mps' if mps else '')
    return _accelerator or None


def cuda_available():
    """Whether this process can use CUDA with Triton."""
    return accelerator() == 'cuda'


def gpu_available():
    """Whether this process can use a GPU (CUDA with Triton, or MPS)."""
    return accelerator() is not None


def mode():
    """Where the work runs, decided on first use (see the module docstring)."""
    global _mode
    if _mode is None:
        from .device import requested
        if requested() == 'cpu':
            _mode = 'cpu'
        elif os.environ.get('AUDIT_GPU_SERVER'):
            _mode = 'remote'
        elif accelerator() is not None:
            import torch
            torch.set_num_threads(1)
            _mode = 'local'
        else:
            _mode = 'cpu'
    return _mode


def device():
    """'cuda', 'mps', or 'cpu'."""
    return 'cpu' if mode() == 'cpu' else (accelerator() or 'cpu')


def torch_device():
    """The PyTorch device of the accelerated backend ('cuda' or 'mps')."""
    return 'cuda' if accelerator() == 'cuda' else 'mps'


def torch_dtype():
    """The kernel dtype: float64 on CUDA; MPS has no float64, so float32 there."""
    import torch
    return torch.float64 if accelerator() == 'cuda' else torch.float32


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
        if accelerator() == 'cuda':
            return _cell_nccs_cuda(ref, t_seg, x, xx, rates_ppm, offsets_ms, tc)
        return _cell_nccs_mps(ref, t_seg, x, xx, rates_ppm, offsets_ms, tc)
    if mode() == 'remote':
        return client().cells(ref.key, t_seg, x, xx, rates_ppm, offsets_ms, tc)
    return _cell_nccs_numpy(ref, t_seg, x, xx, rates_ppm, offsets_ms, tc)


def intersection_nccs(ref, t_seg, x, rates, offsets, tc, ref_use=None, min_count=2):
    """Coarse proposals only: each candidate retains its eligible real pairs."""
    from . import correction_costs as costs
    if mode() == 'remote':
        return client().call('intersection_cells', ref.key, t_seg, x, rates, offsets, tc,
                             ref_use, min_count)
    if mode() == 'local':
        fn = costs.cuda_scores if accelerator() == 'cuda' else costs.mps_scores
    else:
        fn = costs.numpy_scores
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


def breakpoint_costs(ins_ch, omc_ch, lo, data, ref_use, min_count, local_fraction=0.):
    """Real-pair proposals and common-sample SSE checks, on CPU or the one shared GPU.
    ``local_fraction`` gates each cut by the common support beside it; 0 disables the gate."""
    from .breakpoint_costs import BreakpointCosts
    args = (ins_ch, omc_ch, lo, data, ref_use, min_count, local_fraction)
    if mode() == 'remote':
        return _RemoteBreakpointCosts(client().call('breakpoint_costs', *args))
    return BreakpointCosts(*args, device=torch_device() if mode() == 'local' else None)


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
    """An array on the GPU (float64 on CUDA, float32 on MPS where it is floating point); a tensor already
    there as it is."""
    import torch
    if isinstance(v, torch.Tensor):
        return v
    v = np.ascontiguousarray(v)
    if v.dtype.kind == 'f':
        v = v.astype(np.float64 if accelerator() == 'cuda' else np.float32)
    return torch.as_tensor(v, device=torch_device())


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


# --- Apple GPU (MPS): the same anchored moments as float32 PyTorch ops ---

def _mps_coordinates(q, valid, knots, fps, origin, end, *, tc=0.0, snap_roundoff=False):
    """CubicReference.coordinates() of a query tensor: native interval, local seconds and support."""
    import torch
    n = valid.shape[0]
    finite = torch.isfinite(q)
    start = knots[0]
    end_knot = knots[-1]
    pos = ((torch.where(finite, q, start) - start) * fps).clamp(0, n - 1)
    i = torch.floor(pos).to(torch.int64)
    i = torch.where((i > 0) & (q < knots[i]), i - 1, i)
    right = (i + 1).clamp(max=n - 1)
    i = torch.where((i < n - 1) & (q >= knots[right]), right, i)
    left = knots[i]
    v0 = valid[i]
    v1 = valid[(i + 1).clamp(max=n - 1)]
    good = finite & (q >= start) & (q <= end_knot) & v0 & ((q == left) | ((i < n - 1) & v1))
    dt = q - left
    if snap_roundoff and n > 1:
        # box_support() guards boundaries with float64 eps; float32 queries can land 1-2 ULPs outside a valid run.
        tol = 8.0 * 1.1920929e-7 * (torch.where(finite, q.abs(), 0.0) + abs(float(tc)) + 1.0)
        prev_i = (i - 1).clamp(min=0)
        next_i = (i + 1).clamp(max=n - 1)
        next2_i = (i + 2).clamp(max=n - 1)
        at_run_end = finite & (~good) & v0 & (i > 0) & valid[prev_i] & (q >= left) & (q - left <= tol)
        at_run_start = (finite & (~good) & (~v0) & (i < n - 1) & valid[next_i] & valid[next2_i]
                        & (knots[next_i] >= q) & (knots[next_i] - q <= tol))
        at_rec_start = finite & (~good) & (i == 0) & valid[0] & valid[1] & (q < start) & (start - q <= tol)
        i = torch.where(at_run_end, prev_i, torch.where(at_run_start, next_i, i))
        dt = torch.where(at_run_end, 1.0 / fps, torch.where(at_run_start | at_rec_start, 0.0, dt))
        good = good | at_run_end | at_run_start | at_rec_start
    return i, torch.where(good, dt, 0.), good


def _mps_value(coefficients, channel, i, dt, n):
    """The stored native cubic polynomial of one channel at interval i, offset dt."""
    base = coefficients[channel]
    a, b, c, d = base[0][i], base[1][i], base[2][i], base[3][i]
    return ((a * dt + b) * dt + c) * dt + d


def _mps_values(coefficients, i, dt):
    """All channels' native cubic values at once: (channels, ...) from indices and offsets (...)."""
    a, b, c, d = (coefficients[:, degree][:, i] for degree in range(4))
    return ((a * dt + b) * dt + c) * dt + d


def _mps_cell_batch(t, r, o, X, coefficients, valid, knots, tc, fps, origin, end):
    """One candidate batch's fixed-support moments; compiled as one MPS graph and also its eager fallback."""
    import torch
    q = t[None, :] - o[:, None] / 1000. - r[:, None] * 1e-6 * (t[None, :] - tc)
    i, dt, supported = _mps_coordinates(q, valid, knots, fps, origin, end, tc=tc, snap_roundoff=True)
    q0 = t[0] - o / 1000. - r * 1e-6 * (t[0] - tc)
    i0, dt0, supported0 = _mps_coordinates(q0, valid, knots, fps, origin, end, tc=tc, snap_roundoff=True)
    good = supported & supported0[:, None]
    anchor = _mps_values(coefficients, i0, dt0)
    y = _mps_values(coefficients, i, dt) - anchor[:, :, None]
    y = torch.where(good[None, :, :], y, 0.)
    return (X[:, None, :] * y).sum(-1).sum(0), (y * y).sum(-1).sum(0), y.sum(-1), good.all(dim=-1)


_mps_cell_impl = None


def _mps_cell(t, r, o, X, coefficients, valid, knots, tc, fps, origin, end):
    """Run the cell batch fused by torch.compile when MPS Inductor supports it, else eagerly."""
    global _mps_cell_impl
    if _mps_cell_impl is None:
        import torch
        if os.environ.get('AUDIT_MPS_NO_COMPILE') == '1':
            _mps_cell_impl = _mps_cell_batch
        else:
            try:
                _mps_cell_impl = torch.compile(_mps_cell_batch, dynamic=True)
            except Exception:
                _mps_cell_impl = _mps_cell_batch
    try:
        return _mps_cell_impl(t, r, o, X, coefficients, valid, knots, tc, fps, origin, end)
    except Exception:
        if _mps_cell_impl is _mps_cell_batch:
            raise
        _mps_cell_impl = _mps_cell_batch
        return _mps_cell_impl(t, r, o, X, coefficients, valid, knots, tc, fps, origin, end)


def _cell_nccs_mps(ref, t_seg, x, xx, rates_ppm, offsets_ms, tc):
    """Fixed-support NCC cells in float32 on MPS; moments return to float64 for the NCC."""
    import torch
    c, m = x.shape
    L = len(ref.valid)
    if m < 2 or xx <= 0 or L == 0 or not len(rates_ppm):
        return np.full(len(rates_ppm), np.nan)
    t, X = _gpu(t_seg), _gpu(x)
    rates, offs = _gpu(np.asarray(rates_ppm)), _gpu(np.asarray(offsets_ms))
    coefficients, valid, knots = ref.coefficients, ref.valid, ref.knots
    if not isinstance(coefficients, torch.Tensor):
        coefficients, valid, knots = _gpu(coefficients), _gpu(valid), _gpu(knots)
    out = np.full(len(rates_ppm), np.nan)
    # Bound candidate x sample temporaries independently of the grid width.
    step = max(1, MPS_MOMENT_ELEMENTS // max(m * (6 + c), 1))
    for a in range(0, len(rates_ppm), step):
        r, o = rates[a:a + step], offs[a:a + step]
        sxy, syy, sy, valid_cells = _mps_cell(t, r, o, X, coefficients, valid, knots,
                                              tc, ref.fps, ref.origin_s, ref.end_s)
        xy, yy = (v.cpu().double().numpy() for v in (sxy, syy))
        sy = sy.cpu().double().numpy()
        valid_np = valid_cells.cpu().numpy()
        den = xx * (yy - (sy * sy).sum(axis=0) / m)
        score = np.full(len(r), np.nan)
        ok = (den > 0) & valid_np
        score[ok] = xy[ok] / np.sqrt(den[ok])
        out[a:a + step] = score
    return out


# --- the server and its client ---

class _Remote:
    """A reference held by the server."""

    def __init__(self, key):
        self.key = key


class _RemoteCosts:
    """GpuCosts held by the server."""

    def __init__(self, key):
        self.key = key

    def split(self, center, m, a, b, k, median_half=0):
        return client().call('split', self.key, center, m, a, b, np.asarray(k), median_half)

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

    def split(self, residual, center, m, a, b, k, median_half=0):
        return client().call('ncc_split_on_residual', self.key, center, m, a, b, np.asarray(k), median_half)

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
    listener = Listener(address, family='AF_UNIX', backlog=128, authkey=authkey)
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
                        held[out] = BreakpointCosts(*args, device=torch_device())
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
                        from .correction_costs import cuda_scores, mps_scores
                        scores = cuda_scores if accelerator() == 'cuda' else mps_scores
                        key, times, x, rates, offsets, tc, valid, min_count = args
                        out = scores(held[key], _gpu(times), _gpu(x), None, rates, offsets,
                                     tc, min_count=min_count,
                                     ref_use=None if valid is None else _gpu(valid))
                    elif op == 'cells':
                        cells = _cell_nccs_cuda if accelerator() == 'cuda' else _cell_nccs_mps
                        key, arrays, *rest = args
                        if arrays is not None:
                            segment = tuple(_gpu(v) for v in arrays)
                        out = cells(held[key], segment[0], segment[1], *rest)
                    elif op == 'split':
                        out = held[args[0]].split(*args[1:])
                    elif op == 'best':
                        out = held[args[0]].best(*args[1:])
                    else:
                        raise ValueError(f'unknown request {op!r}')
                    for old in sorted(held)[:-SERVER_KEEP]:
                        del held[old]
                    # Long takes leave large cached MPS buffers between requests; release them before the
                    # allocator's cache grows into memory pressure.
                    if (torch.backends.mps.is_available()
                            and torch.mps.driver_allocated_memory() > 12 * 2 ** 30):
                        torch.mps.empty_cache()
                conn.send((True, out))
            except Exception:                                           # the worker raises it
                conn.send((False, traceback.format_exc()))

    while True:
        threading.Thread(target=handle, args=(listener.accept(),), daemon=True).start()
