"""Evaluate the learned L/R correction algorithm on injected test runs.

Test-subject runs of the frozen model corpus longer than ``--min-run-s`` are
placed on a synthetic export timeline: the right foot is shifted by a signed
injected offset, and one randomly chosen foot/end is cropped.  The head and
tail anchors come from the cropped per-foot endpoints (the same endpoint
formulas as ``audit_core.opengo.read_export``); the as-exported anchor is 0.
The actual three-dataset inference algorithm (``common_support_correction``)
is then applied with the shared model and configuration.  The ground truth
correction is the injected offset.

CPU workers perform the synthetic export, support planning and eligibility
checks in parallel; a single GPU server process owns the encoder and serves
all score-window requests, so CUDA is initialised once.  With
``AUDIT_DEVICE=cpu`` (or no GPU) each worker owns a CPU scorer instead.

Usage
-----
    python src/test_lr.py [--audit-dir DIR] [--out DIR]

Outputs under ``--out`` (default ``scratch/lr_correction_eval``):
  runs.csv                  test >min-run-s runs, baseline usability and stride
  results/<dataset>.csv     one row per (run, injected shift, crop) instance
  lr_correction_eval.csv    all result rows
  eval_meta.json            evaluation settings and worker/GPU information
"""

import argparse
import contextlib
import json
import multiprocessing
import os
import sys
import tempfile
import threading
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_name, '1')

import numpy as np
import pandas as pd

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from audit_core import device as _device
from audit_core import runner as _runner
from audit_core.lr_refine import common_support_correction
from audit_core.lr_support import SelectionSupport, WindowSource
from audit_core.lr_windows import CAND_STEP, locks, stride_s

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUDIT = REPO_ROOT / 'audit_ws'
DEFAULT_OUT = REPO_ROOT / 'scratch' / 'lr_correction_eval'
DEFAULT_CONFIG = REPO_ROOT / 'cfg' / 'audit_gaitvibe.yaml'
DEFAULT_DELTAS = (0, 10, 20, 30, 50, 100, 200, 300, 500, 1000, 1500, 2000)
STRIDE_TOLERANCE_MS = 40          # cfg/train_lr.yaml negatives.stride_tolerance_ms
GPU_START_TIMEOUT_S = 180
ENDS = (('L', 'head'), ('L', 'tail'), ('R', 'head'), ('R', 'tail'))


# ---------------------------------------------------------------------------------------------------------------------
# Synthetic export
# ---------------------------------------------------------------------------------------------------------------------
def synthetic_export(left, right, delta_frames, crop_side, crop_end, crop_frames, grid_ms):
    """Place both feet on a shared export timeline with the right foot delayed by ``delta_frames``.  The right foot
    sample j is at timeline index j + delta_frames; one foot/end is cropped by ``crop_frames``.  Both feet are then
    trimmed to their common overlap, as read_export() does, while timing metadata uses the cropped endpoints.

    Returns (L_trim, R_trim, timing) where timing has start_off_ms, span_diff_ms and end_off_ms; None when the cropped
    spans do not overlap."""
    n = len(left)
    m = int(delta_frames)
    origin = min(0, m)
    off_l, off_r = -origin, m - origin                 # timeline index of sample 0 for L and R
    first_l, last_l = off_l, off_l + n - 1
    first_r, last_r = off_r, off_r + n - 1
    c = int(crop_frames)
    if crop_side == 'L':
        if crop_end == 'head':
            first_l += c
        else:
            last_l -= c
    else:
        if crop_end == 'head':
            first_r += c
        else:
            last_r -= c
    if first_l > last_l or first_r > last_r:
        return None
    start_off_ms = float((first_r - first_l) * grid_ms)
    span_diff_ms = float(((last_r - first_r) - (last_l - first_l)) * grid_ms)
    end_off_ms = float(start_off_ms + span_diff_ms)
    a, b = max(first_l, first_r), min(last_l, last_r) + 1
    if b <= a:
        return None
    t = np.arange(a, b, dtype=np.intp)
    il, ir = t - off_l, t - off_r
    if il.min() < 0 or il.max() >= n or ir.min() < 0 or ir.max() >= n:
        raise AssertionError('synthetic export index out of range')
    timing = dict(start_off_ms=start_off_ms, span_diff_ms=span_diff_ms, end_off_ms=end_off_ms)
    return left[il].astype(np.float32, copy=False), right[ir].astype(np.float32, copy=False), timing


# ---------------------------------------------------------------------------------------------------------------------
# Shared GPU scorer process
# ---------------------------------------------------------------------------------------------------------------------
def _build_device_tensors(scorer, left, right, bad):
    """The same normalized device tensors as Scorer._device_tensors(), owned by the GPU process."""
    import torch
    from audit_core.lr_score import _invalid_sides
    inv_l, inv_r = _invalid_sides(left, right, bad)
    pair = []
    for values, inv in ((left, inv_l), (right, inv_r)):
        arr = np.ascontiguousarray(values, np.float32)
        if inv.any():
            arr = arr.copy()
            arr[inv] = 0.0
        t = ((torch.from_numpy(arr).to(scorer.device) - scorer.mean) / scorer.std).T
        if inv.any():
            t[:, torch.as_tensor(inv, device=scorer.device)] = 0.0
        pair.append(t)
    return tuple(pair)


def _score_device_tensors(scorer, tensors, window, starts, shifts, valid):
    """Score windows with the cached device tensors; mirrors Scorer.score_windows() after eligibility."""
    import torch
    with torch.no_grad():
        return _score_device_tensors_nograd(scorer, tensors, window, starts, shifts, valid)


def _score_device_tensors_nograd(scorer, tensors, window, starts, shifts, valid):
    import torch
    starts, shifts = np.asarray(starts, np.intp), np.asarray(shifts, np.intp)
    valid = np.asarray(valid, bool)
    out = np.full(valid.shape, np.nan)
    rows = np.flatnonzero(valid.any(axis=1))
    if not len(rows):
        return out
    left, right = tensors
    ar = torch.arange(window, device=scorer.device)
    st = torch.as_tensor(starts[rows], device=scorer.device)
    query = scorer.model.query_seq(left[:, st[:, None] + ar[None, :]].permute(1, 0, 2).contiguous())
    chunk_size = max(1, 2048 // max(1, int(valid.sum(axis=0).max())))
    for first in range(0, len(shifts), chunk_size):
        local = valid[rows, first:first + chunk_size]
        ii, jj = np.nonzero(local)
        if not len(ii):
            continue
        ids = torch.as_tensor(starts[rows[ii]] + shifts[first + jj], device=scorer.device)[:, None] + ar[None, :]
        key = scorer.model.key_seq(right[:, ids].permute(1, 0, 2).contiguous())
        scores = torch.einsum('ndt,ndt->n', query[torch.as_tensor(ii, device=scorer.device)], key) / query.shape[-1]
        out[rows[ii], first + jj] = scores.cpu().numpy()
    return out


def _gpu_server_main(model_dir, device, address, authkey, ready):
    """Serve load/score requests from CPU workers; one connection thread per worker, GPU work serialized."""
    try:
        from audit_core.lr_score import Scorer
        from multiprocessing.connection import Listener
        scorer = Scorer(model_dir, device=device)
        listener = Listener(address, family='AF_UNIX', authkey=authkey)
        ready.send(('ok', int(scorer.T)))
    except Exception:
        with contextlib.suppress(Exception):
            ready.send(('error', traceback.format_exc()))
        return
    lock = threading.Lock()

    def handle(conn):
        tensors = None
        try:
            while True:
                try:
                    msg = conn.recv()
                except (EOFError, OSError):
                    break
                op = msg[0]
                try:
                    if op == 'load':
                        left, right, bad = msg[1:]
                        with lock:
                            tensors = _build_device_tensors(scorer, left, right, bad)
                        conn.send((True, None))
                    elif op == 'score':
                        window, starts, shifts, valid = msg[1:]
                        with lock:
                            if tensors is None:
                                raise RuntimeError('score requested before load')
                            out = _score_device_tensors(scorer, tensors, window, starts, shifts, valid)
                        conn.send((True, out))
                    elif op == 'close':
                        break
                    else:
                        raise ValueError(f'unknown GPU request {op!r}')
                except Exception:
                    conn.send((False, traceback.format_exc()))
        finally:
            with contextlib.suppress(Exception):
                conn.close()

    while True:
        try:
            conn = listener.accept()
        except OSError:
            break
        threading.Thread(target=handle, args=(conn,), daemon=True).start()


class RemoteScorer:
    """Worker-side scorer proxy: eligibility and planning stay on the CPU; score windows run in the GPU process."""

    def __init__(self, address, authkey_hex, T):
        from multiprocessing.connection import Client
        self.T = int(T)
        self.conn = Client(address, family='AF_UNIX', authkey=bytes.fromhex(authkey_hex))
        self._loaded = None

    def _call(self, *msg):
        try:
            self.conn.send(msg)
            ok, reply = self.conn.recv()
        except (EOFError, OSError) as exc:
            raise RuntimeError('LR GPU server died') from exc
        if not ok:
            raise RuntimeError(f'LR GPU server:\n{reply}')
        return reply

    def score_windows(self, source, window, starts, shifts, valid):
        starts, shifts = np.asarray(starts, np.intp), np.asarray(shifts, np.intp)
        valid = np.asarray(valid, bool).copy()
        for j, shift in enumerate(shifts):
            valid[:, j] &= source.eligible(starts, window, int(shift), activity=False)
        out = np.full(valid.shape, np.nan)
        rows = np.flatnonzero(valid.any(axis=1))
        if not len(rows):
            return out
        if self._loaded is not source:
            self._call('load', source.left, source.right, source.bad)
            self._loaded = source
        out[rows] = self._call('score', int(window), starts[rows], shifts, valid[rows])
        return out


@contextlib.contextmanager
def gpu_scorer_server(model_dir, device):
    """Start one spawned GPU process; yield its connection info, or None for the CPU workers path."""
    if device == 'cpu':
        yield None
        return
    ctx = multiprocessing.get_context('spawn')
    folder = tempfile.mkdtemp(prefix='lr_correction_gpu_')
    address, authkey = os.path.join(folder, 'socket'), os.urandom(16)
    ready_parent, ready_child = ctx.Pipe(duplex=False)
    server = ctx.Process(target=_gpu_server_main, args=(str(model_dir), device, address, authkey, ready_child),
                         daemon=True)
    server.start()
    ready_child.close()
    answer, deadline = None, time.monotonic() + GPU_START_TIMEOUT_S
    while time.monotonic() < deadline:
        if ready_parent.poll(1):
            with contextlib.suppress(EOFError):
                answer = ready_parent.recv()
            break
        if not server.is_alive():
            break
    ready_parent.close()
    try:
        if not answer or answer[0] != 'ok':
            detail = answer[1] if answer and len(answer) > 1 else 'server did not start'
            raise SystemExit(f'LR GPU server failed on {device}:\n{detail}')
        print(f'GPU scorer: {device}, window {answer[1]} samples', flush=True)
        yield dict(address=address, authkey=authkey.hex(), T=int(answer[1]))
    finally:
        if server.is_alive():
            server.terminate()
        server.join()
        with contextlib.suppress(OSError):
            os.remove(address)
            os.rmdir(folder)


# ---------------------------------------------------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------------------------------------------------
WORKER = {}


def _init_worker(dataset, corpus_dir, config_path, model_dir, device, remote):
    """Load one dataset's frozen corpus arrays and bind a remote or local scorer in a spawned CPU worker."""
    if __package__ in (None, ''):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    from audits.gaitvibe.settings import load_config
    cfg = load_config(config_path)
    with np.load(Path(corpus_dir) / f'{dataset}.npz') as z:
        left = np.asarray(z['L'])
        right = np.asarray(z['R'])
    if remote is not None:
        scorer = RemoteScorer(remote['address'], remote['authkey'], remote['T'])
    else:
        from audit_core.lr_score import Scorer
        scorer = Scorer(model_dir, device=device)
    WORKER.update(dataset=dataset, cfg=cfg, left=left, right=right, scorer=scorer)


def _evaluate_task(task):
    cfg = WORKER['cfg']
    grid = cfg['data']['grid_ms']
    options = cfg['gaitvibe']
    start, length = int(task['start']), int(task['length'])
    left = WORKER['left'][start:start + length]
    right = WORKER['right'][start:start + length]
    built = synthetic_export(left, right, task['delta_frames'], task['crop_side'], task['crop_end'],
                             task['crop_frames'], grid)
    base = dict(dataset=task['dataset'], subject=task['subject'], take=task['take'], run=task['run'],
                run_frames=length, run_s=round(length * grid / 1000.0, 3),
                delta_ms=float(task['delta_ms']), delta_frames=int(task['delta_frames']),
                true_correction_ms=float(task['delta_ms']),
                crop_side=task['crop_side'], crop_end=task['crop_end'],
                crop_ms=float(task['crop_ms']), crop_frames=int(task['crop_frames']))
    if built is None:
        base.update(status='empty_overlap', start_off_ms=None, span_diff_ms=None, end_off_ms=None,
                    trimmed_frames=0, stride_ms=None, near_alias=False)
        return base
    Ls, Rs, timing = built
    stride = stride_s(Ls[:, 0].astype(np.float64), 1000.0 / grid)
    stride_ms = None if stride is None else float(stride * 1000.0)
    support = SelectionSupport(WORKER['scorer'], Ls, Rs, None, cfg)
    best = common_support_correction(support.evaluate_common, timing, grid, options, stride_ms,
                                     has_support=support.has_common_support)
    base.update(start_off_ms=timing['start_off_ms'], span_diff_ms=timing['span_diff_ms'],
                end_off_ms=timing['end_off_ms'], trimmed_frames=int(len(Ls)),
                stride_ms=stride_ms,
                near_alias=bool(locks(task['delta_ms'], stride, STRIDE_TOLERANCE_MS)))
    if best is None:
        base.update(status='no_candidate', correction_ms=None, error_ms=None, abs_error_ms=None,
                    candidate=None, selection_n_windows=None, selection_window_samples=None,
                    score_gain=None, baseline_unavailable=None, refinement_status=None)
        return base
    correction = float(best['correction_ms'])
    error = correction - float(task['delta_ms'])
    base.update(status='ok', correction_ms=correction, error_ms=error, abs_error_ms=abs(error),
                candidate=best['candidate'], selection_n_windows=best['selection_n_windows'],
                selection_window_samples=best['selection_window_samples'], score_gain=best['score_gain'],
                baseline_unavailable=best['baseline_unavailable'], refinement_status=best['refinement_status'])
    return base


# ---------------------------------------------------------------------------------------------------------------------
# Evaluation driver
# ---------------------------------------------------------------------------------------------------------------------
def signed_deltas(values):
    """The signed shift grid: each nonzero magnitude once in both directions, 0 once."""
    return sorted({0 if int(v) == 0 else int(s) * int(v) for v in values for s in (1, -1)})


def parse_deltas(text):
    return signed_deltas(int(x) for x in text.split(',') if x.strip())


def _foot_pass_fractions(source, starts, window, cfg):
    """Per-foot activity-gate pass fractions and their joint pass fraction on candidate starts."""
    activity = cfg['activity']
    passes = []
    for s1, s2, count, invalid in source.moments:
        b = starts + window
        keep = invalid[b] - invalid[starts] == 0
        mean = (s1[b] - s1[starts]) / window
        std = np.sqrt(np.maximum((s2[b] - s2[starts]) / window - mean * mean, 0))
        keep &= (std >= activity['min_force_std_n']) & (count[b] - count[starts] >= activity['min_onsets'])
        passes.append(keep)
    left, right = passes
    return float(left.mean()), float(right.mean()), float((left & right).mean())


def test_runs(audit_dir, cfg, min_run_s, min_active_fraction, datasets=None):
    """Test-subject runs longer than min_run_s, with baseline activity support from the frozen corpus."""
    model_dir = audit_dir / 'lr_model'
    split = pd.read_csv(model_dir / 'split.csv', dtype={'dataset': str, 'subject': str})
    split_map = {(r.dataset, r.subject): r.split for r in split.itertuples()}
    grid = cfg['data']['grid_ms']
    corpus = model_dir / 'corpus'
    names = sorted(p.stem for p in corpus.glob('*.csv'))
    if datasets:
        missing = sorted(set(datasets) - set(names))
        if missing:
            raise SystemExit(f'unknown corpus datasets: {missing}')
        names = [n for n in names if n in set(datasets)]
    rows, excluded = [], []
    for dataset in names:
        table = pd.read_csv(corpus / f'{dataset}.csv', dtype={'dataset': str, 'subject': str, 'take': str})
        with np.load(corpus / f'{dataset}.npz') as z:
            left, right = z['L'], z['R']
            for r in table.itertuples():
                which = split_map.get((dataset, r.subject))
                if which != 'test':
                    continue
                if not (r.length * grid / 1000.0 > min_run_s):
                    continue
                L = left[r.start:r.start + r.length]
                R = right[r.start:r.start + r.length]
                source = WindowSource(L, R, None, cfg, cfg['data']['window_samples'])
                window, starts = source.plan([0], shrink='max')
                win = min(cfg['data']['window_samples'], len(L))
                candidates = np.arange(0, len(L) - win + 1, CAND_STEP, dtype=np.intp)
                if len(candidates) and win >= cfg['data']['min_window']:
                    pass_l, pass_r, usable_frac = _foot_pass_fractions(source, candidates, win, cfg)
                else:
                    pass_l = pass_r = usable_frac = 0.0
                sufficient = bool(usable_frac >= min_active_fraction and pass_l >= min_active_fraction
                                  and pass_r >= min_active_fraction)
                baseline_ok = bool(len(starts) and sufficient)
                stride = stride_s(L[:, 0].astype(np.float64), 1000.0 / grid)
                row = dict(dataset=dataset, subject=r.subject, take=r.take, run=int(r.run),
                           start=int(r.start), length=int(r.length),
                           length_s=round(r.length * grid / 1000.0, 3),
                           stride_ms=None if stride is None else float(stride * 1000.0),
                           baseline_ok=baseline_ok,
                           baseline_reason=('ok' if baseline_ok else
                                            'no_usable_window' if not len(starts) else
                                            'insufficient_activity_support'),
                           baseline_window_samples=int(window), baseline_n_windows=int(len(starts)),
                           baseline_pass_l=pass_l, baseline_pass_r=pass_r,
                           baseline_usable_frac=usable_frac)
                rows.append(row)
                if not baseline_ok:
                    excluded.append(row)
    return pd.DataFrame(rows), pd.DataFrame(excluded), model_dir


def build_tasks(runs, deltas_ms, crop_max_ms, grid, seed, dataset_index):
    """One task per (run, signed delta), with balanced random crop ends and random grid crop lengths."""
    tasks = []
    for delta_index, delta_ms in enumerate(deltas_ms):
        if delta_ms % grid:
            raise SystemExit(f'injected shift {delta_ms} ms is not on the {grid} ms grid')
        rng = np.random.default_rng(np.random.SeedSequence([seed, dataset_index, delta_index]))
        n = len(runs)
        q, r = divmod(n, len(ENDS))
        ends = [e for i, e in enumerate(ENDS) for _ in range(q + (i < r))]
        rng.shuffle(ends)
        crop_steps = crop_max_ms // grid
        for run, (side, end) in zip(runs, ends):
            crop_ms = int(rng.integers(0, crop_steps + 1)) * grid
            tasks.append(dict(
                dataset=run['dataset'], subject=run['subject'], take=run['take'], run=int(run['run']),
                start=int(run['start']), length=int(run['length']),
                delta_ms=int(delta_ms), delta_frames=int(delta_ms // grid),
                crop_side=side, crop_end=end, crop_ms=crop_ms, crop_frames=crop_ms // grid))
    return tasks


def summarize(results):
    """Compact stdout overview of the saved instances (full statistics are computed from the CSVs)."""
    if results.empty:
        return
    ok = results[results['status'] == 'ok']
    print(f'\ninstances: {len(results)}; ok: {len(ok)}; no_candidate: '
          f'{int((results["status"] == "no_candidate").sum())}; other: '
          f'{int((~results["status"].isin(["ok", "no_candidate"])).sum())}', flush=True)
    if len(ok):
        ae = ok['abs_error_ms'].to_numpy(float)
        se = ok['error_ms'].to_numpy(float)
        print(f'  MAE {ae.mean():.2f} ms; RMSE {np.sqrt((se ** 2).mean()):.2f} ms; '
              f'median {np.median(ae):.1f}; p90 {np.percentile(ae, 90):.1f}; '
              f'p95 {np.percentile(ae, 95):.1f}; max {ae.max():.1f}', flush=True)
        print(f'  |error| ms: exact {(ae == 0).mean():.1%}; <=10 ms {(ae <= 10).mean():.1%}; '
              f'<=20 ms {(ae <= 20).mean():.1%}', flush=True)
        mae_by_dataset = ok.groupby('dataset')['abs_error_ms'].mean().sort_values()
        print('  MAE by dataset: ' + ', '.join(f'{name} {value:.2f}' for name, value in mae_by_dataset.items()),
              flush=True)


def main():
    parser = argparse.ArgumentParser(description='Evaluate the learned L/R correction algorithm on injected test runs.')
    parser.add_argument('--audit-dir', type=Path, default=DEFAULT_AUDIT)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--deltas-ms', default=','.join(str(v) for v in DEFAULT_DELTAS),
                        help='signed magnitude grid; each nonzero magnitude is run with both signs')
    parser.add_argument('--crop-max-ms', type=int, default=600,
                        help='crop length is drawn uniformly from 0..this on the grid')
    parser.add_argument('--min-run-s', type=float, default=25.0)
    parser.add_argument('--min-active-fraction', type=float, default=0.1,
                        help='minimum per-foot and joint activity-gate pass fraction over candidate windows')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--datasets', nargs='*', default=None)
    parser.add_argument('--limit-runs', type=int, default=None, help='per-dataset cap on selected test runs (smoke)')
    parser.add_argument('--jobs', type=int, default=None)
    parser.add_argument('--device', default='auto', help='auto, cuda, mps or cpu')
    parser.add_argument('--progress-every', type=int, default=100)
    args = parser.parse_args()

    audit_dir = args.audit_dir.resolve()
    config_path = args.config.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    from audits.gaitvibe.settings import load_config
    cfg = load_config(config_path)
    grid = cfg['data']['grid_ms']
    deltas = parse_deltas(args.deltas_ms)
    if args.crop_max_ms < 0 or args.crop_max_ms % grid:
        raise SystemExit('--crop-max-ms must be a nonnegative multiple of the grid')
    if not 0 < args.min_active_fraction <= 1:
        raise SystemExit('--min-active-fraction must be in (0, 1]')
    device = _device.resolve(args.device)
    print(f'device: {device}; deltas_ms={deltas}; crop=0..{args.crop_max_ms} ms; '
          f'min_active_fraction={args.min_active_fraction}; seed={args.seed}', flush=True)

    inventory, excluded, model_dir = test_runs(audit_dir, cfg, args.min_run_s, args.min_active_fraction, args.datasets)
    inventory.to_csv(out / 'runs.csv', index=False)
    reasons = inventory.loc[~inventory['baseline_ok'], 'baseline_reason'].value_counts().to_dict()
    print(f'test >{args.min_run_s:g} s runs: {len(inventory)}; baseline usable: '
          f'{int(inventory["baseline_ok"].sum()) if len(inventory) else 0}; excluded: '
          f'{len(excluded)} {reasons}', flush=True)

    results_dir = out / 'results'
    results_dir.mkdir(parents=True, exist_ok=True)
    all_results = []
    remote_info = None
    with gpu_scorer_server(model_dir, device) as remote_info:
        for dataset_index, (dataset, group) in enumerate(inventory.groupby('dataset', sort=True)):
            group = group[group['baseline_ok']].reset_index(drop=True)
            if args.limit_runs is not None:
                group = group.iloc[:args.limit_runs].reset_index(drop=True)
            if group.empty:
                print(f'{dataset}: no usable test runs; skipped', flush=True)
                continue
            tasks = build_tasks(group.to_dict('records'), deltas, args.crop_max_ms, grid, args.seed, dataset_index)
            workers = min(args.jobs or _runner.physical_cores(), len(tasks))
            print(f'{dataset}: {len(group)} runs, {len(tasks)} instances, {workers} workers', flush=True)
            started = time.time()
            rows = []
            initargs = (dataset, str(model_dir / 'corpus'), str(config_path), str(model_dir), device, remote_info)
            ctx = multiprocessing.get_context('spawn')
            with ProcessPoolExecutor(max_workers=workers, mp_context=ctx,
                                     initializer=_init_worker, initargs=initargs) as pool:
                futures = [pool.submit(_evaluate_task, task) for task in tasks]
                for k, fut in enumerate(as_completed(futures), 1):
                    rows.append(fut.result())
                    if k % args.progress_every == 0 or k == len(futures):
                        print(f'  {dataset} [{k}/{len(futures)}] {time.time() - started:.0f} s', flush=True)
            frame = pd.DataFrame(rows)
            order = ['dataset', 'subject', 'take', 'run', 'run_frames', 'run_s',
                     'delta_ms', 'delta_frames', 'true_correction_ms',
                     'crop_side', 'crop_end', 'crop_ms', 'crop_frames',
                     'start_off_ms', 'span_diff_ms', 'end_off_ms', 'trimmed_frames',
                     'stride_ms', 'near_alias', 'status', 'correction_ms', 'error_ms', 'abs_error_ms',
                     'candidate', 'selection_n_windows', 'selection_window_samples', 'score_gain',
                     'baseline_unavailable', 'refinement_status']
            frame = frame.reindex(columns=order)
            frame.to_csv(results_dir / f'{dataset}.csv', index=False)
            all_results.append(frame)
    combined = pd.concat(all_results, ignore_index=True) if all_results else pd.DataFrame()
    combined.to_csv(out / 'lr_correction_eval.csv', index=False)
    meta = dict(deltas_ms=deltas, crop_max_ms=args.crop_max_ms, min_run_s=args.min_run_s,
                min_active_fraction=args.min_active_fraction, seed=args.seed,
                grid_ms=grid, config=str(args.config), device=device,
                workers=args.jobs or _runner.physical_cores(),
                model_dir=str(model_dir), stride_tolerance_ms=STRIDE_TOLERANCE_MS)
    (out / 'eval_meta.json').write_text(json.dumps(meta, indent=1) + '\n')
    summarize(combined)
    print(f'wrote {out / "lr_correction_eval.csv"}', flush=True)


if __name__ == '__main__':
    main()
