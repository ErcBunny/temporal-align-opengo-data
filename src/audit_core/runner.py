"""What every audit's main() does around its own steps: the config argument, the worker pool, page
navigation, and serving the pages at the end."""

import argparse
import contextlib
import functools
import importlib.util
import multiprocessing
import os
import tempfile
import time
from concurrent.futures import as_completed
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import accel, configspec


@contextlib.contextmanager
def staging_directory(task, *, output_dirs=()):
    """Temporary work in scratch, optionally relocated with AUDIT_SCRATCH_DIR.

    Relative overrides follow the audit configuration's repository-relative path
    convention. Releases and their output directories are never fallback roots.
    """
    if Path(task).name != task or task in ('.', '..'):
        raise ValueError('Staging task must be one directory name')
    root = configspec.resolve(os.environ.get('AUDIT_SCRATCH_DIR', 'scratch')).resolve()
    stage_root = root / task
    forbidden = [configspec.REPO_ROOT / 'audit_ws', *map(Path, output_dirs)]
    if any(stage_root.is_relative_to(p.resolve()) for p in forbidden):
        raise ValueError('Scratch staging must be outside audit_ws and release output directories')
    try:
        stage_root.mkdir(parents=True, exist_ok=True)
        directory = tempfile.TemporaryDirectory(prefix='staging-', dir=stage_root)
    except OSError as error:
        raise RuntimeError('Cannot create scratch staging; set AUDIT_SCRATCH_DIR to a writable '
                           'scratch workspace (no fallback to release output)') from error
    with directory as path:
        yield Path(path)


class NoCacheHandler(SimpleHTTPRequestHandler):
    """Browsers revalidate every response (304 when unchanged) instead of showing the pages of an
    earlier run from their cache."""

    def end_headers(self):
        self.send_header('Cache-Control', 'no-cache')
        super().end_headers()


def physical_cores():
    """The number of physical CPU cores (hyperthreads counted once), else of CPUs: the default number of
    worker processes. The fits are memory bound; a second process per core only slows both down."""
    topology = Path('/sys/devices/system/cpu').glob('cpu[0-9]*/topology/thread_siblings_list')
    siblings = {p.read_text().strip() for p in topology}
    return len(siblings) or os.cpu_count()


def n_workers(jobs, n_takes):
    """The number of worker processes: run.jobs (``jobs``; None: physical_cores()), at most one per take."""
    return max(1, min(jobs or physical_cores(), n_takes))


# How long the GPU server may take to start (PyTorch's import and CUDA's start take seconds).
GPU_SERVER_START_S = 120


@contextlib.contextmanager
def gpu_server():
    """Around an audit's worker pool (created inside it): the GPU server (accel.serve()) in a process of its own,
    its address in the environment the workers inherit, so they share its one CUDA context. Nothing without
    PyTorch or Triton, or with AUDIT_DEVICE=cpu: the workers use NumPy. Without a GPU, or when the server does not
    start within GPU_SERVER_START_S, AUDIT_DEVICE=cpu for the pool (restored after it): a worker never opens a
    CUDA context of its own (one per worker could exhaust the GPU's memory)."""
    if os.environ.get('AUDIT_DEVICE', '').lower() == 'cpu' or None in (
            importlib.util.find_spec('torch'), importlib.util.find_spec('triton')):
        yield
        return
    ctx = multiprocessing.get_context('spawn')      # a fresh process: this one and its forks keep CUDA uninitialized
    folder = tempfile.mkdtemp(prefix='audit_gpu_')
    address, authkey = os.path.join(folder, 'socket'), os.urandom(16)
    ready, ready_child = ctx.Pipe(duplex=False)
    server = ctx.Process(target=accel.serve, args=(address, authkey, ready_child), daemon=True)
    server.start()
    ready_child.close()             # the server's end only: a server that dies before answering ends the wait
    device = os.environ.get('AUDIT_DEVICE')
    try:
        answer, deadline = None, time.monotonic() + GPU_SERVER_START_S
        while time.monotonic() < deadline:
            if ready.poll(1):
                with contextlib.suppress(EOFError):
                    answer = ready.recv()
                break
            if not server.is_alive():
                break
        ready.close()               # before the pool forks: the workers need none of it
        if answer:
            os.environ.update(AUDIT_GPU_SERVER=address, AUDIT_GPU_KEY=authkey.hex())
            print('GPU: on', flush=True)
        else:
            os.environ['AUDIT_DEVICE'] = 'cpu'
            if answer is None:          # not "no GPU": the server died or hung before answering
                print('GPU: the server did not start, so the CPU (NumPy) does it all', flush=True)
        yield
    finally:
        ready.close()
        os.environ.pop('AUDIT_GPU_SERVER', None)
        os.environ.pop('AUDIT_GPU_KEY', None)
        if device is None:
            os.environ.pop('AUDIT_DEVICE', None)
        else:
            os.environ['AUDIT_DEVICE'] = device
        server.terminate()
        server.join()
        with contextlib.suppress(OSError):
            os.remove(address)
            os.rmdir(folder)


def run_jobs(pool, worker, jobs, label, *, result_name=None):
    """worker() of every job in the pool; the results in the order of ``jobs``, each printed as it
    completes by its first element, or by ``result_name(result)`` when supplied."""
    futures = {pool.submit(worker, job): k for k, job in enumerate(jobs)}
    results = [None] * len(jobs)
    for i, fut in enumerate(as_completed(futures), 1):
        results[futures[fut]] = fut.result()
        result = results[futures[fut]]
        name = result[0] if result_name is None else result_name(result)
        print(f'{label} [{i}/{len(jobs)}] {name}', flush=True)
    return results


def config_arg(description, example):
    """The path of the YAML config, the audit's only command-line argument (``example``: e.g.
    cfg/audit_prism.yaml)."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument('config', type=Path, help=f'YAML config with every setting (e.g. {example}).')
    return p.parse_args().config


def neighbors(order):
    """neighbor(name, k): the take k places from ``name`` in ``order`` (the page links), None past the ends."""
    def neighbor(name, k):
        i = order.index(name) + k
        return order[i] if 0 <= i < len(order) else None
    return neighbor


def copy_config(source, destination):
    """Copy portable release provenance while preserving YAML comments.

    Refuse to overwrite the execution config itself. Only scalar path values
    classified by portable_settings are replaced; all other text stays intact.
    """
    import yaml
    from .alignfile import portable_settings
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError('Release config destination must differ from execution config')
    text = source.read_text(encoding='utf-8')
    original = yaml.safe_load(text)
    public = portable_settings(original)
    edits = []
    def visit(node, before, after):
        if isinstance(node, yaml.MappingNode):
            for key, value in node.value:
                visit(value, before[key.value], after[key.value])
        elif before != after:
            if not isinstance(node, yaml.ScalarNode):
                raise ValueError('Portable config replacements must be scalar values')
            import json
            edits.append((node.start_mark.index, node.end_mark.index, json.dumps(after)))
    visit(yaml.compose(text), original, public)
    for start, end, value in sorted(edits, reverse=True):
        text = text[:start] + value + text[end:]
    destination.write_text(text, encoding='utf-8')


def finish(out_dir, serve, page=''):
    """Serve ``out_dir`` at http://127.0.0.1:<serve>/<page> until Ctrl+C, or with ``serve`` None print how
    to (``page``: '' for the index)."""
    if serve is None:
        # No URL here: some editors forward every localhost URL they see in the terminal output.
        # Port 8000 is also the address opencode (and other coding agents) probe for a local vLLM server:
        # their GET /health is a 404 in the log of this plain file server, harmless; any free port works.
        print(f'\nto browse: python -m http.server 8000 --bind 127.0.0.1 --directory {out_dir}\n'
              f'then open {page or "index.html"} in a browser (or set run.serve)\n'
              f'that server lets the browser cache pages: if it shows an earlier run, reload with Ctrl+Shift+R')
        return
    handler = functools.partial(NoCacheHandler, directory=str(out_dir))
    # Localhost only: on a remote machine, forward the port (e.g. ssh -L <port>:127.0.0.1:<port>).
    with ThreadingHTTPServer(('127.0.0.1', serve), handler) as server:
        print(f'\nserving {out_dir}: open http://127.0.0.1:{serve}/{page} (Ctrl+C to stop)', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
