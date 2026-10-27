"""Audit the WearGait-PD time alignment of the Moticon insoles against the Xsens IMUs on the feet, with the
Xsens recording as the reference clock: checks of the Xsens itself, breakpoints and correction per foot, the
walkway on the Xsens clock, an automatic status per take (corrected, or the correction withheld), validated by
the ProtoKinetics walkway and the Newton check; one interactive plotly page per take, an index of the per-take
results and an alignment file (the audit note: doc/audit_note/dataset/wgpd.md).

The method, the pages, the index and the alignment file: the wgpd package (src/audits/wgpd/__init__.py; its modules
in reading order: settings, data, signals, fit, pages, report) on the shared audit_core.

Usage
-----
The only argument is the path of a YAML config; every setting is in it (see cfg/audit_wgpd.yaml, which
documents each key). Relative paths in the config are relative to the repository root.

    # pages to <output.dir>/<subject>/<task>.html (and <task>_search.html) plus <output.dir>/index.html,
    # a copy of the config and <output.alignment_dir>/wgpd_alignment.json (all it takes to build the
    # aligned data); with run.serve set, they are then served at http://127.0.0.1:<port> (localhost only;
    # on a remote machine, forward the port, e.g. ssh -L <port>:127.0.0.1:<port>)
    python src/audit_wgpd.py cfg/audit_wgpd.yaml

    # one subject / one task: set data.subject / data.task (the index, config copy and alignment file of
    # the last full run are kept)

    # serve the existing pages without processing them again
    python -m http.server 8000 --bind 127.0.0.1 --directory <output.dir>
    # (opencode and other coding agents probe http://127.0.0.1:8000/health to discover a local vLLM
    # server: with the pages served on 8000 that request is a 404 in this server's log, harmless;
    # any free port works)
"""

import os

# The takes run in parallel processes; multithreaded BLAS inside each would oversubscribe the CPUs.
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import shutil
from concurrent.futures import ProcessPoolExecutor

from audit_core import runner

from audits.wgpd.settings import apply_settings, load_config
from audits.wgpd.data import iter_takes, load_weights
from audits.wgpd.pages import page_job
from audits.wgpd.report import ALIGNMENT_FILE, print_summary, write_alignment, write_index


def main():
    config = runner.config_arg(
        'Audit the WearGait-PD insole alignment against the Xsens foot IMUs per take: breakpoints and correction '
        'per foot, validated by the walkway and the Newton check, as interactive pages, an index and an alignment '
        'file (see the wgpd package).', 'cfg/audit_wgpd.yaml')
    run, settings = load_config(config)
    apply_settings(settings)
    data_dir, subject, task = run['data']['dir'], run['data']['subject'], run['data']['task']
    out_dir = run['output']['dir']
    # Page navigation runs over every take in the data directory, also in a partial run.
    every = list(iter_takes(data_dir, cache_dir=run['data']['cache_dir']))
    takes = [x for x in every if (subject is None or x[0] == subject) and (task is None or x[1] == task)]
    if not takes:
        raise SystemExit(f'No takes found under {data_dir}')
    weights = load_weights(data_dir)
    neighbor = runner.neighbors([f'{s}/{t}' for s, t, *_ in every])
    full = subject is None and task is None
    # the longest first, so the pool does not end on one long take
    takes.sort(key=lambda x: -x[2].stat().st_size)
    jobs = [(s, t, path, info, weights.get(info['pid']), out_dir, neighbor(f'{s}/{t}', -1), neighbor(f'{s}/{t}', 1),
             settings) for s, t, path, info in takes]
    with runner.gpu_server(), ProcessPoolExecutor(max_workers=runner.n_workers(run['run']['jobs'], len(takes))) as pool:
        out = runner.run_jobs(pool, page_job, jobs, 'page')
    results = [(name, info, s) for name, info, s, _ in out if s is not None]
    skipped = sorted((name, reason) for name, _, s, reason in out if s is None)
    print_summary(results, skipped)
    # A partial run (data.subject / data.task) keeps the index, config copy and alignment file of the last
    # full run.
    page = ''
    if full:
        alignment = run['output']['alignment_dir'] / ALIGNMENT_FILE
        write_alignment(alignment, results, skipped, config)
        write_index(out_dir, results, skipped, alignment)
        shutil.copyfile(config, out_dir / 'config.yaml')
        print(f'alignment file: {alignment}')
    elif len(out) == 1:
        page = f'{out[0][0]}.html'
    runner.finish(out_dir, run['run']['serve'], page)


if __name__ == '__main__':
    main()
