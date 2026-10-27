"""Audit the PRISM time alignment against the optical motion capture (OMC) reference, one interactive
plotly page per take plus an index of the per-take results (the audit note: doc/audit_note/dataset/prism.md).

The method, the pages, the index and the alignment file: the prism package (src/audits/prism/__init__.py; its
modules in reading order: settings, data, smpl, signals, fit, pages, report) on the shared audit_core.

Usage
-----
The only argument is the path of a YAML config; every setting is in it (see cfg/audit_prism.yaml,
which documents each key). Relative paths in the config are relative to the repository root.

    # pages to <output.dir>/<subj>/<take>.html (and <take>_search.html) plus <output.dir>/index.html,
    # a copy of the config and <output.alignment_dir>/prism_alignment.json (all it takes to build the
    # aligned data: the correction model and per take and pair its segments, offsets, rate);
    # with run.serve set, they are then served at http://127.0.0.1:<port> (localhost only; on a remote
    # machine, forward the port, e.g. ssh -L <port>:127.0.0.1:<port>)
    python src/audit_prism.py cfg/audit_prism.yaml

    # one subject / one take: set data.subject / data.take (the index of the last full run is kept)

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

from audit_core import figures, runner

from audits.prism import settings as S
from audits.prism.settings import apply_settings, load_config, missing_com_note
from audits.prism.data import iter_take_paths
from audits.prism.pages import page_job
from audits.prism.report import ALIGNMENT_FILE, print_summary, write_alignment, write_index


def main():
    config = runner.config_arg(
        'Audit the PRISM alignment against OMC per take: breakpoints and correction of the insoles (validated by '
        'the Newton check) and the Xsens sites, as interactive pages and an index (see the prism package).',
        'cfg/audit_prism.yaml')
    run, settings = load_config(config)
    apply_settings(settings)
    note = missing_com_note()
    print('Newton references: ' + ', '.join(figures.NEWTON_LABELS[r] for r in S.NEWTON_REFS)
          + (f' ({note})' if note else ''), flush=True)
    data_dir, subject, take = run['data']['dir'], run['data']['subject'], run['data']['take']
    out_dir = run['output']['dir']

    takes = list(iter_take_paths(data_dir, subject, take))
    if not takes:
        raise SystemExit(f'No takes found under {data_dir}')

    # Page navigation runs over every take in the data directory, also in a partial run.
    neighbor = runner.neighbors([f'{subj}/{take}' for subj, take, _ in iter_take_paths(data_dir)])
    full = subject is None and take is None
    with runner.gpu_server(), ProcessPoolExecutor(max_workers=runner.n_workers(run['run']['jobs'], len(takes))) as pool:
        jobs = [(subj, take, path, out_dir, neighbor(f'{subj}/{take}', -1), neighbor(f'{subj}/{take}', 1), settings)
                for subj, take, path in takes]
        results = runner.run_jobs(pool, page_job, jobs, 'page')
    print_summary(results)
    # A partial run (data.subject / data.take) keeps the index, config copy and alignment file of the
    # last full run.
    page = ''
    if full:
        alignment = run['output']['alignment_dir'] / ALIGNMENT_FILE
        write_alignment(alignment, results, config)
        write_index(out_dir, results, alignment)
        shutil.copyfile(config, out_dir / 'config.yaml')
        print(f'alignment file: {alignment}')
    elif len(results) == 1:
        page = f'{results[0][1]}.html'
    runner.finish(out_dir, run['run']['serve'], page)


if __name__ == '__main__':
    main()
