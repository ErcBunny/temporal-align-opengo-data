"""Audit the UnderPressure time alignment of the insoles against the Xsens reference, starting from the
authors' alignment with the official parser's time-axis bug fixed: breakpoints and correction per foot,
validated by the Newton check, one interactive plotly page per take, an index of the per-take results
and an alignment file (the audit note: doc/audit_note/dataset/underpressure.md).

The method, the pages, the index and the alignment file: the underpressure package
(src/audits/underpressure/__init__.py; its modules in reading order: settings, data, signals, fit, pages, report) on
the shared audit_core.

Usage
-----
The only argument is the path of a YAML config; every setting is in it (see cfg/audit_underpressure.yaml,
which documents each key). Relative paths in the config are relative to the repository root.

    # pages to <output.dir>/<subject>/<take>.html (and <take>_search.html) plus <output.dir>/index.html,
    # a copy of the config and <output.alignment_dir>/underpressure_alignment.json; with run.serve set,
    # they are then served at http://127.0.0.1:<port> (localhost only; on a remote machine, forward the
    # port, e.g. ssh -L <port>:127.0.0.1:<port>)
    python src/audit_underpressure.py cfg/audit_underpressure.yaml

    # one subject / one take: set data.subject / data.take (the index, config copy and alignment file of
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

from audits.underpressure.settings import apply_settings, load_config
from audits.underpressure.data import incomplete_takes, iter_takes, read_subjects, take_files
from audits.underpressure.pages import page_job
from audits.underpressure.report import ALIGNMENT_FILE, print_summary, write_alignment, write_index


def main():
    config = runner.config_arg(
        'Audit the UnderPressure time alignment of the insoles against Xsens per take: breakpoints and correction '
        'per foot, validated by the Newton check, as interactive pages, an index and an alignment file (see the '
        'underpressure package).', 'cfg/audit_underpressure.yaml')
    run, settings = load_config(config)
    apply_settings(settings)
    data_dir, subject, take = run['data']['dir'], run['data']['subject'], run['data']['take']
    out_dir = run['output']['dir']
    subjects = read_subjects(run['data']['subjects'])

    takes = list(iter_takes(data_dir, subject, take))
    if not takes:
        raise SystemExit(f'No takes found under {data_dir}')
    # Page navigation runs over every take in the data directory, also in a partial run.
    neighbor = runner.neighbors([f'{subj}/{t}' for subj, t in iter_takes(data_dir)])
    full = subject is None and take is None
    jobs = [(subj, t, take_files(data_dir, subj, t), subjects[subj], out_dir, neighbor(f'{subj}/{t}', -1),
             neighbor(f'{subj}/{t}', 1), settings) for subj, t in takes]
    with runner.gpu_server(), ProcessPoolExecutor(max_workers=runner.n_workers(run['run']['jobs'], len(takes))) as pool:
        results = runner.run_jobs(pool, page_job, jobs, 'page')
    print_summary(results)
    # A partial run (data.subject / data.take) keeps the index, config copy and alignment file of the last
    # full run.
    page = ''
    if full:
        skipped = incomplete_takes(data_dir)
        alignment = run['output']['alignment_dir'] / ALIGNMENT_FILE
        write_alignment(alignment, results, skipped, config)
        write_index(out_dir, results, skipped, alignment)
        shutil.copyfile(config, out_dir / 'config.yaml')
        print(f'alignment file: {alignment}')
        if skipped:
            print('not audited (missing files): ' + '; '.join(skipped))
    elif len(results) == 1:
        page = f'{results[0][0]}.html'
    runner.finish(out_dir, run['run']['serve'], page)


if __name__ == '__main__':
    main()
