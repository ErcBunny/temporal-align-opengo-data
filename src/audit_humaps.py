"""Audit the HUMAPS-4D time alignment against the Qualisys motion capture (OMC) reference, one
interactive plotly page per take plus an index of the per-take results (the audit note:
doc/audit_note/dataset/humaps.md).

The method, the pages, the index and the alignment file: the humaps package (src/audits/humaps/__init__.py; its
modules in reading order: settings, data, signals, fit, results, pages, report) on the shared audit_core.

Usage
-----
The only argument is the path of a YAML config; every setting is in it (see cfg/audit_humaps.yaml,
which documents each key). Relative paths in the config are relative to the repository root.
Page staging uses scratch/humaps-pages; AUDIT_SCRATCH_DIR selects a writable scratch
root when the checkout is read-only. It never uses the release output as a fallback.

    # pages to <output.dir>/<subj>/<take>.html (and <take>_search.html) plus <output.dir>/index.html,
    # a copy of the config and <output.alignment_dir>/humaps_alignment.json (all it takes to build the
    # aligned data: the correction model and per take and pair its segments, offsets, rate);
    # with run.serve set, they are then served at http://127.0.0.1:<port> (localhost only; on a remote
    # machine, forward the port, e.g. ssh -L <port>:127.0.0.1:<port>)
    python src/audit_humaps.py cfg/audit_humaps.yaml

    # one subject / one take: set data.subject / data.take (the index, config copy and alignment file
    # of the last full run are kept)

    # serve the existing pages without processing them again
    python -m http.server 8000 --bind 127.0.0.1 --directory <output.dir>
    # (opencode and other coding agents probe http://127.0.0.1:8000/health to discover a local vLLM
    # server: with the pages served on 8000 that request is a 404 in this server's log, harmless;
    # any free port works)
"""

import os

# The takes run in parallel processes; multithreaded BLAS inside each would oversubscribe the CPUs.
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
from concurrent.futures import ProcessPoolExecutor
import shutil

from audit_core import runner

from audits.humaps.settings import apply_settings, load_config
from audits.humaps.data import duplicate_files, iter_takes, withhold_duplicates
from audits.humaps.pages import flag_foot_poses, mark_pages, page_job
from audits.humaps.report import ALIGNMENT_FILE, print_summary, write_alignment, write_index


def main():
    config = runner.config_arg(
        'Audit the HUMAPS-4D alignment against the Qualisys motion capture per take: breakpoints and correction '
        'of the insoles (validated by the Newton check) and the Delsys IMU sites, as interactive pages and an '
        'index (see the humaps package).', 'cfg/audit_humaps.yaml')
    run, settings = load_config(config)
    apply_settings(settings)
    data_dir, subject, take = run['data']['dir'], run['data']['subject'], run['data']['take']
    out_dir = run['output']['dir']

    takes = list(iter_takes(data_dir, subject, take))
    if not takes:
        raise SystemExit(f'No takes found under {data_dir}')

    # Page navigation and the duplicate check run over every take in the data directory, also in a
    # partial run.
    every = list(iter_takes(data_dir))
    groups = duplicate_files(every)
    duplicates = {}
    for kind, names in groups:
        for name in names:
            duplicates.setdefault(name, []).append((kind, [n for n in names if n != name]))
    neighbor = runner.neighbors([f'{subj}/{t}' for subj, t, _ in every])
    full = subject is None and take is None
    out_dir.mkdir(parents=True, exist_ok=True)
    with runner.staging_directory('humaps-pages', output_dirs=[out_dir, run['output']['alignment_dir']]) as stage:
        with runner.gpu_server(), ProcessPoolExecutor(max_workers=runner.n_workers(run['run']['jobs'], len(takes))) as pool:
            jobs = [(subj, t, files, duplicates.get(f'{subj}/{t}', []), stage, neighbor(f'{subj}/{t}', -1),
                     neighbor(f'{subj}/{t}', 1), settings) for subj, t, files in takes]
            results = runner.run_jobs(pool, page_job, jobs, 'page', result_name=lambda result: result[1])
        withhold_duplicates(results, groups)
        mark_pages(results, flag_foot_poses(results), out_dir)
        if not (out_dir / 'plotly.min.js').exists():
            shutil.copyfile(stage / 'plotly.min.js', out_dir / 'plotly.min.js')
    print_summary(results)
    # A partial run (data.subject / data.take) keeps the index, config copy and alignment file of the
    # last full run.
    page = ''
    if full:
        alignment = run['output']['alignment_dir'] / ALIGNMENT_FILE
        write_alignment(alignment, results, config)
        write_index(out_dir, results, alignment)
        runner.copy_config(config, out_dir / 'config.yaml')
        print(f'alignment file: {alignment}')
    elif len(results) == 1:
        page = f'{results[0][1]}.html'
    runner.finish(out_dir, run['run']['serve'], page)


if __name__ == '__main__':
    main()
