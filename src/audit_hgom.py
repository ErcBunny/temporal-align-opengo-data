"""Audit the clocks of the Grouvel et al. 2023 (human gait and other movements) sessions from their raw files: the
Physilogs on their master's clock (their radio sync records), each insole on the master's clock against its foot
Physilog, and the master on the QTM clock (the rod impacts and the Physilogs' marker clusters) with each cropped
trial's crop start; one interactive plotly page per session plus an index and an alignment file.

The pages and the index: the hgom package (src/audits/hgom/__init__.py; its modules in reading order: settings,
data, signals, fit, pages, report) on the shared audit_core.

Usage
-----
The only argument is the path of a YAML config; every setting is in it (see cfg/audit_hgom.yaml, which
documents each key). Relative paths in the config are relative to the repository root.

    # pages to <output.dir>/<subject>/<session>.html (P02/S01.html, with its correction search) plus
    # <output.dir>/index.html, a copy of the config and <output.alignment_dir>/hgom_alignment.json (all it takes to
    # build the aligned data); with run.serve set, they are then served at http://127.0.0.1:<port> (localhost only;
    # on a remote machine, forward the port, e.g. ssh -L <port>:127.0.0.1:<port>)
    python src/audit_hgom.py cfg/audit_hgom.yaml

    # one session: set data.subject (the index, config copy and alignment file of the last full run are kept)

    # serve the existing pages without processing them again
    python -m http.server 8000 --bind 127.0.0.1 --directory <output.dir>
    # (opencode and other coding agents probe http://127.0.0.1:8000/health to discover a local vLLM
    # server: with the pages served on 8000 that request is a 404 in this server's log, harmless;
    # any free port works)
"""

import json
import os
import statistics

# The sessions run in parallel processes; multithreaded BLAS inside each would oversubscribe the CPUs.
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import shutil
from concurrent.futures import ProcessPoolExecutor

from audit_core import runner

from audits.hgom.settings import apply_settings, load_config
from audits.hgom.data import sessions
from audits.hgom.pages import page_of, session_job
from audits.hgom.report import ALIGNMENT_FILE, print_summary, write_alignment, write_index


def main():
    config = runner.config_arg(
        'Audit the clocks of the Grouvel 2023 sessions: the Physilogs on their master\'s clock, each insole on it '
        'against its foot Physilog and the master on the QTM clock, as interactive pages, an index and an alignment '
        'file (see the hgom package).', 'cfg/audit_hgom.yaml')
    run, settings = load_config(config)
    apply_settings(settings)
    data, out_dir = run['data'], run['output']['dir']
    # Page navigation runs over every session in the data directory, also in a partial run.
    every = sessions(data['dir'])
    selected = [s for s in every if data['subject'] is None or s == data['subject']]
    if not selected:
        raise SystemExit(f'No sessions found under {data["dir"]}')
    name = lambda s: '/'.join(page_of(s))
    neighbor = runner.neighbors([name(s) for s in every])
    job = lambda s, prior=None: (s, data['dir'], data['timezone'], out_dir, neighbor(name(s), -1),
                                 neighbor(name(s), 1), settings, prior)
    alignment = run['output']['alignment_dir'] / ALIGNMENT_FILE
    workers = runner.n_workers(run['run']['jobs'], len(selected))
    with runner.gpu_server(), ProcessPoolExecutor(max_workers=workers) as pool:
        results = runner.run_jobs(pool, session_job, [job(s) for s in selected], 'session')
        # A session whose QTM anchors lie on one side has no rate of its own: again, with the median rate of the
        # sessions with the same master (of this run, or of the last full run's alignment file).
        lines = {s: (r['master'], r['qtm']['rate_ppm']) for s, r in results
                 if r['qtm'] and 'offset_ms' in r['qtm'] and 'prior' not in r['qtm']}
        if data['subject'] is not None and alignment.exists():
            lines = {t['session']: (t['master']['site'], t['qtm_line']['rate_ppm'])
                     for t in json.loads(alignment.read_text())['takes'].values()
                     if t['qtm_line'] and 'prior' not in t['qtm_line']} | lines
        again = []
        for s, r in results:
            same = sorted(o for o, (master, _) in lines.items() if master == r['master'] and o != s)
            if r['qtm'] and r['qtm'].get('one_sided') and same:
                again.append(job(s, (statistics.median(lines[o][1] for o in same), same)))
        if again:
            redone = dict(runner.run_jobs(pool, session_job, again, 'session (prior rate)'))
            results = [(s, redone.get(s, r)) for s, r in results]
    print_summary(results)
    page = ''
    if data['subject'] is None:
        write_alignment(alignment, results, config)
        write_index(out_dir, results, alignment, data['timezone'])
        shutil.copyfile(config, out_dir / 'config.yaml')
        print(f'alignment file: {alignment}')
    else:
        page = f'{name(selected[0])}.html'
    runner.finish(out_dir, run['run']['serve'], page)


if __name__ == '__main__':
    main()
