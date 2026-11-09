"""Audit WHIP published action archives against three-point foot references.

Usage: python src/run_audit.py cfg/audit_whip.yaml

Set data.dir to the published data/ root. All action archives run by default.
Set data.subject (sequence) and/or data.take (action) for a partial run; the
last full index, config and alignment are retained. run.serve optionally serves
the pages after processing; use python -m http.server --directory OUTPUT_DIR
to serve an existing release without processing it again.
Implementation: audits.whip (settings, data, signals, fit, metrics, results, pages, report).
"""

from concurrent.futures import ProcessPoolExecutor

from audit_core import runner
from audits.whip.data import iter_takes
from audits.whip.pages import page_job
from audits.whip.report import ALIGNMENT_FILE, print_summary, write_alignment, write_index
from audits.whip.settings import apply_settings, load_config


STAGES = ()


def main(config):
    run, settings = load_config(config)
    apply_settings(settings)
    root, subject, take = (run['data'][k] for k in ('dir', 'subject', 'take'))
    every = list(iter_takes(root))
    takes = list(iter_takes(root, subject, take))
    if not takes:
        raise SystemExit('No action TAR archives; check data.dir and selection')
    neighbor = runner.neighbors([f'{s}/{t}' for s, t, _ in every])
    out_dir = run['output']['dir']
    with runner.gpu_server(), ProcessPoolExecutor(max_workers=runner.n_workers(run['run']['jobs'], len(takes))) as pool:
        jobs = [(s, t, path, out_dir, neighbor(f'{s}/{t}', -1), neighbor(f'{s}/{t}', 1), settings)
                for s, t, path in takes]
        results = runner.run_jobs(pool, page_job, jobs, 'page')
    print_summary(results)
    if subject is None and take is None:
        alignment = run['output']['alignment_dir'] / ALIGNMENT_FILE
        write_alignment(alignment, results, config)
        write_index(out_dir, results, alignment)
        runner.copy_config(config, out_dir / 'config.yaml')
    runner.finish(out_dir, run['run']['serve'], f'{results[0][1]}.html' if len(results) == 1 else '')
