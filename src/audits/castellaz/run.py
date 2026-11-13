"""Audit Castellaz ADL: python src/run_audit.py cfg/audit_castellaz.yaml.

Set data.dir to the extracted Data/ directory (Subject*/raw), with the published
getSubjectData.m beside Data/. Every continuous AllTrials session runs by default.
Partial selections retain the last full index and alignment. run.serve optionally
serves the result after processing.
"""

from concurrent.futures import ProcessPoolExecutor

from audit_core import runner

from .data import iter_takes
from .pages import page_job
from .report import ALIGNMENT_FILE, print_summary, write_alignment, write_index
from .settings import apply_settings, load_config

STAGES = ()


def main(config):
    run, settings = load_config(config)
    apply_settings(settings)
    root, subject, take = (run['data'][k] for k in ('dir', 'subject', 'take'))
    every = list(iter_takes(root))
    takes = list(iter_takes(root, subject, take))
    if not takes:
        raise SystemExit('No Castellaz AllTrials recordings; set data.dir to the extracted Data/ root')
    neighbor = runner.neighbors([f'{s}/{t}' for s, t, _ in every])
    out_dir = run['output']['dir']
    with runner.gpu_server(), ProcessPoolExecutor(
            max_workers=runner.n_workers(run['run']['jobs'], len(takes))) as pool:
        jobs = [(s, t, path, out_dir, neighbor(f'{s}/{t}', -1), neighbor(f'{s}/{t}', 1), settings)
                for s, t, path in takes]
        results = runner.run_jobs(pool, page_job, jobs, 'page')
    print_summary(results)
    if takes == every:
        alignment = run['output']['alignment_dir'] / ALIGNMENT_FILE
        write_alignment(alignment, results, config)
        write_index(out_dir, results, alignment)
        runner.copy_config(config, out_dir / 'config.yaml')
        print(f'alignment file: {alignment}')
    runner.finish(out_dir, run['run']['serve'],
                  f'{results[0][1]}.html' if len(results) == 1 else '')
