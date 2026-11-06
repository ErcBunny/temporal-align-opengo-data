"""Audit STEP2MOTION insoles against native BVH, with independent Hips Newton validation.

Usage: python src/audit_step2motion.py cfg/audit_step2motion.yaml
Implementation: audits.step2motion (settings, data, signals, fit, pages, report).
"""

import shutil
from concurrent.futures import ProcessPoolExecutor

from audit_core import runner
from audits.step2motion.data import iter_takes
from audits.step2motion.pages import page_job
from audits.step2motion.report import ALIGNMENT_FILE, print_summary, write_alignment, write_index
from audits.step2motion.settings import apply_settings, load_config


def main():
    config = runner.config_arg('STEP2MOTION insole alignment audit', 'cfg/audit_step2motion.yaml')
    run, settings = load_config(config)
    apply_settings(settings)
    root, subject, take = (run['data'][k] for k in ('dir', 'subject', 'take'))
    every = list(iter_takes(root))
    takes = list(iter_takes(root, subject, take))
    if not takes:
        raise SystemExit('No complete BVH/TXT/JSON triplets; check data.dir and selection')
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
        shutil.copyfile(config, out_dir / 'config.yaml')
    runner.finish(out_dir, run['run']['serve'], f'{results[0][1]}.html' if len(results) == 1 else '')


if __name__ == '__main__':
    main()
