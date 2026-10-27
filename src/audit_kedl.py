"""Audit the KEDL (Wang et al. 2023) alignment: each insole on the QTM clock (the markers and the split-belt treadmill),
fitted on its IMU against the OMC foot starting from the authors' alignment, validated by the Newton check and the
treadmill; the Xsens suit on the QTM clock, fitted on its segments' angular speed against the OMC; as interactive
pages, an index and an alignment file (the kedl package: src/audits/kedl/__init__.py).

Usage
-----
    python src/audit_kedl.py cfg/audit_kedl.yaml
"""

import os

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import shutil
from concurrent.futures import ProcessPoolExecutor

from audit_core import runner

import numpy as np

from audits.kedl.settings import NO_DELTA_TRIALS, TRIALS, apply_settings, load_config
from audits.kedl.data import incomplete_takes, iter_takes, take_files
from audits.kedl.pages import page_job
from audits.kedl.report import ALIGNMENT_FILE, print_summary, write_alignment, write_index


def main():
    config = runner.config_arg('Audit the KEDL alignment of the insoles and the Xsens suit against QTM (see the kedl '
                               'package).', 'cfg/audit_kedl.yaml')
    run, settings = load_config(config)
    apply_settings(settings)
    data_dir, subject, trial = run['data']['dir'], run['data']['subject'], run['data']['trial']
    out_dir = run['output']['dir']
    takes = list(iter_takes(data_dir, subject))
    if not takes:
        raise SystemExit(f'No takes found under {data_dir}')
    neighbor = runner.neighbors([f'{s}/{t}' for s, t in iter_takes(data_dir)])
    job = lambda s, t, prior: (s, t, take_files(data_dir, s, t), prior, out_dir, neighbor(f'{s}/{t}', -1),
                               neighbor(f'{s}/{t}', 1), settings)
    # Two passes: a trial the authors did not synchronize (NO_DELTA_TRIALS) starts at its subject's median DeltaT
    # (and takes its mass and shoe size) from the synchronized ones, which run first (all of the subject's, also when
    # data.trial is such a trial; data.trial a synchronized trial: only that one).
    synced = [(s, t) for s, t in takes if t in TRIALS and (trial in (None, *NO_DELTA_TRIALS) or t == trial)]
    takes = [(s, t) for s, t in takes if t in TRIALS or trial in (None, t)]
    with runner.gpu_server(), ProcessPoolExecutor(max_workers=runner.n_workers(run['run']['jobs'], len(takes))) as pool:
        results = runner.run_jobs(pool, page_job, [job(s, t, None) for s, t in synced], 'page')
        priors = {}
        for name, _, summary in results:
            priors.setdefault(name.split('/')[0], []).append(summary['authors'])
        priors = {s: dict(force_s=float(np.median([a['force_s'] for a in v])),
                          motion_s=float(np.median([a['motion_s'] for a in v])), mass_kg=v[0]['mass_kg'],
                          shoe_eu=v[0]['shoe_eu'], height_m=v[0]['height_m'], sex=v[0]['sex'])
                  for s, v in priors.items()}
        rest = [(s, t) for s, t in takes if t in NO_DELTA_TRIALS and s in priors]
        results += runner.run_jobs(pool, page_job, [job(s, t, priors[s]) for s, t in rest], 'page')
    order = {t: k for k, t in enumerate(TRIALS + NO_DELTA_TRIALS)}
    results.sort(key=lambda r: (r[0].split('/')[0], order[r[1]]))
    if trial is not None:
        results = [r for r in results if r[1] == trial]
    print_summary(results)
    page = ''
    if subject is None and trial is None:
        skipped = incomplete_takes(data_dir) + [
            'static_pose (every subject): no DeltaT from the authors and no foot motion; to come after a force-only '
            'check']
        alignment = run['output']['alignment_dir'] / ALIGNMENT_FILE
        write_alignment(alignment, results, skipped, config)
        write_index(out_dir, results, skipped, alignment)
        shutil.copyfile(config, out_dir / 'config.yaml')
        print(f'alignment file: {alignment}')
    elif len(results) == 1:
        page = f'{results[0][0]}.html'
    runner.finish(out_dir, run['run']['serve'], page)


if __name__ == '__main__':
    main()
