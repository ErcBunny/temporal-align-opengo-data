"""Audit ImbalanSense's left/right sync: train and evaluate the L/R sync score for OpenGo insole sessions on the audited
public datasets, apply it to ImbalanSense (the imbalansense package: src/audits/imbalansense/__init__.py).

It is dispatched by src/run_audit.py from its config's audit: key; this module holds the audit's main().

Usage
-----
    python src/run_audit.py cfg/audit_imbalansense.yaml [stage ...]

Stages, in order (all by default): corpus (rebuild the positive corpus), train, calibrate (fit the heads), evaluate
(held-out public sessions), readoff (injected shifts read off a session's curve against the session actually shifted),
imbalansense (score and correct the recordings), report, pages (index.html, the figures).
Run in an environment with PyTorch (CUDA), scikit-learn, pandas, h5py and plotly.
"""

import os

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

STAGES = ('corpus', 'train', 'calibrate', 'evaluate', 'readoff', 'imbalansense', 'report', 'pages')


def main(config, stages=None):
    stages = list(stages or STAGES)
    unknown = set(stages) - set(STAGES)
    if unknown:
        raise SystemExit(f'unknown stages {sorted(unknown)}; choose from {STAGES}')
    from audits.imbalansense.settings import load_config
    cfg = load_config(config)
    if 'corpus' in stages:
        from audits.imbalansense import corpus
        corpus.build(cfg)
    if 'train' in stages:
        from audits.imbalansense import train
        train.train(cfg, config)
    if 'calibrate' in stages:
        from audits.imbalansense import calibrate
        calibrate.run(cfg)
    if 'evaluate' in stages:
        from audits.imbalansense import calibrate
        calibrate.evaluate(cfg)
    if 'readoff' in stages:
        from audits.imbalansense import calibrate
        calibrate.readoff_check(cfg)
    if 'imbalansense' in stages:
        from audits.imbalansense import fit
        fit.run(cfg)
    if 'report' in stages:
        from audits.imbalansense import report
        report.write(cfg)
    if 'pages' in stages:
        from audits.imbalansense import pages
        pages.write(cfg)
