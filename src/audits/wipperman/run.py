"""Audit Wipperman's left/right (L/R) insole sync: the shared L/R alignment encoder and P(desync) heads prepared by
src/train_lr.py, applied to Wipperman's Moticon_timeseries/raw OpenGo insole exports (see the wipperman package:
src/audits/wipperman/__init__.py; the audit note: doc/audit_note/dataset/wipperman.md).

It is dispatched by src/run_audit.py from its config's audit: key; this module holds the audit's main().

Usage
-----
    python src/run_audit.py cfg/audit_wipperman.yaml [stage ...]

Stages, in order (all by default): model (copy the trained encoder, its heads and the model-level tables into the
output), fit (score and correct every session), report (report.md and the alignment file), pages (index.html and the
session pages). Run in an environment with PyTorch (CUDA), scikit-learn, pandas and plotly.
"""

import os

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

STAGES = ('model', 'fit', 'report', 'pages')


def main(config, stages=None):
    stages = list(stages or STAGES)
    unknown = set(stages) - set(STAGES)
    if unknown:
        raise SystemExit(f'unknown stages {sorted(unknown)}; choose from {STAGES}')
    from audits.wipperman.settings import load_config
    cfg = load_config(config)
    if 'model' in stages:
        from audits.wipperman.fit import prepare_model
        print(f'model: {prepare_model(cfg)}')
    if 'fit' in stages:
        from audits.wipperman import fit
        fit.run(cfg)
    if 'report' in stages:
        from audits.wipperman import report
        report.write(cfg)
    if 'pages' in stages:
        from audits.wipperman import pages
        pages.write(cfg)
