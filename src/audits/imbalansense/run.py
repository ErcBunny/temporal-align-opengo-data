"""Audit ImbalanSense's left/right sync: the shared learned L/R sync score applied to ImbalanSense (the imbalansense
package: src/audits/imbalansense/__init__.py). The model is prepared by the standalone trainer (src/train_lr.py,
cfg/train_lr.yaml) and copied here; this audit never trains or recalibrates.

It is dispatched by src/run_audit.py from its config's audit: key; this module holds the audit's main().

Usage
-----
    python src/run_audit.py cfg/audit_imbalansense.yaml [stage ...]

Stages, in order (all by default): model (copy the trained encoder, its heads and the model-level tables into the
output), fit (score and correct every recording), report (report.md and the alignment file), pages (index.html and
the recording pages). Run in an environment with PyTorch (CUDA), scikit-learn, pandas, h5py and plotly.
"""

import os

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

STAGES = ('model', 'fit', 'report', 'pages')


def main(config, stages=None):
    stages = list(stages or STAGES)
    unknown = set(stages) - set(STAGES)
    if unknown:
        raise SystemExit(f'unknown stages {sorted(unknown)}; choose from {STAGES}')
    from audits.imbalansense.settings import load_config
    cfg = load_config(config)
    if 'model' in stages:
        from audits.imbalansense.fit import prepare_model
        print(f'model: {prepare_model(cfg)}')
    if 'fit' in stages:
        from audits.imbalansense import fit
        fit.run(cfg)
    if 'report' in stages:
        from audits.imbalansense import report
        report.write(cfg)
    if 'pages' in stages:
        from audits.imbalansense import pages
        pages.write(cfg)
