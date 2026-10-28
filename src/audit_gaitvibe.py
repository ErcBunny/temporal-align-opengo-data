"""Audit GaitVibe's left/right (L/R) insole sync: the L/R alignment encoder and the P(desync) heads of the
ImbalanSense audit applied to GaitVibe's Stage 2 OpenGo insole text exports (see the gaitvibe package:
src/audits/gaitvibe/__init__.py; the audit note: doc/audit_note/dataset/gaitvibe.md).

Usage
-----
    python src/audit_gaitvibe.py cfg/audit_gaitvibe.yaml [stage ...]

Stages, in order (all by default): model (copy the trained encoder, its heads and the model-level tables into the
output), fit (score and correct every session), report (report.md and the alignment file), pages (index.html and the
session pages). Run in an environment with PyTorch (CUDA), scikit-learn, pandas and plotly.
"""

import os
import sys

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

STAGES = ['model', 'fit', 'report', 'pages']


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    stages = sys.argv[2:] or STAGES
    unknown = set(stages) - set(STAGES)
    if unknown:
        raise SystemExit(f'unknown stages {sorted(unknown)}; choose from {STAGES}')
    from audits.gaitvibe.settings import load_config
    cfg = load_config(sys.argv[1])
    if 'model' in stages:
        from audits.gaitvibe.fit import prepare_model
        print(f'model: {prepare_model(cfg)}')
    if 'fit' in stages:
        from audits.gaitvibe import fit
        fit.run(cfg)
    if 'report' in stages:
        from audits.gaitvibe import report
        report.write(cfg)
    if 'pages' in stages:
        from audits.gaitvibe import pages
        pages.write(cfg)


if __name__ == '__main__':
    main()
