"""Run one dataset audit: the single entry point of all audits, selected by the audit: key of its YAML config.

Every audit has one strict config, cfg/audit_<dataset>.yaml: every setting is in it, and its top-level audit: key
names the audit (audits.AUDITS) whose run.py runs. Relative paths in the config are relative to the repository
root.

Usage
-----
    python src/run_audit.py cfg/audit_hgom.yaml
    python src/run_audit.py cfg/audit_gaitvibe.yaml [stage ...]
    python src/train_lr.py cfg/train_lr.yaml [stage ...]   # the shared model, before the L/R audits

The configs, one per audit: cfg/audit_<dataset>.yaml for castellaz, gaitvibe, hgom, humaps, imbalansense, kedl,
prism, step2motion, underpressure, wgpd, whip and wipperman. The stages of an audit run in order, all by default:
GaitVibe, ImbalanSense and Wipperman take model, fit, report and pages. The other audits have none and run in one go.
The learned L/R model these three apply is prepared separately by src/train_lr.py (cfg/train_lr.yaml); the audits
never train it.

An audit's usage, serving and page details are in its src/audits/<dataset>/run.py (run by this script; its modules
in reading order) and its audit note doc/audit_note/dataset/<dataset>.md. Run in an environment with the audit's
dependencies: PyTorch (CUDA), scikit-learn, pandas, h5py and plotly for the learned L/R audits (gaitvibe,
imbalansense, wipperman) and the trainer (src/train_lr.py), plotly and the dataset readers for the others.
"""

import os

# The audits run their takes in parallel processes; multithreaded BLAS inside each would oversubscribe the CPUs.
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import argparse
import importlib
from pathlib import Path

from audit_core import configspec

from audits import AUDITS


def job(config, stages=()):
    """(audit name, run module, stages to run) of the config at ``config``: the audit its audit: key names, the
    module that runs it and ``stages`` in order (all of the audit's stages when none: its stages in order; an audit
    without stages ignores them)."""
    try:
        name = configspec.audit(config)
    except FileNotFoundError:
        raise SystemExit(f'config: {config} does not exist')
    if name not in AUDITS:
        raise SystemExit(f'config: {config}: unknown audit {name!r}; choose one of {", ".join(AUDITS)}')
    module = importlib.import_module(f'audits.{name}.run')
    if stages and not module.STAGES:
        raise SystemExit(f'audit {name} has no stages; give only its config')
    unknown = set(stages) - set(module.STAGES)
    if unknown:
        raise SystemExit(f'audit {name}: unknown stages {sorted(unknown)}; choose from {list(module.STAGES)} or none')
    return name, module, tuple(stages) or module.STAGES


def main():
    parser = argparse.ArgumentParser(
        description='Run one dataset audit: its config names it (the top-level audit: key) and holds every setting.')
    parser.add_argument('config', type=Path,
                        help='YAML config with every setting and the audit: key (e.g. cfg/audit_hgom.yaml)')
    parser.add_argument('stages', nargs='*', metavar='stage',
                        help='stages to run, in order (default: all; only the audits with stages take them)')
    args = parser.parse_args()
    _, module, stages = job(args.config, args.stages)
    if module.STAGES:
        module.main(args.config, stages)
    else:
        module.main(args.config)


if __name__ == '__main__':
    main()
