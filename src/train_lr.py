"""Prepare the shared learned L/R model: corpus, encoder training, calibrated heads and held-out evaluation.

The training corpus is built from the audit deliverables of the datasets selected in cfg/train_lr.yaml: each
dataset's alignment file (produced by its own audit) and its raw data root. If any selected dataset's inputs are
missing, unreadable or empty, the trainer lists them and exits before starting a costly stage.

Usage
-----
    python src/train_lr.py cfg/train_lr.yaml [stage ...]

Stages, in order (all by default): corpus (rebuild the positive corpus from the selected datasets' audits), train
(the MoCo v3 encoder), calibrate (fit the P(desync) heads on held-out validation subjects), evaluate (held-out test
sessions) and readoff (injected shifts read off a session's curve against the session actually shifted). The model
bundle is written to paths.out; the inference audits (ImbalanSense, GaitVibe, Wipperman) copy it and never retrain.

Run in an environment with PyTorch (CUDA), scikit-learn, pandas and h5py.
"""

import os

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import argparse
from pathlib import Path

from lr_train import settings

STAGES = ('corpus', 'train', 'calibrate', 'evaluate', 'readoff')
MODEL_STAGES = STAGES[1:]


def main():
    parser = argparse.ArgumentParser(description='Prepare the shared learned L/R model from audited datasets.')
    parser.add_argument('config', type=Path,
                        help='YAML config selecting the audited datasets and every training setting '
                             '(e.g. cfg/train_lr.yaml)')
    parser.add_argument('stages', nargs='*', metavar='stage',
                        help=f'stages to run, in order (default: all; choose from {list(STAGES)})')
    args = parser.parse_args()
    if not args.config.is_file():
        raise SystemExit(f'train_lr: config {args.config} does not exist')
    stages = list(args.stages or STAGES)
    unknown = set(stages) - set(STAGES)
    if unknown:
        raise SystemExit(f'train_lr: unknown stages {sorted(unknown)}; choose from {list(STAGES)} or none')
    cfg = settings.load_config(args.config)

    if 'corpus' in stages:
        counts = settings.check_audit_inputs(cfg)
        print('training inputs: ' + ', '.join(f'{name} ({counts[name]} takes)' for name in cfg['corpus']['datasets']),
              flush=True)
        from lr_train import corpus
        corpus.build(cfg)
        print(f'corpus: {settings.resolve(cfg["paths"]["corpus"])}', flush=True)
    if 'train' in stages:
        settings.check_corpus_files(cfg)
        from lr_train import train
        train.train(cfg, args.config)
    if 'calibrate' in stages:
        settings.check_model_files(cfg, ('config.yaml', 'best.pt', 'norm.npz'), 'calibrate')
        settings.check_saved_corpus(cfg, 'calibrate')
        from lr_train import calibrate
        calibrate.run(cfg)
    if 'evaluate' in stages:
        settings.check_model_files(cfg, ('config.yaml', 'heads.json', 'curves_test.npz', 'features_test.csv'),
                                   'evaluate')
        from lr_train import calibrate
        calibrate.evaluate(cfg)
    if 'readoff' in stages:
        settings.check_model_files(cfg, ('config.yaml', 'heads.json', 'curves_test.npz'), 'readoff')
        from lr_train import calibrate
        calibrate.readoff_check(cfg)
    if any(stage in stages for stage in MODEL_STAGES):
        print(f'model bundle: {settings.resolve(cfg["paths"]["out"])}', flush=True)


if __name__ == '__main__':
    main()
