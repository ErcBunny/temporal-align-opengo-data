"""Save the training tables and arrays needed for later model calibration.

Inference only needs the checkpoint, normalization and calibrated heads. A model
bundle may lack saved training arrays; current corpus files cannot replace them.
"""

from pathlib import Path
import re
import shutil


def capture(model, corpus, datasets):
    """Copy actual training inputs alongside a newly trained model."""
    model, corpus = Path(model), Path(corpus)
    target = model / 'corpus'
    target.mkdir(parents=True, exist_ok=True)
    names = list(datasets)
    if any(not re.fullmatch(r'[a-zA-Z0-9_-]+', name) for name in names):
        raise ValueError('Invalid training dataset name')
    for name in names:
        for suffix in ('csv', 'npz'):
            source, dest = corpus/f'{name}.{suffix}', target/f'{name}.{suffix}'
            if source.resolve() != dest.resolve():
                shutil.copyfile(source, dest)
    for path in target.iterdir():
        if path.suffix in ('.csv', '.npz') and path.stem not in names:
            path.unlink()


def tables(model, *, fallback=None):
    """Prefer saved model tables; allow an explicit source for reports."""
    paths = {p.stem: p for p in sorted((Path(model)/'corpus').glob('*.csv'))}
    if not paths and fallback is not None:
        paths = {p.stem: p for p in sorted(Path(fallback).glob('*.csv'))}
    if not paths:
        raise ValueError('No training corpus tables available for the model report')
    return paths


def frozen_paths(model, datasets):
    """Read saved model inputs; never substitute the current training workspace."""
    root = Path(model)/'corpus'
    paths = {name: {suffix: root/f'{name}.{suffix}' for suffix in ('csv', 'npz')}
             for name in datasets}
    missing = [p.name for files in paths.values() for p in files.values() if not p.is_file()]
    if missing:
        raise ValueError('Saved training inputs unavailable: ' + ', '.join(missing) +
                         '. Calibration requires the original model training arrays; '
                         'keep the existing heads or train a new model with saved inputs.')
    return paths


def availability_description(model):
    root = Path(model)/'corpus'
    saved = sorted(root.glob('*.csv'))
    if not saved or any(not p.with_suffix('.npz').is_file() for p in saved):
        return ('Training arrays are not included in this model bundle. Calibration and held-out evaluation '
                'cannot be reproduced from a newly built corpus. The checkpoint, '
                'normalization and calibrated heads are used unchanged for inference.')
    return 'Training tables and arrays are saved with the model and used for calibration.'
