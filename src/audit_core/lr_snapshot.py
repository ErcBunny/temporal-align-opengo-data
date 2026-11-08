"""Portable training-corpus tables bound to a learned L/R model's content hashes.

Array files remain in the configured corpus workspace; their hashes identify the
training input without copying signal arrays into an audit release.
"""

import hashlib
import json
from pathlib import Path
import re
import shutil
import warnings

MANIFEST = 'training_snapshot.json'
TRAINING_FILES = ('best.pt', 'norm.npz', 'split.csv')
MODEL_FILES = TRAINING_FILES + ('heads.json',)


def sha256(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def capture(model, corpus, datasets):
    """Freeze the loaded training corpus's tables and identify its array inputs."""
    model, corpus = Path(model), Path(corpus)
    target = model / 'corpus'
    target.mkdir(parents=True, exist_ok=True)
    tables = {}
    for name in datasets:
        if not re.fullmatch(r'[a-zA-Z0-9_-]+', name):
            raise ValueError('Invalid training snapshot dataset name')
        source = corpus / f'{name}.csv'
        if source.resolve() != (target / source.name).resolve():
            shutil.copyfile(source, target / source.name)
        tables[name] = dict(csv_sha256=sha256(target / source.name),
                            npz_sha256=sha256(corpus / f'{name}.npz'))
    snapshot = dict(version=1, corpus=tables, model_sha256={})
    (model / MANIFEST).write_text(json.dumps(snapshot, indent=2) + '\n')
    return snapshot


def _read(model):
    model = Path(model)
    snapshot = json.loads((model / MANIFEST).read_text())
    if snapshot.get('version') != 1 or not snapshot.get('corpus'):
        raise ValueError('Unsupported or empty training snapshot')
    for name, item in snapshot['corpus'].items():
        if not re.fullmatch(r'[a-zA-Z0-9_-]+', name):
            raise ValueError('Invalid training snapshot dataset name')
        if sha256(model / 'corpus' / f'{name}.csv') != item['csv_sha256']:
            raise ValueError(f'Training snapshot table mismatch: {name}.csv')
    return snapshot


def bind(model, *, heads=True):
    """Bind a completed training or calibration stage without changing its artifacts."""
    model = Path(model)
    snapshot = _read(model)
    names = MODEL_FILES if heads else TRAINING_FILES
    snapshot['model_sha256'] = {name: sha256(model / name) for name in names}
    (model / MANIFEST).write_text(json.dumps(snapshot, indent=2) + '\n')
    return snapshot


def validate(model, *, heads=True):
    """Reject mixed model/table snapshots; a training-only snapshot awaits calibration."""
    model = Path(model)
    snapshot = _read(model)
    names = MODEL_FILES if heads else TRAINING_FILES
    hashes = snapshot.get('model_sha256', {})
    for name in names:
        if name not in hashes:
            raise ValueError(f'Training snapshot is incomplete: {name} is not bound')
        if sha256(model / name) != hashes[name]:
            raise ValueError(f'Training snapshot model mismatch: {name}')
    return snapshot


def tables(model, *, fallback=None):
    """Use the model's frozen tables, or an explicit unverified legacy fallback."""
    model = Path(model)
    if (model / MANIFEST).exists():
        snapshot = validate(model)
        return {name: model / 'corpus' / f'{name}.csv' for name in snapshot['corpus']}
    warnings.warn('Legacy L/R model has no bound training snapshot; configured corpus tables '
                  'are unverified training provenance.', UserWarning, stacklevel=2)
    root = Path(fallback) if fallback is not None else model / 'corpus'
    paths = {p.stem: p for p in sorted(root.glob('*.csv'))}
    if not paths:
        raise ValueError('No training corpus tables; provide the legacy model corpus or a bound snapshot')
    return paths


def verify_inputs(model, corpus, datasets):
    """Calibration/evaluation must use the bound training corpus, when available."""
    model, corpus = Path(model), Path(corpus)
    if not (model / MANIFEST).exists():
        warnings.warn('Legacy L/R model has no bound training snapshot; calibration corpus '
                      'provenance cannot be verified.', UserWarning, stacklevel=2)
        return
    snapshot = validate(model, heads=False)
    if set(datasets) != set(snapshot['corpus']):
        raise ValueError('Configured datasets do not match the model training snapshot')
    for name, item in snapshot['corpus'].items():
        for suffix in ('csv', 'npz'):
            if sha256(corpus / f'{name}.{suffix}') != item[f'{suffix}_sha256']:
                raise ValueError(f'Configured corpus differs from the model training snapshot: {name}.{suffix}')
