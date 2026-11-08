"""Training provenance remains fixed when workspace corpus files or model bundles change."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

from audit_core import lr_audit, lr_snapshot


@pytest.fixture
def bundle(tmp_path):
    corpus, model = tmp_path / 'workspace', tmp_path / 'model'
    corpus.mkdir()
    model.mkdir()
    (corpus / 'example.csv').write_text('subject,take,start,length\ns1,take1,0,300\n')
    np.savez(corpus / 'example.npz', L=np.ones((300, 6)), R=np.ones((300, 6)))
    for name in lr_audit.MODEL_FILES:
        (model / name).write_bytes(name.encode())
    lr_snapshot.capture(model, corpus, ['example'])
    lr_snapshot.bind(model)
    return model, corpus


def test_reports_use_model_snapshot_when_workspace_changes(bundle):
    model, corpus = bundle
    original = (corpus / 'example.csv').read_bytes()
    (corpus / 'example.csv').write_text('subject,take,start,length\ns2,other,0,5\n')
    paths = lr_snapshot.tables(model, fallback=corpus)
    assert paths['example'].read_bytes() == original
    with pytest.raises(ValueError, match='Configured corpus differs'):
        lr_snapshot.verify_inputs(model, corpus, ['example'])


@pytest.mark.parametrize('file', ['best.pt', 'norm.npz', 'heads.json', 'split.csv', 'corpus/example.csv'])
def test_mixed_snapshot_is_rejected(bundle, file):
    model, _ = bundle
    (model / file).write_bytes(b'changed')
    with pytest.raises(ValueError, match='snapshot .* mismatch'):
        lr_snapshot.tables(model)


def test_input_arrays_are_checked_before_calibration(bundle):
    model, corpus = bundle
    lr_snapshot.verify_inputs(model, corpus, ['example'])
    np.savez(corpus / 'example.npz', L=np.zeros((300, 6)), R=np.ones((300, 6)))
    with pytest.raises(ValueError, match='example.npz'):
        lr_snapshot.verify_inputs(model, corpus, ['example'])


def test_training_snapshot_awaits_calibration(bundle):
    model, corpus = bundle
    lr_snapshot.capture(model, corpus, ['example'])
    lr_snapshot.bind(model, heads=False)
    lr_snapshot.verify_inputs(model, corpus, ['example'])
    with pytest.raises(ValueError, match='heads.json is not bound'):
        lr_snapshot.tables(model)
    (model / 'heads.json').write_bytes(b'new calibration')
    lr_snapshot.bind(model)
    assert lr_snapshot.validate(model)['model_sha256']['heads.json'] == lr_snapshot.sha256(model / 'heads.json')


def test_inference_model_copy_carries_the_same_snapshot(bundle, tmp_path):
    model, corpus = bundle
    # A conflicting fallback must never replace the model's own corpus tables.
    (corpus / 'example.csv').write_text('subject,take,start,length\ns2,other,0,5\n')
    cfg = dict(paths=dict(model=str(model), model_corpus=str(corpus), out=str(tmp_path / 'release')))
    copied = lr_audit.copy_model(cfg)
    assert (copied / lr_snapshot.MANIFEST).read_bytes() == (model / lr_snapshot.MANIFEST).read_bytes()
    assert lr_snapshot.tables(copied)['example'].read_bytes() == (model / 'corpus/example.csv').read_bytes()
    assert all((copied / p).read_bytes() == (model / p).read_bytes() for p in lr_audit.MODEL_FILES)


def test_legacy_fallback_is_explicit_and_unverified(bundle):
    model, corpus = bundle
    (model / lr_snapshot.MANIFEST).unlink()
    with pytest.warns(UserWarning, match='unverified training provenance'):
        assert lr_snapshot.tables(model, fallback=corpus) == {'example': corpus / 'example.csv'}


def test_snapshot_contains_only_portable_content_identity(bundle):
    model, _ = bundle
    text = (model / lr_snapshot.MANIFEST).read_text()
    assert str(model.parent) not in text
    data = json.loads(text)
    assert set(data['model_sha256']) == set(lr_snapshot.MODEL_FILES)
