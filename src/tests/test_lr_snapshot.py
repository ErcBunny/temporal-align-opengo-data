"""Saved training inputs remain usable after the workspace corpus changes."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

pytest.importorskip('torch')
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
    import yaml
    from audit_core.opengo import CHANNELS
    cfg = dict(data=dict(grid_ms=10, channels=CHANNELS, window_samples=768, min_window=256),
               session=dict(span_ms=200),
               model=dict(backbone='cnn', in_channels=6, hidden=4, depth=1, proj_dim=4, pred_dim=4, momentum=.99, temperature=.2))
    (model/'config.yaml').write_text(yaml.safe_dump(cfg))
    import torch
    from audit_core.lr_model import MoCoV3
    torch.save({'model': MoCoV3(cfg).state_dict()}, model/'best.pt')
    np.savez(model/'norm.npz', mean=np.zeros(6), std=np.ones(6))
    head = dict(columns=['s0'], mean=[0.], std=[1.], coef=[1.], intercept=0.)
    (model/'heads.json').write_text(json.dumps({'ours': dict(platt=head, logit=head)}))
    lr_snapshot.capture(model, corpus, ['example'])
    return model, corpus


def test_reports_use_model_snapshot_when_workspace_changes(bundle):
    model, corpus = bundle
    original = (corpus / 'example.csv').read_bytes()
    (corpus / 'example.csv').write_text('subject,take,start,length\ns2,other,0,5\n')
    paths = lr_snapshot.tables(model, fallback=corpus)
    assert paths['example'].read_bytes() == original








def test_inference_model_copy_carries_the_same_snapshot(bundle, tmp_path):
    model, corpus = bundle
    (corpus / 'example.csv').write_text('subject,take,start,length\ns2,other,0,5\n')
    import yaml
    cfg = dict(paths=dict(model=str(model), out=str(tmp_path/'release')),
               data=yaml.safe_load((model/'config.yaml').read_text())['data'])
    copied = lr_audit.copy_model(cfg)
    assert lr_snapshot.tables(copied)['example'].read_bytes() == (model / 'corpus/example.csv').read_bytes()
    assert all((copied / p).read_bytes() == (model / p).read_bytes() for p in lr_audit.MODEL_FILES if p != 'config.yaml')
    assert yaml.safe_load((copied/'config.yaml').read_text())['data'] == cfg['data']






@pytest.mark.parametrize('field', ['channels', 'grid_ms', 'window_samples'])
def test_shared_model_contract_rejects_input_mismatch(bundle, field):
    import copy
    import yaml
    model, _ = bundle
    cfg = yaml.safe_load((model/'config.yaml').read_text())
    cfg = copy.deepcopy(cfg)
    cfg['data'][field] = list(reversed(cfg['data'][field])) if field == 'channels' else cfg['data'][field]+1
    with pytest.raises(SystemExit, match='must match'):
        lr_audit.validate_model(cfg,model)


def test_shared_model_contract_rejects_session_span_mismatch(bundle):
    import copy
    import yaml
    model, _ = bundle
    cfg = copy.deepcopy(yaml.safe_load((model / 'config.yaml').read_text()))
    cfg['session']['span_ms'] += 20
    with pytest.raises(SystemExit, match='session.span_ms must match'):
        lr_audit.validate_model(cfg, model)


def test_shared_model_contract_checks_actual_checkpoint(bundle):
    import torch
    import yaml
    model,_ = bundle
    cfg = yaml.safe_load((model/'config.yaml').read_text())
    state = torch.load(model/'best.pt',weights_only=True)
    state['model']['backbone_q.net.0.weight'] = torch.zeros((4,5,7))
    torch.save(state,model/'best.pt')
    with pytest.raises(SystemExit,match='checkpoint'):
        lr_audit.validate_model(cfg,model)


def test_frozen_arrays_survive_workspace_rebuild(bundle):
    model, corpus=bundle
    expected=(model/'corpus/example.npz').read_bytes()
    np.savez(corpus/'example.npz',L=np.zeros((2,6)),R=np.zeros((2,6)))
    (corpus/'example.csv').write_text('changed')
    paths=lr_snapshot.frozen_paths(model,['example'])
    assert paths['example']['npz'].read_bytes()==expected
    from lr_train import corpus as loader
    cfg=dict(paths=dict(corpus=str(corpus)),corpus=dict(datasets={'example':{}}))
    data=loader.load(cfg,frozen_model=model)
    assert data['example'][0].shape==(300,6)












def test_calibration_reads_the_saved_split(tmp_path):
    import pandas as pd
    from lr_train import calibrate
    pd.DataFrame([dict(dataset='b', subject='b1', split='test'),
                  dict(dataset='b', subject='b2', split='train')]).to_csv(tmp_path / 'split.csv', index=False)
    table = pd.DataFrame([dict(dataset='b', subject='b1'), dict(dataset='b', subject='b2')])
    assert calibrate.saved_split(tmp_path, table) == {('b', 'b1'): 'test', ('b', 'b2'): 'train'}
    with pytest.raises(SystemExit, match='does not cover'):
        calibrate.saved_split(tmp_path, pd.DataFrame([dict(dataset='b', subject='b3')]))


def test_calibration_requires_saved_arrays_even_when_workspace_has_arrays(bundle):
    model, corpus = bundle
    (model/'corpus/example.npz').unlink()
    assert (corpus/'example.npz').is_file()
    with pytest.raises(ValueError, match='Saved training inputs unavailable: example.npz'):
        lr_snapshot.frozen_paths(model, ['example'])
    assert 'Training arrays are not included' in lr_snapshot.availability_description(model)
