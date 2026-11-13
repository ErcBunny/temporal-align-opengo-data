"""The shared L/R trainer entry: config, stage selection and input preflight without running a stage."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

import train_lr
from lr_train import settings


def test_train_config_selects_the_audited_datasets_used_by_the_corpus():
    cfg = settings.load_config(ROOT / 'cfg/train_lr.yaml')
    assert 'audit' not in cfg
    assert tuple(cfg['corpus']['datasets']) == settings.DATASETS
    for source in cfg['corpus']['datasets'].values():
        assert set(source) == {'data', 'alignment'}
    assert cfg['_channels'] == list(cfg['data']['channels'])
    assert cfg['model']['in_channels'] == len(cfg['_channels'])
    assert train_lr.STAGES == ('corpus', 'train', 'calibrate', 'evaluate', 'readoff')


def test_train_config_must_list_every_audited_training_dataset(tmp_path):
    cfg = yaml.safe_load((ROOT / 'cfg/train_lr.yaml').read_text())
    cfg['corpus']['datasets'].pop('wgpd')
    path = tmp_path / 'train_lr.yaml'
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(SystemExit, match='must list every audited dataset'):
        settings.load_config(path)


def test_missing_audit_inputs_are_reported_together(tmp_path):
    cfg = settings.load_config(ROOT / 'cfg/train_lr.yaml')
    for name in settings.DATASETS:
        data = tmp_path / name
        data.mkdir()
        alignment = tmp_path / f'{name}.json'
        alignment.write_text(json.dumps({'takes': {'subject/take': {}}}))
        cfg['corpus']['datasets'][name] = dict(data=str(data), alignment=str(alignment))
    assert settings.check_audit_inputs(cfg) == {name: 1 for name in settings.DATASETS}

    missing = ['humaps', 'wgpd']
    for name in missing:
        (tmp_path / f'{name}.json').unlink()
    (tmp_path / 'hgom').rmdir()
    with pytest.raises(SystemExit) as error:
        settings.check_audit_inputs(cfg)
    message = str(error.value.code)
    assert 'incomplete inputs' in message and 'hgom' in message
    assert all(name in message for name in missing)


def test_train_corpus_preflight_requires_every_selected_dataset(tmp_path):
    cfg = settings.load_config(ROOT / 'cfg/train_lr.yaml')
    cfg['paths']['corpus'] = str(tmp_path)
    for name in settings.DATASETS[:-1]:
        np.savez(tmp_path / f'{name}.npz', L=np.zeros((1, 6), np.float32), R=np.zeros((1, 6), np.float32))
        (tmp_path / f'{name}.csv').write_text('dataset,subject,take,run,start,length,t0_s\n')
    with pytest.raises(SystemExit) as error:
        settings.check_corpus_files(cfg)
    message = str(error.value.code)
    assert 'incomplete training corpus' in message and settings.DATASETS[-1] in message

    np.savez(tmp_path / f'{settings.DATASETS[-1]}.npz', L=np.zeros((0, 6), np.float32),
             R=np.zeros((0, 6), np.float32))
    (tmp_path / f'{settings.DATASETS[-1]}.csv').write_text('dataset,subject,take,run,start,length,t0_s\n')
    with pytest.raises(SystemExit, match='empty corpus arrays'):
        settings.check_corpus_files(cfg)


def test_unknown_train_stage_is_rejected(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['train_lr.py', str(ROOT / 'cfg/train_lr.yaml'), 'nope'])
    with pytest.raises(SystemExit, match='unknown stages'):
        train_lr.main()


def test_step2motion_take_subject_and_reference_origin():
    from lr_train import corpus
    assert corpus.take_subject('step2motion', '01/S6_250425_10am_1') == '01'
    assert corpus.take_subject('step2motion', '01_2/S6_250425_10am_2') == '01'
    assert corpus.take_subject('hgom', 'P04_S01/Gait_01') == 'P04_S01'
    pairs, origin = corpus.take_pairs('step2motion', {'pairs': {'L_Foot': {}, 'R_Foot': {}}, 'delta_s': 22.22})
    assert origin == {'L_Foot': -22.22, 'R_Foot': -22.22}


def test_step2motion_reader_returns_the_six_open_go_channels():
    from lr_train import corpus
    root = ROOT / 'data/public/step2motion'
    take = dict(file='00/S7_250509_10am.txt')
    if not (root / take['file']).is_file():
        pytest.skip('Step2Motion data unavailable')
    out = corpus.read_step2motion(root, '00/S7_250509_10am', take)
    for foot in ('L_Foot', 'R_Foot'):
        x, fps = out[foot]
        assert x.ndim == 2 and x.shape[1] == 6 and fps == 100.0


def test_split_subjects_does_not_reshuffle_existing_datasets():
    import pandas as pd
    from audit_core.lr_windows import split_subjects
    cfg = dict(data=dict(seed=0, split=dict(val=0.2, test=0.2)))

    def table(datasets):
        return pd.DataFrame([dict(dataset=d, subject=f'{d}{i}') for d in datasets for i in range(5)])

    # 'a' sorts before 'b'/'c': sorted grouping would draw it first and change b/c's RNG consumption.
    before = split_subjects(table(['b', 'c']), cfg)
    after = split_subjects(table(['b', 'c', 'a']), cfg)
    assert {k: v for k, v in after.items() if k[0] in ('b', 'c')} == before
