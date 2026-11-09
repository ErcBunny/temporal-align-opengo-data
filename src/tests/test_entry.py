"""The unified audit entry: every config dispatches to its audit's run module, and only to that audit's stages."""

import importlib
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

import run_audit
from audit_core import configspec
from audits import AUDITS


def config_path(name):
    return ROOT / 'cfg' / f'audit_{name}.yaml'


def test_registry_matches_the_configs_and_their_run_modules():
    configs = sorted(path.stem.removeprefix('audit_') for path in (ROOT / 'cfg').glob('audit_*.yaml'))
    assert tuple(configs) == AUDITS
    for name in AUDITS:
        path = config_path(name)
        raw = yaml.safe_load(path.read_text())
        assert raw['audit'] == name
        assert configspec.audit(path) == name
        module = importlib.import_module(f'audits.{name}.run')
        assert isinstance(module.STAGES, tuple)
        assert callable(module.main)


@pytest.mark.parametrize('name', AUDITS)
def test_every_config_loads_through_its_audit(name):
    settings = importlib.import_module(f'audits.{name}.settings')
    settings.load_config(config_path(name))


def test_dispatch_returns_the_audits_module_and_stages():
    name, module, stages = run_audit.job(config_path('gaitvibe'))
    assert (name, module.STAGES, stages) == ('gaitvibe', ('model', 'fit', 'report', 'pages'), module.STAGES)
    assert run_audit.job(config_path('imbalansense'))[2] == (
        'corpus', 'train', 'calibrate', 'evaluate', 'readoff', 'imbalansense', 'report', 'pages')
    assert run_audit.job(config_path('hgom'))[2] == ()
    assert run_audit.job(config_path('prism'))[2] == ()


def test_stage_selection_is_checked_per_audit():
    _, _, stages = run_audit.job(config_path('gaitvibe'), ['fit', 'report'])
    assert stages == ('fit', 'report')
    _, _, stages = run_audit.job(config_path('imbalansense'), ['report', 'pages'])
    assert stages == ('report', 'pages')
    with pytest.raises(SystemExit, match='no stages'):
        run_audit.job(config_path('hgom'), ['fit'])
    with pytest.raises(SystemExit, match='unknown stages'):
        run_audit.job(config_path('gaitvibe'), ['nope'])


def test_config_without_a_valid_audit_key_is_rejected(tmp_path):
    cfg = yaml.safe_load(config_path('prism').read_text())
    for change, match in ((lambda c: c.pop('audit'), 'audit'), (lambda c: c.update(audit='nope'), 'unknown audit'),
                          (lambda c: c.update(audit=7), 'audit')):
        broken = dict(cfg)
        change(broken)
        path = tmp_path / 'config.yaml'
        path.write_text(yaml.safe_dump(broken))
        with pytest.raises(SystemExit, match=match):
            run_audit.job(path)


def test_missing_config_is_rejected(tmp_path):
    with pytest.raises(SystemExit, match='does not exist'):
        run_audit.job(tmp_path / 'missing.yaml')
