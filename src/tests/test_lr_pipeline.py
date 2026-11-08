"""Learned-audit inference contracts without requiring a trained checkpoint."""

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

from audit_core import lr_audit, lr_score


class Scorer:
    def __init__(self):
        self.calls = []

    def curves(self, left, right, span, cfg, bad=None, center=0, shrink=False):
        kind = int(left[0, 1])
        self.calls.append((kind, span, center))
        if kind == 2 or (kind == 1 and span == 220):
            return None, np.array([], int)
        shifts = (center + np.arange(-span, span + 1)) * cfg['data']['grid_ms']
        curve = .1 + .7 * np.exp(-.5 * ((shifts - 90) / 35) ** 2)
        return np.tile(curve, (9, 1)), np.arange(9)


def read(kind):
    values = np.zeros((1200, 6))
    values[0, 1] = kind
    info = dict(take=f'synthetic/{kind}', subject='synthetic', condition=f'case{kind}',
                duration_s=12., timing='both ends agree', start_off_ms=0., end_off_ms=0.,
                span_diff_ms=0., gap_rows_l=0, gap_rows_r=0, omitted_rows=0, long_gap_rows=0)
    return values, values.copy(), np.zeros(len(values), bool), info


@pytest.mark.parametrize('dataset', ['gaitvibe', 'wipperman', 'imbalansense'])
def test_shared_sweep_refinement_and_tables(dataset, monkeypatch, tmp_path):
    module = importlib.import_module(f'audits.{dataset}.settings')
    cfg = module.load_config(ROOT / f'cfg/audit_{dataset}.yaml')
    monkeypatch.setattr(lr_score, 'stride_ms', lambda *args: 1000.)
    scorer = Scorer()
    scores = lr_audit.score_recordings([0, 1, 2], read, cfg, {'ours': scorer}, cfg[dataset],
        220, [-200, 0, 200], metadata=lr_audit.session_metadata, short_sweep=dataset == 'wipperman')
    # Candidate-centred local sweeps may succeed even when the wide sweep fails.
    expected_ids = ['synthetic/0', 'synthetic/1']
    after = [row for row in scores.corrected if row['when'] == 'after']
    assert [row['take'] for row in after] == expected_ids
    for row in after:
        assert row['initial_correction_ms'] == 50
        assert row['correction_ms'] == 90 and row['correction_rows'] == 9
        assert row['refinement_status'] == 'expanded'
        assert row['n_windows'] == 1  # Existing local-summary convention, not the sweep-window count.
    if dataset == 'wipperman':
        curve = scores.curves['ours'][1]
        assert np.isnan(curve[:180]).all() and np.isfinite(curve[180:261]).all()
        assert (1, 40, 0) in scorer.calls
    else:
        assert np.isnan(scores.curves['ours'][1]).all()
        assert [r['n_windows'] for r in scores.rows if r['take'] == 'synthetic/1'] == [0]
    assert np.isnan(scores.curves['ours'][2]).all()

    head = dict(columns=['s0'], mean=[0.], std=[1.], coef=[-2.], intercept=1.)
    frame, corrected = lr_audit.write_scores(tmp_path, dataset, scores, cfg,
        {'ours': dict(platt=head, logit=head)}, 220,
        columns=lr_audit.DATA_COLUMNS, corrected_columns=lr_audit.CORRECTED_COLUMNS)
    assert list(frame) == lr_audit.DATA_COLUMNS
    assert list(corrected) == lr_audit.CORRECTED_COLUMNS
    scored = frame[frame['n_windows'] > 0]
    assert (scored['n_windows'] == 9).all()
    np.testing.assert_allclose(scored['p_logit'], 1 / (1 + np.exp(-(-2 * scored['s0'] + 1))))
    assert frame.loc[frame['take'] == 'synthetic/2', 'p_logit'].isna().all()
    np.testing.assert_equal(np.load(tmp_path / f'{dataset}_curves.npz')['take'], scores.ids)
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / f'{dataset}.csv'), frame, check_dtype=False)


def test_shared_helpers_keep_compatibility_imports():
    from audits.imbalansense.score import Scorer as old_scorer
    from audits.imbalansense.encoder import MoCoV3 as old_model
    from audits.imbalansense.windows import ContrastiveWindows as old_windows
    from audit_core.lr_model import MoCoV3
    from audit_core.lr_windows import ContrastiveWindows
    assert old_scorer is lr_score.Scorer
    assert old_model is MoCoV3
    assert old_windows is ContrastiveWindows


def test_release_projection_preserves_unscored_recording():
    """A missing after row remains explicit, and a genuine zero probability stays zero."""
    import json
    from audit_core.lr_refine import REFINEMENT_COLUMNS
    from audit_core.lr_report import recording_takes
    row = dict(take='subject/unscored', subject='subject', condition='unscored', duration_s=3.,
               timing='both ends agree', start_off_ms=0., span_diff_ms=0., end_off_ms=0.,
               gap_rows_l=0, gap_rows_r=0, omitted_rows=2, long_gap_rows=10,
               correction_ms=np.nan, correction_rows=np.nan, candidate=np.nan,
               when='before', p_platt=0., p_logit=np.nan,
               **{key: np.nan for key in REFINEMENT_COLUMNS})
    result = recording_takes(pd.DataFrame([row]), {'subject/unscored': 'unscored.txt'})
    take = result['subject/unscored']
    assert take['correction_rows'] is None and take['candidate'] is None
    assert take['p_desync'] == dict(before=dict(platt=0., logit=None), after=None)
    assert take['file'] == 'unscored.txt' and take['omitted_rows'] == 2
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize('dataset', ['gaitvibe', 'wipperman'])
@pytest.mark.parametrize('invalid', ['unknown', 'channels', 'refinement'])
def test_inference_config_still_rejects_invalid_input(dataset, invalid, tmp_path):
    import yaml
    settings = importlib.import_module(f'audits.{dataset}.settings')
    cfg = yaml.safe_load((ROOT / f'cfg/audit_{dataset}.yaml').read_text())
    if invalid == 'unknown':
        cfg[dataset]['unknown'] = 0
    elif invalid == 'channels':
        cfg['data']['channels'] = list(reversed(cfg['data']['channels']))
    else:
        cfg[dataset]['max_refine_ms'] = 0
    path = tmp_path / 'invalid.yaml'
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(SystemExit):
        settings.load_config(path)


def test_checkpoint_and_batched_scores_match_direct_encoder(tmp_path):
    """Moving the model preserves checkpoint keys, normalization and window scores."""
    import torch
    import yaml
    from audit_core.lr_model import MoCoV3, NormStats
    cfg = dict(data=dict(channels=['force', 'ax', 'ay', 'az', 'cx', 'cy'], grid_ms=10,
                         window_samples=64, min_window=32),
               model=dict(backbone='cnn', in_channels=6, hidden=8, depth=2, proj_dim=4,
                          pred_dim=8, momentum=.99, temperature=.1),
               activity=dict(min_force_std_n=0., min_onsets=0), session=dict(n_windows=3))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        model = MoCoV3(cfg).eval()
    torch.save({'model': model.state_dict()}, tmp_path / 'best.pt')
    NormStats(np.arange(6.) / 10, np.ones(6) * 2).save(tmp_path / 'norm.npz')
    (tmp_path / 'config.yaml').write_text(yaml.safe_dump(cfg))
    scorer = lr_score.Scorer(tmp_path, device='cpu')
    assert list(scorer.model.state_dict()) == list(model.state_dict())
    rng = np.random.default_rng(73)
    left, right = rng.normal(size=(2, 240, 6))
    curves, starts = scorer.curves(left, right, 2, cfg)
    norm = scorer.norm
    with torch.no_grad():
        for i, start in enumerate(starts):
            query = torch.from_numpy(norm.apply(left[start:start + 64]).astype(np.float32).T[None])
            q = model.query_seq(query)
            for j, shift in enumerate(range(-2, 3)):
                key = torch.from_numpy(norm.apply(right[start + shift:start + shift + 64]).astype(np.float32).T[None])
                expected = (q * model.key_seq(key)).sum(dim=1).mean().item()
                assert curves[i, j] == pytest.approx(expected, abs=1e-6)
