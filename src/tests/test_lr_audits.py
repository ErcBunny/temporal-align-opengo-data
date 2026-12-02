"""Shared learned L/R configuration, selection and release contracts: python src/tests/test_lr_audits.py."""

import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

import numpy as np
import pandas as pd

from audit_core.lr_refine import ALIGNMENT_MODEL, REFINEMENT_COLUMNS, check_refinement, diagnostics
from audits.imbalansense.score import refinement


def configs():
    from audits.imbalansense.settings import load_config as imbalansense
    from audits.gaitvibe.settings import load_config as gaitvibe
    from audits.wipperman.settings import load_config as wipperman
    return {name: load(ROOT / f'cfg/audit_{name}.yaml') for name, load in
            [('imbalansense', imbalansense), ('gaitvibe', gaitvibe), ('wipperman', wipperman)]}


def test_shared_selection():
    """Every audit's actual settings recover a boundary peak and confirm a peak across a valley."""
    span = 220
    shifts = 10 * np.arange(-span, span + 1)
    gaussian = lambda at, width, height: height * np.exp(-0.5 * ((shifts - at) / width) ** 2)
    arrays = np.zeros((1000, 6))
    arrays[:, 0] = 200+150*np.sin(2*np.pi*np.arange(1000)/60)
    bad = np.zeros(1000, bool)
    timing = dict(start_off_ms=0, end_off_ms=0)

    from audit_core.lr_score import Scorer as ModelScorer
    class Scorer(ModelScorer):
        def __init__(self, curve):
            self.curve = curve
            self.calls = []
            self.T = 768

        def diagnostic(self, L, R, span, cfg, bad=None, center=0, shrink=False, source=None):
            self.calls.append((center, span))
            return super().diagnostic(L, R, span, cfg, bad=bad, center=center, shrink=shrink)

        def score_windows(self, source, window, starts, rows, valid):
            local = np.interp(10*rows, shifts, self.curve)
            return np.where(valid, local[None, :], np.nan)

    configurations = configs()
    # Validate the complete required option set, rather than a coincidentally matching subset.
    from audit_core.lr_refine import refinement_spec
    settings = [{key: cfg[name][key] for key in refinement_spec()} for name, cfg in configurations.items()]
    assert settings[0] == settings[1] == settings[2]
    for name, cfg in configurations.items():
        assert cfg[name]['selection_mode'] == 'simple'
        assert cfg[name]['common_support_radius_ms'] == 300
        with patch('audit_core.lr_score.stride_ms', return_value=1000):
            # Default simple mode: finds peaks across the full +/-common_support_radius_ms directly.
            curve = gaussian(90, 35, .8)
            scorer = Scorer(curve)
            result, around, half = refinement({'ours': scorer}, arrays, arrays, bad, timing,
                                              cfg, cfg[name], {'ours': curve}, span)
            assert result['initial_correction_ms'] == result['correction_ms'] == 90
            assert result['refinement_ms'] == result['refinement_limit_ms'] == 300
            assert result['refinement_status'] == 'common_support' and not scorer.calls
            around('ours', 200)
            around('ours', 200)
            assert scorer.calls == [(200, half)]

            # Legacy adaptive mode via config toggle.
            legacy_opts = dict(cfg[name], selection_mode='legacy')
            scorer = Scorer(curve)
            result, _, _ = refinement({'ours': scorer}, arrays, arrays, bad, timing,
                                      cfg, legacy_opts, {'ours': curve}, span)
            assert result['initial_correction_ms'] == 50 and result['correction_ms'] == 90
            assert result['refinement_status'] == 'expanded' and not scorer.calls
            weak = gaussian(0, 10, .05) + gaussian(180, 20, .8)
            scorer = Scorer(weak)
            result, _, _ = refinement({'ours': scorer}, arrays, arrays, bad, timing,
                                      cfg, legacy_opts, {'ours': weak}, span)
            assert result['correction_ms'] == 180 and result['rescue_status'] == 'accepted'
            assert result['rescue_windows'] == 9 and result['rescue_vote_fraction'] == 1
            assert scorer.calls == []  # Rescue uses its common comparison windows.
    empty = diagnostics(pd.Series({key: np.nan for key in REFINEMENT_COLUMNS}))
    assert all(v is None for v in empty.values())
    for change in [dict(selection_mode='other'), dict(common_support_radius_ms=0), dict(common_support_radius_ms=25),
                   dict(max_refine_ms=45), dict(rescue_vote_fraction=0), dict(stride_fraction=.5)]:
        try:
            check_refinement(dict(settings[0], **change), 10)
        except SystemExit:
            pass
        else:
            raise AssertionError(change)
    print('all three L/R configs: identical options, simple default, legacy toggle, cached local sweeps')


def test_releases():
    """Final corrections, diagnostic fields, calibrated probabilities and pages agree in each release."""
    for name, cfg in configs().items():
        out = ROOT / cfg['paths']['out']
        path = out / f'{name}_alignment.json'
        if not path.exists():
            print(f'{name}: release not available; skipped')
            continue
        align = json.loads(path.read_text())
        key = 'recording' if name == 'imbalansense' else 'take'
        after = pd.read_csv(out / f'{name}_corrected.csv').query("model == 'ours' and when == 'after'").set_index(key)
        assert set(after.index) == set(align['takes'])
        assert all(align['model'][key] == value for key, value in ALIGNMENT_MODEL.items())
        keys = set(cfg[name])
        assert keys <= set(align['settings'][name])
        heads_path = out / 'model/heads.json'
        heads = json.loads(heads_path.read_text())['ours']
        for head, spec in heads.items():
            x = (after[spec['columns']].to_numpy(float) - spec['mean']) / spec['std']
            predicted = 1 / (1 + np.exp(-(x @ np.asarray(spec['coef']) + spec['intercept'])))
            np.testing.assert_allclose(predicted, after['p_' + head], atol=1e-12)
        for take, row in after.iterrows():
            released = align['takes'][take]
            assert released['correction_ms'] == 10 * released['correction_rows'] == row.correction_ms
            assert diagnostics(row) == {key: released.get(key) for key in REFINEMENT_COLUMNS}
            for head in ('platt', 'logit'):
                actual, expected = released['p_desync']['after'][head], row['p_'+head]
                if pd.isna(expected):
                    assert actual is None
                    assert row.n_windows == 0
                else:
                    np.testing.assert_allclose(actual, expected, atol=1e-12)
            assert row.refinement_ms <= row.refinement_limit_ms
            if row.correction_ms != row.initial_correction_ms:
                assert row.score_gain >= cfg[name]['min_score_gain']
        if name == 'gaitvibe':
            row = after.loc['P4/foot_drag']
            expected_init = 90 if cfg[name]['selection_mode'] == 'simple' else 70
            assert row.initial_correction_ms == expected_init and row.correction_ms == 90 and row.best_ms == 0
            page = (out / 'P4/foot_drag.html').read_text()
            assert 'initial correction' in page and 'raw score gain' in page
        print(f'{name}: {len(after)} corrections, diagnostics and head probabilities agree with alignment')


if __name__ == '__main__':
    test_shared_selection()
    test_releases()
