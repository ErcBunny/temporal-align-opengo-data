"""Raw Wipperman reader, inference outputs and inference support: python src/tests/test_wipperman.py."""

import json
import os
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

import numpy as np
import pytest

from audits.wipperman.data import inventory, parse, read, take_of, txt_columns

DATA = ROOT / 'data/public/wipperman_digital_wearable_insole_ML'
RELEASE_ROOT = Path(os.environ.get('AUDIT_LR_RELEASE_ROOT', ROOT / 'audit_ws'))
OUT = RELEASE_ROOT / 'wipperman'


def test_reader():
    """All bilateral exports: timestamps, trim, gaps, input units and subject identities independently checked."""
    if not DATA.exists():
        pytest.skip('Wipperman raw data unavailable')
    files, excluded = inventory(DATA)
    assert len(files) == 828 and len(excluded) == 3
    assert {t['take'] for t in excluded} == {'HC_12/01_n', 'HC_14/11_n', 'HC_17/07_f'}
    assert len({take_of(p) for p in files}) == len(files)
    counts, durations, omitted, gaps = Counter(), [], 0, 0
    for path in files:
        L, R, bad, info = read(path, 5)
        df, _ = parse(path)
        frame = np.rint((df['time'].to_numpy() - df['time'].iloc[0]) * 100).astype(int)
        raw = {}
        for side in ('left', 'right'):
            raw[side] = np.full((frame[-1] + 1, 6), np.nan)
            raw[side][frame] = df[txt_columns(side)].to_numpy(float)
        has = {s: np.isfinite(v).all(axis=1) for s, v in raw.items()}
        first = {s: np.flatnonzero(v)[0] for s, v in has.items()}
        last = {s: np.flatnonzero(v)[-1] for s, v in has.items()}
        a, b = max(first.values()), min(last.values()) + 1
        assert L.shape == R.shape == (b - a, 6) and bad.shape == (b - a, 2)
        assert np.isfinite(L).all() and np.isfinite(R).all()
        assert info['take'] == take_of(path) and DATA / info['file'] == path
        assert info['start_off_ms'] == 10 * (first['right'] - first['left'])
        assert info['end_off_ms'] == 10 * (last['right'] - last['left'])
        assert info['omitted_rows'] == frame[-1] + 1 - len(df)
        assert info['long_gap_rows'] == bad.any(axis=1).sum()
        assert info['trim_frame'] == a and np.isclose(info['duration_s'], (b - a) / 100)
        for side, got in (('left', L), ('right', R)):
            present = has[side][a:b] & ~bad[:, 0 if side == 'left' else 1]
            np.testing.assert_array_equal(got[present], raw[side][a:b][present])
            assert np.max(np.abs(got[:, 4:])) <= 0.5, 'CoP already contains fractions despite [%] header'
        counts[info['subject'].split('_')[0]] += 1
        durations.append(info['duration_s'])
        omitted += info['omitted_rows']
        gaps += info['long_gap_rows']
    assert counts == {'HC': 770, 'OA': 58}
    assert np.isclose(sum(durations) / 3600, 7.610008333333333)
    assert omitted == 467 and gaps == 2398
    print(f'reader: {len(files)} bilateral exports, {len(excluded)} excluded, {sum(durations) / 3600:.2f} h')




def test_inference_release():
    """Inference scores and window support, including recordings too short for the full wide sweep."""
    if not (OUT / 'wipperman_alignment.json').exists():
        pytest.skip('Wipperman release unavailable; select a batch with AUDIT_LR_RELEASE_ROOT')
    import pandas as pd
    align = json.loads((OUT / 'wipperman_alignment.json').read_text())
    assert len(align['takes']) == 828 and len(align['excluded']) == 3
    assert align['sources'] and align['coverage']['streams'] and align['caveats']['items']
    z = np.load(OUT / 'wipperman_curves.npz')
    d0 = pd.read_csv(OUT / 'wipperman.csv').query('shift_ms == 0').set_index('take')
    short = 0
    for i, take in enumerate(z['take']):
        row, t = d0.loc[take], align['takes'][str(take)]
        assert (OUT / t['subject'] / f'{t["condition"]}.html').exists()
        if row['n_windows'] > 0:
            cv, span = z['ours'][i], int(z['span'])
            assert np.isfinite(cv[span - 40:span + 41]).all()
            assert 0 <= row['p_logit'] <= 1 and 0 <= row['p_platt'] <= 1
            if t['duration_s'] < 6.96:
                short += 1
                assert np.isnan(cv[:span - 40]).all(), 'unsearched shifts must not be fabricated'
        c = t['correction_rows']
        assert c is None or t['correction_ms'] == 10 * c
    assert short > 0, 'short-recording fallback was not exercised'
    print(f'inference release: all pages, {short} short recording(s) scored')


def test_correction_release():
    """The final release is self-contained: table, alignment, heads and algorithm diagnostics agree."""
    if not (OUT / 'wipperman_alignment.json').exists():
        pytest.skip('Wipperman release unavailable; select a batch with AUDIT_LR_RELEASE_ROOT')
    import pandas as pd
    d = pd.read_csv(OUT / 'wipperman_corrected.csv').query("when == 'after'").set_index('take')
    align = json.loads((OUT / 'wipperman_alignment.json').read_text())
    options = align['settings']['wipperman']
    heads = json.loads((OUT / 'model/heads.json').read_text())['ours']
    assert set(d.index) == set(align['takes'])
    for head, spec in heads.items():
        x = (d[spec['columns']].to_numpy(float) - spec['mean']) / spec['std']
        predicted = 1 / (1 + np.exp(-(x @ np.asarray(spec['coef']) + spec['intercept'])))
        np.testing.assert_allclose(predicted, d['p_' + head], atol=1e-12)
    for take, row in d.iterrows():
        released = align['takes'][take]
        assert released['correction_rows'] * 10 == released['correction_ms'] == row.correction_ms
        for head in ('logit', 'platt'):
            actual, expected = released['p_desync']['after'][head], row['p_'+head]
            if pd.isna(expected):
                assert actual is None
                assert row.n_windows == 0
            else:
                np.testing.assert_allclose(actual, expected, atol=1e-12)
        assert row.refinement_ms <= row.refinement_limit_ms
        if row.correction_ms != row.initial_correction_ms:
            assert row.score_gain >= options['min_score_gain']
        if row.rescue_status == 'accepted':
            assert row.rescue_windows >= options['rescue_min_windows']
            assert row.rescue_vote_fraction >= options['rescue_vote_fraction']
            assert row.rescue_score >= options['rescue_min_score']
    expected_flags = set(d.index[(d.p_logit >= 0.5) | (d.p_platt >= 0.5)])
    released_flags = next((set(c['takes']) for c in align['caveats']['items']
                           if c['what'] == 'still out of sync after the correction'), set())
    assert released_flags == expected_flags, 'flags must follow the released calibrated probabilities'




if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q', *sys.argv[1:]]))
