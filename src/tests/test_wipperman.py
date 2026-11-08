"""Raw Wipperman reader, inference outputs and unchanged model provenance: python src/tests/test_wipperman.py."""

import hashlib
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

# Versioned expectations; generic release contracts are tested for every model.
KNOWN_MODEL_HASHES = {
    'best.pt': 'cc64621271460047a9a82fe7c14dff66dd052641613d2264614d4c80ffb6f52f',
    'norm.npz': 'a73c0bc9dd2338505bfd3a393761691354332dbb3034af958609c6a4392ca1e0',
    'heads.json': 'debb92e70b3b9362511b5c10983c6585c150279e2a76e12e30df55cc37773e6a',
}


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
        assert L.shape == R.shape == (b - a, 6) and bad.shape == (b - a,)
        assert np.isfinite(L).all() and np.isfinite(R).all()
        assert info['take'] == take_of(path) and DATA / info['file'] == path
        assert info['start_off_ms'] == 10 * (first['right'] - first['left'])
        assert info['end_off_ms'] == 10 * (last['right'] - last['left'])
        assert info['omitted_rows'] == frame[-1] + 1 - len(df)
        assert info['long_gap_rows'] == bad.sum()
        assert info['trim_frame'] == a and np.isclose(info['duration_s'], (b - a) / 100)
        for side, got in (('left', L), ('right', R)):
            present = has[side][a:b] & ~bad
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


def test_portable_provenance():
    """Republishing a legacy manifest removes its local path without changing model identity or hashes."""
    from audits.wipperman.report import model_provenance
    from audits.wipperman.settings import MODEL_SOURCE
    with TemporaryDirectory() as directory:
        out = Path(directory)
        (out / 'model').mkdir()
        path = out / 'model/provenance.json'
        original = dict(source=str(out), training=False, calibration=False, sha256={'best.pt': 'a' * 64})
        path.write_text(json.dumps(original))
        expected = dict(original, source=MODEL_SOURCE)
        assert model_provenance(out) == expected
        assert json.loads(path.read_text()) == expected
        assert str(out) not in path.read_text()
        assert model_provenance(out) == expected


def test_inference_release():
    """Inference-only provenance and score support, including recordings too short for the full wide sweep."""
    if not (OUT / 'wipperman_alignment.json').exists():
        pytest.skip('Wipperman release unavailable; select a batch with AUDIT_LR_RELEASE_ROOT')
    import pandas as pd
    manifest = json.loads((OUT / 'model/provenance.json').read_text())
    from audits.wipperman.settings import MODEL_SOURCE
    assert manifest['source'] == MODEL_SOURCE
    assert manifest['training'] is False and manifest['calibration'] is False
    for name, digest in manifest['sha256'].items():
        assert hashlib.sha256((OUT / 'model' / name).read_bytes()).hexdigest() == digest
        source = RELEASE_ROOT / 'imbalansense' / name
        if source.exists():
            assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
    align = json.loads((OUT / 'wipperman_alignment.json').read_text())
    assert align['provenance'] == manifest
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
    print(f'inference release: unchanged model hashes, 828 pages, {short} short recording(s) scored')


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
        np.testing.assert_allclose([released['p_desync']['after'][h] for h in ('logit', 'platt')],
                                   [row.p_logit, row.p_platt], atol=1e-12)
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


def test_known_model_correction_regressions():
    """Specific take expectations belong to one explicitly identified model release."""
    if not (OUT / 'wipperman_alignment.json').exists():
        pytest.skip('Wipperman release unavailable; select a batch with AUDIT_LR_RELEASE_ROOT')
    import pandas as pd
    known = KNOWN_MODEL_HASHES
    actual = {name: hashlib.sha256((OUT / 'model' / name).read_bytes()).hexdigest() for name in known}
    if actual != known:
        pytest.skip('Fixed-take regressions target model cc6462127146; generic release checks still apply')
    d = pd.read_csv(OUT / 'wipperman_corrected.csv').query("when == 'after'").set_index('take')
    expected = {'HC_05/01_f': -380, 'HC_05/06_f': -600, 'HC_05/07_s': -280,
                'HC_05/08_s': -330, 'HC_05/11_n': -290}
    for take, shift in expected.items():
        assert d.loc[take, 'correction_ms'] == shift, (take, d.loc[take, 'correction_ms'])
    # The calibrated probability is model-dependent; it must not force a different
    # correction merely to cross 0.5. This recording's selected peak is already
    # the strongest evidence in its wide curve, and needs no weak-peak rescue.
    with np.load(OUT / 'wipperman_curves.npz') as curves:
        take = 'HC_18/13_f'
        curve = curves['ours'][list(curves['take']).index(take)]
        row = d.loc[take]
        selected = int(curves['span']) + int(row.correction_rows)
        assert curve[selected] == np.nanmax(curve)
        assert row.correction_ms == row.initial_correction_ms
        assert row.rescue_status == 'not_needed'


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q', *sys.argv[1:]]))
