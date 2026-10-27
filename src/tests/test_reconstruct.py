"""The released reconstruct.py (src/; copied next to every alignment file) against the audits: python
src/tests/test_reconstruct.py (each test also runs under pytest). It needs the audits' outputs (audit_ws/) and the
datasets (data/public/); a dataset that is missing is skipped. Checks that the standalone script reads the original
files onto the same frames as the audits' own readers, puts them at the times the alignment files report and agrees
with an independent rebuild (the ImbalanSense corpus); and that it rebuilds a take of every dataset."""

import importlib.util
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

import numpy as np

spec = importlib.util.spec_from_file_location('reconstruct', ROOT / 'src' / 'reconstruct.py')
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)

DATA = {'hgom': 'data/public/hgom/researchdata', 'humaps': 'data/public/humaps',
        'kedl': 'data/public/kedl/Processed_data', 'prism': 'data/public/prism',
        'underpressure': 'data/public/underpressure', 'wgpd': 'data/public/wgpd',
        'imbalansense': 'data/public/imbalansense'}


def available(ds):
    """(alignment file, its content, data dir) of a dataset, or None (skipped) without its outputs or data."""
    path, data = ROOT / 'audit_ws' / ds / f'{ds}_alignment.json', ROOT / DATA[ds]
    if not path.exists() or not data.exists():
        print(f'skipped {ds}: no alignment file or data')
        return None
    return path, json.loads(path.read_text()), data


def test_every_dataset_rebuilds():
    """One take per dataset (the first in its file) rebuilds: a time column and data in every stream it corrects."""
    for ds in DATA:
        got = available(ds)
        if not got:
            continue
        path, align, data = got
        take = next(k for k, t in align['takes'].items() if ds != 'hgom' or t['pairs'])
        df = rc.rebuild(path, data, take)
        assert len(df) > 100 and df.shape[1] > 2, (ds, take, df.shape)
        assert np.isfinite(df.iloc[:, 1:].to_numpy(float)).mean() > 0.3, (ds, take)
        print(f'{ds} {take}: {len(df)} rows, {df.shape[1]} columns')


def test_hgom_readers():
    """hgom: the script's Physilog decoder and insole grid as the audit's (load_physilog(), insole_frames())."""
    got = available('hgom')
    if not got:
        return
    path, align, data = got
    from audits.hgom.settings import apply_settings, load_config
    apply_settings(load_config(ROOT / 'cfg' / 'audit_hgom.yaml')[1])
    from audits.hgom.data import load_insoles, load_physilog
    from audits.hgom.fit import insole_frames
    session = 'P02/S01'
    t, raw = align['takes'][session], data / 'P02_S01' / 'RAW_DATA'
    site, v = next(iter(t['physilogs'].items()))
    sc = align['settings']['physilog']
    s, acc, gyr = rc.read_physilog(raw / v['file'], sc['acc_lsb_per_g'], sc['gyro_lsb_per_dps'])
    ref = load_physilog(raw / v['file'], align['settings']['data']['timezone'])
    assert np.array_equal(acc, ref['acc'], equal_nan=True) and np.array_equal(gyr, ref['gyr'], equal_nan=True)
    p = t['pairs']['L_Foot']
    ins = load_insoles(raw / p['file'])['L_Foot']
    T0, j, held = insole_frames(ins)
    ts, names, x = rc.go_insole(raw / p['file'], 'left')
    jj, hh = rc.nearest_on_grid(ts, p['T0_s'] + np.arange(p['n_frames']) / p['fps'], 0.5 / p['fps'])
    assert abs(T0 - p['T0_s']) < 1e-9 and np.array_equal(hh, held) and np.array_equal(jj[hh], j[held])
    print(f'hgom: Physilog {site} and the left insole read as the audit reads them')


def test_kedl_and_underpressure_readers():
    """KEDL's insole grid and UnderPressure's repaired axis as the audits' readers make them."""
    got = available('kedl')
    if got:
        path, align, data = got
        from audits.kedl.settings import apply_settings, load_config
        apply_settings(load_config(ROOT / 'cfg' / 'audit_kedl.yaml')[1])
        from audits.kedl.data import read_insole, take_files
        take = next(iter(align['takes']))
        f = take_files(data, *take.split('/'))['insole']
        ref, mine = read_insole(f), rc.kedl_insole(f)
        names, x = mine['L_Foot']
        acc = x[:, [names.index(n) for n in names if n.startswith('acc')]]
        assert np.array_equal(np.isfinite(acc).all(axis=1), ref['L']['held'])
        assert np.array_equal(acc[ref['L']['held']], ref['L']['acc'][ref['L']['held']])
        print(f'kedl {take}: the insole grid as the audit\'s')
    got = available('underpressure')
    if got:
        path, align, data = got
        from audits.underpressure.data import read_insole
        take = next(iter(align['takes']))
        subj, name = take.split('/')
        f = data / f'{subj}-insoles' / subj / 'moticon.txt' / f'{name}.txt'
        df = rc.text_export(f)
        frame = rc.frames_by_time(df['time'], align['takes'][take]['fps_insole'])
        ref = read_insole(f)
        assert np.array_equal(frame, ref['row_of'])
        print(f'underpressure {take}: the repaired axis as the audit\'s')


def test_stream_ends():
    """HUMAPS and WGPD: each foot's corrected first and last frame at the times the alignment file reports
    (stream_ends, from the audit's own corrected times)."""
    for ds in ('humaps', 'wgpd'):
        got = available(ds)
        if not got:
            continue
        _, align, _ = got
        worst = 0.0
        for name, t in list(align['takes'].items())[:200]:
            for pair, p in (t.get('pairs') or t.get('feet')).items():
                if 'segments' not in p or 'stream_ends' not in p:
                    continue
                fps = p.get('fps', 100.0)
                n = p['segments'][-1]['end_frame']
                times, _ = rc.segment_times(p['segments'], n, fps)
                e = p['stream_ends']
                f0 = int(round(e.get('first_sample_released_s', 0.0) * fps))
                f1 = int(round(e['last_sample_released_s'] * fps))
                worst = max(worst, abs(times[f0] - e['first_sample_s']), abs(times[f1] - e['last_sample_s']))
        assert worst < 1e-6, (ds, worst)
        print(f'{ds}: stream ends as reported (worst {worst:.1e} s)')


def test_prism_against_corpus():
    """PRISM: the rebuilt insole force against the ImbalanSense corpus's independent rebuild (N = N/kg x weight)."""
    got = available('prism')
    if not got:
        return
    path, align, data = got
    from audits.imbalansense import corpus
    from audits.imbalansense.settings import load_config
    cfg = load_config(ROOT / 'cfg' / 'audit_imbalansense.yaml')
    take = next(k for k, t in align['takes'].items() if all(not v['flags'] for v in t['pairs'].values()))
    runs, note = corpus.take_runs(cfg, 'prism', take, align['takes'][take])
    assert runs, note
    df = rc.rebuild(path, data, take)
    import pickle
    with open(data / f'{take}.pkl', 'rb') as f:
        weight = float(pickle.load(f)['info']['subj_info']['weight'])
    L, _, t0 = runs[0]
    k = np.rint((t0 + np.arange(len(L)) * 0.01) * align['takes'][take]['fps']).astype(int)
    L = L[k < len(df)]
    mine = df['insole/L_Foot/force[0]'].to_numpy()[k[k < len(df)]] * weight
    ok = np.isfinite(mine)
    assert ok.mean() > 0.95 and np.max(np.abs(mine[ok] - L[ok, 0])) < 1e-3 * np.abs(L[:, 0]).max(), take
    print(f'prism {take}: the left force as the corpus rebuilds it')


def test_imbalansense_tail():
    """ImbalanSense: a correction on the tail candidate makes the feet's last rows with data (total force) coincide,
    within the 20 ms a candidate's peak may lie from it and a row of rounding."""
    got = available('imbalansense')
    if not got:
        return
    path, align, data = got
    n = 0
    for rid, t in align['takes'].items():
        if t['candidate'] != 'tail' or not t['correction_rows']:
            continue
        df = rc.rebuild(path, data, rid)
        last = lambda side: np.flatnonzero(df[f'{side} total force[N]'].notna().to_numpy())[-1]
        assert abs(last('left') - last('right')) <= 3, (rid, last('left'), last('right'))
        n += 1
        if n == 20:
            break
    print(f'imbalansense: {n} tail corrections end both feet together')


if __name__ == '__main__':
    for test in (test_hgom_readers, test_kedl_and_underpressure_readers, test_stream_ends, test_prism_against_corpus,
                 test_imbalansense_tail, test_every_dataset_rebuilds):
        test()
