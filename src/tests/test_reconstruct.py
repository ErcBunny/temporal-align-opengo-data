"""The repository's standalone src/reconstruct.py against the audits: python
src/tests/test_reconstruct.py (each test also runs under pytest). It needs the audit releases (release root) and the
datasets (data roots); a dataset that is missing is skipped. Checks that the standalone script reads the original
files onto the same frames as the audits' own readers, puts them at the times the alignment files report and agrees
with an independent rebuild (the ImbalanSense corpus); and that it rebuilds a take of every dataset. AUDIT_RECONSTRUCT_RELEASE_ROOT selects a separate release batch."""

import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location('reconstruct', ROOT / 'src' / 'reconstruct.py')
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)

DATA = {'castellaz': 'data/public/castellaz/4TU_repo/Data',
        'hgom': 'data/public/hgom/researchdata', 'humaps': 'data/public/humaps',
        'kedl': 'data/public/kedl/Processed_data', 'prism': 'data/public/prism',
        'underpressure': 'data/public/underpressure', 'wgpd': 'data/public/wgpd',
        'imbalansense': 'data/public/imbalansense', 'gaitvibe': 'data/public/GaitVibe',
        'wipperman': 'data/public/wipperman_digital_wearable_insole_ML',
        'step2motion': 'data/public/step2motion', 'whip': 'data/public/whip/data'}


MISSING_DATASETS = set()


def available(ds, required=True):
    """Dataset inputs; missing required inputs skip the test, optional ones return None."""
    release_root = Path(os.environ.get('AUDIT_RECONSTRUCT_RELEASE_ROOT', ROOT / 'audit_ws'))
    path, data = release_root / ds / f'{ds}_alignment.json', ROOT / DATA[ds]
    if not path.exists() or not data.exists():
        if 'AUDIT_RECONSTRUCT_RELEASE_ROOT' in os.environ:
            raise AssertionError(f'{ds}: explicitly selected release or its raw data is unavailable')
        MISSING_DATASETS.add(ds)
        if required:
            pytest.skip(f'{ds}: no alignment file or data')
        print(f'skipped {ds}: no alignment file or data')
        return None
    return path, json.loads(path.read_text(encoding='utf-8')), data


def test_every_dataset_rebuilds():
    """One take per dataset (the first in its file) rebuilds: a time column and data in every stream it corrects."""
    checked = 0
    for ds in DATA:
        got = available(ds, required=False)
        if not got:
            continue
        path, align, data = got
        take = next(iter(align['takes']))
        df = rc.rebuild(path, data, take)
        assert len(df) > 100 and df.shape[1] > 2, (ds, take, df.shape)
        assert np.isfinite(df.iloc[:, 1:].to_numpy(float)).mean() > 0.3, (ds, take)
        checked += 1
        print(f'{ds} {take}: {len(df)} rows, {df.shape[1]} columns')
    if not checked:
        pytest.skip('no reconstruction datasets available')


def test_castellaz_native_reconstruction():
    """Author placement plus per-foot insole and ForceShoe maps rebuild all columns."""
    got = available('castellaz')
    if not got:
        return
    path, align, root = got
    from audits.castellaz.data import read_insole, read_shoes
    from audits.castellaz.author_sync import apply
    from audit_core import fitting
    for name, take in align['takes'].items():
        source = root / take['file']
        ins = read_insole(source, repair_timestamps=False)
        shoes = read_shoes(source.parents[2] / 'FS/dataFiles')
        table = rc.rebuild_castellaz(align, root, name)
        n = take['n_frames']
        grid = np.arange(n) / take['fps']
        np.testing.assert_array_equal(table['time_s'], grid)
        expected_columns = 1
        for foot, stream in ins['insoles'].items():
            baseline = apply(stream['values'], n, take['author_sync']['insole'], observed=True)
            corr = take['pairs'][foot]
            segments = corr['segments']
            c = dict(segs=[(s['start_frame'], s['end_frame']) for s in segments],
                     offsets=[s['offset_ms'] for s in segments],
                     centres=[s['centre_s'] for s in segments],
                     rates=[s['rate_ppm'] or 0. for s in segments])
            expected = fitting.warp(baseline, take['fps'], c, grid=grid)
            np.testing.assert_allclose(table[stream['columns']], expected, atol=1e-6,
                                       equal_nan=True, err_msg=name + '/' + foot)
            expected_columns += len(stream['columns'])
        for foot in ('L_Foot', 'R_Foot'):
            corr = take['pairs'][f'{foot[0]}_ForceShoe']
            segments = corr['segments']
            c = dict(segs=[(s['start_frame'], s['end_frame']) for s in segments],
                     offsets=[s['offset_ms'] for s in segments],
                     centres=[s['centre_s'] for s in segments],
                     rates=[s['rate_ppm'] or 0. for s in segments])
            for serial in take['forceshoe_serials'][foot].values():
                stream = shoes['sensors'][serial]
                expected = fitting.warp(stream['values'], take['fps'], c, grid=grid)
                cols = [f'ForceShoe/{serial}/{x}' for x in stream['columns']]
                np.testing.assert_allclose(table[cols], expected, atol=1e-6,
                                           equal_nan=True, err_msg=name + '/' + serial)
                expected_columns += len(cols)
        assert table.shape[1] == expected_columns
    print('Castellaz: insole and ForceShoe columns reproduce the author baseline plus residual maps')


def test_step2motion_native_reconstruction():
    """Raw foot columns on BVH frames, by saved maps, without bridging missing rows."""
    got = available('step2motion')
    if not got:
        return
    path, align, data = got
    from audits.step2motion.data import load_take
    from audit_core import fitting
    for name, t in align['takes'].items():
        d = load_take((data / t['file']).with_suffix('.bvh'))
        actual = rc.rebuild(path, data, name)
        grid = np.arange(t['n_frames_reference']) / t['reference_fps']
        np.testing.assert_array_equal(actual['time_s'], grid)
        assert t['delta_s'] == d['delta_s']
        for foot, p in t['pairs'].items():
            c = p['segments']
            corr = dict(segs=[(s['start_frame'], s['end_frame']) for s in c],
                        offsets=[s['offset_ms'] for s in c], centres=[s['centre_s'] for s in c],
                        rates=[s['rate_ppm'] if s['rate_ppm'] is not None else np.nan for s in c])
            ins = d['insoles'][foot]
            expected = fitting.warp(ins['values'], t['fps'], corr, grid=grid + t['delta_s'])
            np.testing.assert_allclose(actual[ins['columns']], expected, atol=1e-7, equal_nan=True)
    print('STEP2MOTION: every released take rebuilds raw columns on native BVH frames')


def test_whip_published_reconstruction():
    """Every WHIP take: all raw foot fields follow its own saved segments."""
    got = available('whip')
    if not got:
        return
    path, align, root = got
    from audits.whip.data import load_take
    from audit_core import fitting
    for name, take in align['takes'].items():
        raw = load_take(root / take['file'])
        table = rc.rebuild_whip(align, root, name)
        n, fps = raw['info']['n_frames'], raw['fps']
        np.testing.assert_array_equal(table['time_s'], np.arange(n) / fps)
        assert table.shape == (n, 51)
        for foot, side in (('L_Foot', 'left'), ('R_Foot', 'right')):
            segments = take['pairs'][foot]['segments']
            corr = dict(segs=[(s['start_frame'], s['end_frame']) for s in segments],
                        offsets=[s['offset_ms'] for s in segments],
                        centres=[s['centre_s'] for s in segments],
                        rates=[s['rate_ppm'] or 0. for s in segments])
            # Standalone resampling includes identical endpoints separated by
            # roundoff, while the display warp uses strict interval comparisons.
            # Snap only such output queries, never extrapolate a measured stream.
            times = fitting.corrected_times(n, fps, corr)
            query = np.arange(n) / fps
            for a, b in corr['segs']:
                for endpoint in times[[a, b - 1]]:
                    eps = 32 * np.finfo(float).eps * max(1., abs(endpoint))
                    query[np.abs(query - endpoint) <= eps] = endpoint
            for key, values in raw['insoles'][foot]['channels'].items():
                expected = fitting.warp(values, fps, corr, grid=query)
                actual = table[[f'{side}/{key}[{i}]' for i in range(values.shape[1])]].to_numpy()
                np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=1e-10,
                                           equal_nan=True, err_msg=f'{name} {side} {key}')
    print(f'WHIP: {len(align["takes"])} takes rebuild all raw per-foot fields on published motion frames')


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
        for side in ('left', 'right'):
            cols = [f'{side} acceleration {c}[g]' for c in 'XYZ'] + [f'{side} angular {c}[dps]' for c in 'XYZ']
            raw = rc.on_frames(frame, df[cols].to_numpy(float))
            np.testing.assert_array_equal(ref[side]['imu_data'], np.isfinite(raw).all(axis=1))
        print(f'underpressure {take}: the repaired axis as the audit\'s')


def test_stream_ends():
    """HUMAPS and WGPD: each foot's corrected first and last frame at the times the alignment file reports
    (stream_ends, from the audit's own corrected times)."""
    for ds in ('humaps', 'wgpd'):
        got = available(ds)
        if not got:
            continue
        _, align, _ = got
        worst, checked = 0.0, 0
        for name, t in list(align['takes'].items())[:None if os.environ.get('AUDIT_RECONSTRUCT_ALL') == '1' else 200]:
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
                checked += 1
        assert checked, f'{ds}: no stream ends checked'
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
    assert n, 'no ImbalanSense tail corrections checked'
    print(f'imbalansense: {n} tail corrections end both feet together')


def test_gaitvibe_reader():
    """GaitVibe: the script's text export and 10 ms frame grid as the audit's reader (audits.gaitvibe.data.read) makes
    them, on the session with the most omitted rows and on the next one with the most long-gap frames; the alignment
    file's fields for those takes as the reader reports them."""
    got = available('gaitvibe')
    if not got:
        return
    path, align, data = got
    from audits.gaitvibe.data import read
    from audits.imbalansense.corpus import bridge, txt_columns
    from audits.imbalansense.data import timing_class
    takes = list(align['takes'])
    chosen = [max(takes, key=lambda k: align['takes'][k]['omitted_rows'])]
    chosen += [k for k in sorted(takes, key=lambda k: -align['takes'][k]['long_gap_rows']) if k not in chosen][:1]
    for take in chosen:
        t = align['takes'][take]
        f = data / t['file']
        df = rc.text_export(f)
        frame = rc.frames_by_time(df['time'], 100.0)
        x = {side: rc.on_frames(frame, df[txt_columns(side)].to_numpy(np.float64)) for side in ('left', 'right')}
        has = {side: np.isfinite(v).all(axis=1) for side, v in x.items()}
        first = {side: int(np.flatnonzero(h)[0]) for side, h in has.items()}
        last = {side: int(np.flatnonzero(h)[-1]) for side, h in has.items()}
        a, b = max(first.values()), min(last.values()) + 1
        start = 10 * (first['right'] - first['left'])
        span = 10 * ((last['right'] - first['right']) - (last['left'] - first['left']))
        L, R, bad, info = read(f, 5)
        assert info['file'] == t['file'] and info['take'] == take
        for key, value in (('trim_frame', a), ('t0_s', float(df['time'].iloc[0])+a * 0.01), ('duration_s', (b - a) * 0.01),
                           ('start_off_ms', start), ('span_diff_ms', span), ('end_off_ms', start + span),
                           ('rows', len(df)), ('omitted_rows', int(frame[-1]) + 1 - len(df)),
                           ('gap_rows_l', int((~has['left'][first['left']:last['left'] + 1]).sum())),
                           ('gap_rows_r', int((~has['right'][first['right']:last['right'] + 1]).sum()))):
            assert abs(float(info[key]) - float(value)) < 1e-9, (take, key, info[key], value)
        bridged = {side: bridge(x[side][a:b], 5) for side in ('left', 'right')}
        long_gap = int((~(np.isfinite(bridged['left']).all(axis=1)
                          & np.isfinite(bridged['right']).all(axis=1))).sum())
        assert len(L) == len(R) == len(bad) == b - a and L.shape[1] == R.shape[1] == 6, (take, L.shape, R.shape)
        assert info['long_gap_rows'] == long_gap and int(bad.any(axis=1).sum()) == long_gap, (take, long_gap)
        for side, got_side in (('left', L), ('right', R)):
            present = np.isfinite(x[side][a:b]).all(axis=1) & ~bad[:, 0 if side == 'left' else 1]
            assert np.array_equal(got_side[present], x[side][a:b][present]), (take, side)
        # A frame shift must use the timestamp grid, including time rows omitted by the export.
        rebuilt = rc.rebuild(path, data, take)
        assert len(rebuilt) == frame[-1] + 1
        for side in ('left', 'right'):
            expected = rc.on_frames(frame, df[txt_columns(side)].to_numpy(float))
            if side == 'right':
                import pandas as pd
                expected = pd.DataFrame(expected).shift(-(t['correction_rows'] or 0)).to_numpy()
            np.testing.assert_allclose(rebuilt[txt_columns(side)].to_numpy(float), expected, equal_nan=True)
        assert info['timing'] == t['timing'] == timing_class(start, span), (take, info['timing'], t['timing'])
        for key in ('start_off_ms', 'span_diff_ms', 'end_off_ms', 'omitted_rows', 'long_gap_rows'):
            assert float(info[key]) == float(t[key]), (take, key, info[key], t[key])
        assert (info['gap_rows_l'], info['gap_rows_r']) == (t['gap_rows']['left'], t['gap_rows']['right']), take
        print(f'gaitvibe {take}: {len(L)} frames x 6 channels, start {info["start_off_ms"]:+.0f} ms, '
              f'{info["omitted_rows"]} omitted rows, {info["long_gap_rows"]} long-gap frames')


def test_gaitvibe_tail():
    """GaitVibe: a correction on the tail candidate makes the feet's last rows with data (total force) coincide,
    within the 20 ms a candidate's peak may lie from it and a row of rounding."""
    got = available('gaitvibe')
    if not got:
        return
    path, align, data = got
    n = 0
    for take, t in align['takes'].items():
        if t['candidate'] != 'tail' or not t['correction_rows']:
            continue
        df = rc.rebuild(path, data, take)
        last = lambda side: np.flatnonzero(df[f'{side} total force[N]'].notna().to_numpy())[-1]
        assert abs(last('left') - last('right')) <= 3, (take, last('left'), last('right'))
        n += 1
        if n == 20:
            break
    assert n, 'no gaitvibe take has the tail candidate'
    print(f'gaitvibe: {n} tail corrections end both feet together')


def test_opengo_missing_frames():
    """A 10 ms shift crosses a missing timestamp, not the next existing file row; events keep their times.
    Runs without downloaded datasets or audit outputs, through both dataset dispatch entries."""
    with TemporaryDirectory() as directory:
        root = Path(directory)
        (root / 'export.txt').write_text(
            '# time\tleft total force[N]\tright total force[N]\tright steps[]\n'
            '1.00\t10\t20\t0\n1.01\t11\t21\t7\n1.03\t13\t23\t0\n1.04\t14\t24\t9\n')
        for dataset in ('gaitvibe', 'wipperman'):
            path = root / f'{dataset}_alignment.json'
            for shift, expected in ((1, [21, np.nan, 23, 24, np.nan]),
                                    (-1, [np.nan, 20, 21, np.nan, 23]),
                                    (0, [20, 21, np.nan, 23, 24]),
                                    (None, [20, 21, np.nan, 23, 24])):
                path.write_text(json.dumps(dict(takes=dict(take=dict(file='export.txt', correction_rows=shift)))))
                rebuilt = rc.rebuild(path, root, 'take')
                np.testing.assert_allclose(rebuilt['time'], [1.00, 1.01, 1.02, 1.03, 1.04])
                np.testing.assert_allclose(rebuilt['left total force[N]'], [10, 11, np.nan, 13, 14], equal_nan=True)
                np.testing.assert_allclose(rebuilt['right total force[N]'], expected, equal_nan=True)
                np.testing.assert_allclose(rebuilt['right steps[]'], [0, 7, np.nan, 0, 9], equal_nan=True)
    print('OpenGo: missing timestamp restored before positive/negative/zero shifts; sparse events retain their times')


def test_wipperman_reader_and_shifts():
    """Full-grid reconstruction: positive/negative/zero shifts, omitted rows, long gaps and sparse events.
    Compare every shifted right column with an independent pandas shift, retaining the left foot and time."""
    got = available('wipperman')
    if not got:
        return
    path, align, data = got
    from audits.wipperman.data import read, txt_columns
    import pandas as pd
    takes = align['takes']
    valid = [k for k, t in takes.items() if t['correction_ms'] is not None]
    chosen = {max(valid, key=lambda k: takes[k]['correction_ms']),
              min(valid, key=lambda k: takes[k]['correction_ms']),
              next(k for k in valid if takes[k]['correction_ms'] == 0),
              max(takes, key=lambda k: takes[k]['omitted_rows']),
              max(takes, key=lambda k: takes[k]['long_gap_rows']),
              min(takes, key=lambda k: takes[k]['duration_s']), 'HC_04/04_f', 'HC_05/01_f',
              'HC_05/06_f', 'HC_05/07_s', 'HC_05/08_s', 'HC_05/11_n'}
    if os.environ.get('AUDIT_RECONSTRUCT_ALL') == '1':
        chosen = takes
    for take in sorted(chosen):
        t = takes[take]
        source = rc.text_export(data / t['file'])
        raw_source = source.copy()
        grid = np.rint((source['time'] - source['time'].iloc[0]).to_numpy() * 100).astype(int)
        if grid[-1] + 1 != len(source):
            origin = float(source['time'].iloc[0])
            source.index = grid
            source = source.reindex(np.arange(grid[-1] + 1)).reset_index(drop=True)
            source['time'] = origin + np.arange(len(source)) / 100
        actual = rc.rebuild(path, data, take)
        right = [c for c in source if c.startswith('right ') and not c.startswith('right steps')]
        if t.get('column_kinds', {}).get('right steps[]') == 'event_code_tied_to_stream':
            right.append('right steps[]')
        expected = source.copy()
        expected[right] = source[right].shift(-(t['correction_rows'] or 0))
        pd.testing.assert_frame_equal(actual, expected)
        L, R, bad, info = read(data / t['file'], 5)
        frame = rc.frames_by_time(raw_source['time'], 100)
        a = info['trim_frame']
        for side, values in (('left', L), ('right', R)):
            raw = rc.on_frames(frame, raw_source[txt_columns(side)].to_numpy(float))[a:a + len(values)]
            present = np.isfinite(raw).all(axis=1) & ~bad[:, 0 if side == 'left' else 1]
            np.testing.assert_array_equal(values[present], raw[present])
        for key in ('duration_s', 'start_off_ms', 'end_off_ms', 'omitted_rows', 'long_gap_rows'):
            assert np.isclose(info[key], t[key]), (take, key)
    print(f'wipperman: {len(chosen)} reconstruction cases, all sampled right channels and sparse event preservation')


def release_takes(align):
    names = list(align['takes'])
    return names if os.environ.get('AUDIT_RECONSTRUCT_ALL') == '1' else list(dict.fromkeys([names[0], names[-1]]))


def saved_times(segments, n, fps, origin=0.):
    """Evaluate the public affine equations independently of standalone segment_times."""
    times = np.full(n, np.nan)
    spans = []
    for segment in segments:
        a, b = segment['start_frame'], segment['end_frame']
        frames = np.arange(a, b)
        line = segment.get('xsens_time_s')
        times[a:b] = (line['intercept'] + line['per_frame']*frames if line else
            origin + frames/fps - segment['offset_ms']/1000 -
            (segment['rate_ppm'] or 0.)*1e-6*(frames/fps-segment['centre_s']))
        spans.append((a,b))
    return times, spans


def test_hgom_numeric_reconstruction():
    from audits.hgom.settings import apply_settings, load_config
    from audits.hgom.data import load_physilog, load_insoles
    from audits.hgom.fit import insole_frames
    from audit_core.resampling import on_grid
    path, align, root = available('hgom')
    apply_settings(load_config(ROOT/'cfg/audit_hgom.yaml')[1])
    for name in release_takes(align):
        take = align['takes'][name]
        actual = rc.rebuild(path, root, name)
        grid = actual.iloc[:,0].to_numpy()
        line, start = take['qtm_line'], take['master']['start_s']
        def clock(times):
            return start+times-(line['offset_ms']+line['rate_ppm']*1e-3*(times-line['centre_s']))/1000 if line else times
        folder = root/name.replace('/','_')/'RAW_DATA'
        for site, info in take['physilogs'].items():
            raw = load_physilog(folder/info['file'], align['settings']['data']['timezone'])
            values = np.column_stack([raw['acc'],raw['gyr']])
            times = clock(info['a']+info['b']*np.arange(len(values))/raw['fps'])
            expected = on_grid(values,times,[(0,len(values))],grid,missing='neighbors')
            cols = [f'{site} {kind}[{j}]' for kind in ('acc','gyr') for j in range(3)]
            np.testing.assert_allclose(actual[cols],expected,atol=1e-8,equal_nan=True,err_msg=f'{name}/{site}')
        for foot, info in take['pairs'].items():
            raw = load_insoles(folder/info['file'])[foot]
            _, j, held = insole_frames(raw)
            values = np.column_stack([raw['acc'],raw['gyr'],raw['force']])[j]
            values[~held] = np.nan
            times, spans = saved_times(info['segments'],len(values),info['fps'],info['insole_origin_s'])
            expected = on_grid(values,clock(times),spans,grid,missing='neighbors')
            cols = [f'{foot} {kind}[{j}]' for kind in ('acceleration','angular') for j in range(3)]+[f'{foot} total_force']
            np.testing.assert_allclose(actual[cols],expected,atol=1e-7,equal_nan=True,err_msg=f'{name}/{foot}')
        assert len(grid)>100 and np.isfinite(actual.iloc[:,1:].to_numpy()).any()


def test_kedl_numeric_reconstruction():
    from audits.kedl.settings import apply_settings, load_config
    from audits.kedl.data import read_insole, read_mvnx, take_files
    from audit_core.resampling import on_grid
    path, align, root = available('kedl')
    apply_settings(load_config(ROOT/'cfg/audit_kedl.yaml')[1])
    for name in release_takes(align):
        take = align['takes'][name]
        files = take_files(root,*name.split('/'))
        actual = rc.rebuild(path,root,name)
        grid = np.arange(take['n_qtm_frames'])/128.
        np.testing.assert_array_equal(actual['time_s'],grid)
        raw = read_insole(files['insole'])
        for foot, info in take['feet'].items():
            if not info: continue
            values = np.column_stack([raw[foot[0]]['acc'],raw[foot[0]]['gyr'],raw[foot[0]]['force']])
            values[~raw[foot[0]]['held']] = np.nan
            times, spans = saved_times(info['segments'],len(values),info['fps'],-info['delta_s'])
            expected = on_grid(values,times,spans,grid,missing='neighbors')
            cols = [c for c in actual if c.startswith(foot+' ') and any(k in c.lower() for k in ('acc','ang','force'))]
            # Original KEDL column labels preserve the raw header.
            assert len(cols)==7,(name,cols)
            np.testing.assert_allclose(actual[cols],expected,atol=1e-8,equal_nan=True,err_msg=name)
        suit = take['xsens'] and take['xsens']['suit']
        if suit and files['mvnx'].exists():
            source = read_mvnx(files['mvnx'])
            times, spans = saved_times(suit['segments'],len(source['q']),suit['fps'],-suit['delta_s'])
            for k,sensor in enumerate(source['sensors']):
                q=source['q'][:,k].copy()
                sign=np.r_[False,np.cumsum(np.sum(q[1:]*q[:-1],axis=1)<0)%2==1]
                q[sign]*=-1
                expected=on_grid(q,times,spans,grid,missing='neighbors')
                expected/=np.linalg.norm(expected,axis=1,keepdims=True)
                cols=[f'Xsens {sensor} q{c}' for c in 'wxyz']
                np.testing.assert_allclose(actual[cols],expected,atol=1e-8,equal_nan=True,err_msg=f'{name}/{sensor}')


def test_underpressure_numeric_reconstruction():
    import pandas as pd
    from audits.underpressure.data import read_insole, take_files
    from audit_core.resampling import on_grid
    path,align,root=available('underpressure')
    for name in release_takes(align):
        take=align['takes'][name];file=take_files(root,*name.split('/'))['txt']
        parsed=read_insole(file)
        with file.open() as stream:
            header=next(line[2:].rstrip('\n\r').split('\t') for line in stream if line.startswith('# time'))
        raw=pd.read_csv(file,sep='\t',comment='#',header=None,index_col=False).iloc[:,:len(header)]
        raw.columns=header
        actual=rc.rebuild(path,root,name)
        grid=np.arange(take['n_frames_xsens'])/take['fps_xsens']
        np.testing.assert_array_equal(actual['time_s'],grid)
        for foot,side in [('L_Foot','left '),('R_Foot','right ')]:
            cols=[c for c in raw if c.startswith(side)]
            values=np.full((take['n_frames_insole'],len(cols)),np.nan)
            values[parsed['row_of']]=raw[cols].to_numpy(float)
            times,spans=saved_times(take['feet'][foot]['segments'],len(values),take['fps_insole'])
            expected=on_grid(values,times,spans,grid,missing='neighbors')
            np.testing.assert_allclose(actual[cols],expected,atol=1e-8,equal_nan=True,err_msg=f'{name}/{foot}')


def test_learned_all_raw_reconstruction():
    """All release samples: independent full-grid reindex and exact stream-tied shifts."""
    if os.environ.get('AUDIT_RECONSTRUCT_ALL') != '1':
        pytest.skip('AUDIT_RECONSTRUCT_ALL not selected')
    import pandas as pd
    for dataset in ('imbalansense','gaitvibe','wipperman'):
        path,align,root=available(dataset)
        for name,take in align['takes'].items():
            file=root/('raw_recordings/'+name+'.txt' if dataset=='imbalansense' else take['file'])
            with file.open() as stream:
                header=next(line[2:].rstrip('\n\r').split('\t') for line in stream if line.startswith('# time'))
            raw=pd.read_csv(file,sep='\t',comment='#',header=None,index_col=False).iloc[:,:len(header)]
            raw.columns=header
            times=raw['time'].to_numpy(float);origin=times[0]
            frames=np.rint((times-origin)*100).astype(int)
            raw.index=frames
            expected=raw.reindex(np.arange(frames[-1]+1)).reset_index(drop=True)
            expected['time']=origin+np.arange(len(expected))*.01
            kinds=take['column_kinds']
            shift=take['correction_rows'] or 0
            for column in expected:
                if column.startswith('right ') and kinds[column]!='global_annotation':
                    expected[column]=expected[column].shift(-shift)
                    if kinds[column]=='event_timestamp_tied_to_stream': expected[column]-=shift*.01
            actual=rc.rebuild(path,root,name)
            pd.testing.assert_frame_equal(actual,expected,check_exact=False,atol=1e-12,rtol=0)


if __name__ == '__main__':
    counts = dict(passed=0, skipped=0, failed=0, errors=0)
    for test in (test_opengo_missing_frames, test_hgom_readers, test_kedl_and_underpressure_readers,
                 test_stream_ends, test_prism_against_corpus,
                 test_imbalansense_tail, test_gaitvibe_reader, test_gaitvibe_tail, test_wipperman_reader_and_shifts,
                 test_castellaz_native_reconstruction, test_step2motion_native_reconstruction, test_whip_published_reconstruction, test_every_dataset_rebuilds,
                 test_hgom_numeric_reconstruction, test_kedl_numeric_reconstruction, test_underpressure_numeric_reconstruction,
                 test_learned_all_raw_reconstruction):
        try:
            test()
        except pytest.skip.Exception as exc:
            counts['skipped'] += 1
            print(f'skipped {test.__name__}: {exc}')
        except AssertionError:
            counts['failed'] += 1
            traceback.print_exc()
        except Exception:
            counts['errors'] += 1
            traceback.print_exc()
        else:
            counts['passed'] += 1
    counts.update(collected=sum(counts.values()), missing_datasets=sorted(MISSING_DATASETS))
    print('RECONSTRUCT_RESULT ' + json.dumps(counts))
    raise SystemExit(bool(counts['failed'] or counts['errors']))
