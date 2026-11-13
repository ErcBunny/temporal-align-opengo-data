"""Paired-report contracts: sample identity, native guards and decision isolation."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from audit_core import fitting, indexpage, params as P, reporting as R


@pytest.fixture(autouse=True)
def configure(monkeypatch):
    monkeypatch.setattr(P, 'REPORT_EDGE_S', .1, raising=False)


def support(metric):
    mask = np.zeros(metric['n_frames'], bool)
    for a, b in metric['support_runs']:
        mask[a:b] = True
    return mask


def compare(a, b, aa, bb, **kw):
    return R.paired_metrics(a, b, aa, bb, fps=10., window=np.ones(len(a), bool), **kw)


def test_same_counts_different_sample_identities_and_nan_intersection():
    a = np.array([1., 8., 2., 5., 9., 3.])
    b = np.array([3., 4., 7., 2., 5., 8.])
    bb = b.copy(); bb[4] = np.nan
    before = np.array([1, 1, 1, 1, 1, 0], bool)
    after = np.array([0, 1, 1, 1, 1, 1], bool)
    m = compare(a, b, a, bb, before_valid=before, after_valid=after)
    np.testing.assert_array_equal(support(m), [0, 1, 1, 1, 0, 0])
    assert m['before_frames'] == 5 and m['after_frames'] == 4
    assert m['support_frames'] == 3
    for key, ref in [('released', b), ('corrected', bb)]:
        keep = support(m)
        assert m['ncc'][key] == pytest.approx(np.corrcoef(a[keep], ref[keep])[0, 1])
        assert m['rms'][key] == pytest.approx(np.sqrt(np.mean((a[keep] - ref[keep]) ** 2)))


@pytest.mark.parametrize('n', [0, 1])
def test_empty_and_single_frame_do_not_turn_undefined_ncc_into_zero(n):
    a, b = np.ones(n), np.full(n, 3.)
    m = compare(a, b, a, b)
    assert m['ncc'] == dict(released=None, corrected=None)
    assert m['rms']['released'] == (2. if n else None)
    assert m['support_frames'] == n


def test_constant_channel_and_multichannel_residual_definition():
    a = np.ones((4, 3)); b = a + [1., 2., 2.]
    m = compare(a, b, a, b)
    assert m['ncc']['corrected'] is None
    assert m['status']['corrected'] == 'constant signal'
    assert m['rms']['corrected'] == 3.


def test_zero_baseline_allows_delta_but_not_relative_gain():
    a = np.array([-1., 0., 1.]); b = np.array([1., -2., 1.])
    m = compare(a, b, a, a)
    assert m['ncc']['released'] == 0
    assert m['delta_ncc'] == 1
    assert m['relative_ncc_gain'] is None


@pytest.mark.parametrize('broken', ['series', 'window', 'mask'])
def test_mismatched_shapes_fail_instead_of_broadcasting(broken):
    a = np.arange(4.)
    kw = dict(fps=10., window=np.ones(4, bool))
    aa = a
    if broken == 'series': aa = a[:, None]
    if broken == 'window': kw['window'] = np.ones((4, 1), bool)
    if broken == 'mask': kw['before_valid'] = np.ones(3, bool)
    with pytest.raises(ValueError):
        R.paired_metrics(a, a, aa, a, **kw)


def test_native_edges_preserve_gap_neighbors_independently_of_search_radius(monkeypatch):
    valid = np.ones(31, bool); valid[15] = False
    expected = np.arange(31) >= 2
    expected &= np.arange(31) <= 28
    expected &= valid
    for shift in (0., 1., 100.):
        monkeypatch.setattr(P, 'CP_MAX_SHIFT_S', shift, raising=False)
        np.testing.assert_array_equal(R.guarded(valid, 10., edge_s=.15), expected)
    assert R.guarded(valid, 10., edge_s=.15)[[14, 16]].all()
    assert R.guarded(np.ones(1, bool), 10.).sum() == 0


def test_report_attachment_preserves_quality_decisions(monkeypatch):
    for name, value in dict(QUALITY_MIN_NCC=.7, QUALITY_MIN_MARGIN=.1).items():
        monkeypatch.setattr(P, name, value, raising=False)
    r = dict(ncc=(.1, .2), rms=(1., 1.), margin=.5, rate_spans=[None], offset_spans=[None], offsets=[0.])
    old = fitting.quality_flags(r)
    a = np.arange(10.)
    R.attach(r, compare(a, a, a, a))
    assert r['ncc'][1] == 1.
    assert fitting.quality_flags(r) == old == ['low NCC']
    assert R.decision(r) == (.1, .2)


def test_gain_views_keep_full_precision_and_undefined_relative(tmp_path):
    a = indexpage.GainCell(.1, .123456789)
    b = indexpage.GainCell(.8, .9)
    zero = indexpage.GainCell(0., .4)
    offset = indexpage.offset_cell(1., 100., 0., 20.)
    indexpage.write_index(tmp_path, 'Report views', '', [('', ['Take']), ('NCC', ['Gain', 'Offset'])],
        [([['A'], a, [offset]], None), ([['B'], b, [offset]], None), ([['Zero'], zero, [offset]], None)])
    page = (tmp_path / 'index.html').read_text()
    assert 'name="ncc-gain" value="delta" checked' in page
    assert 'name="offset-anchor"' in page
    assert 'data-gain-view="relative" hidden' in page
    assert 'data-gain-key-relative=""' in page
    assert repr(.123456789 - .1) in page
    assert 'data-gain-header' in page


def test_reference_configs_have_empirical_edges_without_extra_gap_guards():
    import importlib
    for ds in ['castellaz', 'prism', 'humaps', 'kedl', 'underpressure', 'wgpd', 'hgom', 'step2motion', 'whip']:
        settings = importlib.import_module(f'audits.{ds}.settings')
        _, cfg = settings.load_config(ROOT / f'cfg/audit_{ds}.yaml')
        assert cfg['REPORT_EDGE_S'] == .2
        assert 'REPORT_GAP_S' not in cfg


def test_legacy_filter_values_and_unmasked_values_share_identical_processing(monkeypatch):
    from audits.step2motion import settings, signals
    monkeypatch.setattr(settings, 'EDGE_S', .2, raising=False)
    monkeypatch.setattr(settings, 'NCC_LP_ORDER', 4, raising=False)
    monkeypatch.setattr(P, 'NCC_LP_HZ', 5., raising=False)
    monkeypatch.setattr(P, 'NCC_LP_ORDER', 4, raising=False)
    x = np.sin(np.arange(500) / 10.)
    x[200:210] = np.nan
    legacy, full = signals.finite_filter(x, 100., return_values=True)
    np.testing.assert_array_equal(legacy, signals.finite_filter(x, 100.))
    keep = np.isfinite(legacy)
    np.testing.assert_array_equal(full[keep], legacy[keep])
    assert np.isfinite(full[0]) and np.isnan(legacy[0])
    assert np.isnan(full[200:210]).all()
    assert np.isfinite(full[199]) and np.isnan(legacy[199])


def test_aggregation_uses_one_common_cohort_and_preserves_exclusions():
    def metric(a, b):
        return dict(kind='paired', ncc=dict(released=a, corrected=b))
    takes = {
        'a': dict(reporting={'L_Foot.pair': metric(.1, .2)}),
        'b': dict(reporting={'L_Foot.pair': metric(.7, None)}),
        'c': dict(reporting={'L_Foot.pair': metric(None, .9)}),
        'd': dict(reporting={'L_Foot.pair': metric(.5, .6)}, withheld={'L_Foot': 'duplicate'}),
        'e': dict(reporting={}),
    }
    result = R.aggregate(takes)['L_Foot.pair']
    assert result['median_ncc'] == dict(released=.1, corrected=.2)
    assert result['paired_count'] == 1 and result['undefined_count'] == 2
    assert result['withheld_count'] == result['missing_count'] == 1
    rows = [indexpage.ncc_cells(a, b) for a, b in [(.1, .2), (.7, None), (None, .9), (.5, .6)]]
    assert 'n 2,' in indexpage.column_histogram([r[0] for r in rows])[1]
    assert 'median 0.30' in indexpage.column_histogram([r[0] for r in rows])[1]
    assert 'median 0.40' in indexpage.column_histogram([r[1] for r in rows])[1]


def test_published_settings_are_portable_without_mutating_runtime_config():
    from audit_core.alignfile import portable_settings
    config = dict(data=dict(dir='INPUT', subjects='SUBJECTS', smpl_dir='MODELS', cache_dir='CACHE'),
                  output=dict(dir='OUTPUT', alignment_dir='ALIGNMENT'), reporting=dict(edge_guard_s=.1),
                  paths=dict(out='OUTPUT', model='MODEL', corpus='CORPUS', imbalansense='INPUT'),
                  corpus=dict(datasets=dict(hgom=dict(data='INPUT/hgom/researchdata',
                                                     alignment='OUTPUT/hgom/hgom_alignment.json'))))
    public = portable_settings(config)
    assert config['data']['dir'] == 'INPUT' and config['output']['dir'] == 'OUTPUT'
    assert public['data']['dir'] == 'DATA_DIR' and public['data']['subjects'] == 'SUBJECTS_FILE'
    assert public['output'] == dict(dir='.', alignment_dir='.')
    assert public['paths'] == dict(out='.', model='model', corpus='CORPUS_DIR', imbalansense='DATA_DIR')
    assert public['corpus']['datasets']['hgom'] == dict(data='DATA_DIR',
                                                        alignment='ALIGNMENT_DIR/hgom_alignment.json')
    assert public['reporting'] == config['reporting']


def test_named_states_do_not_depend_on_json_object_key_order():
    metric = dict(kind='paired', ncc=dict(corrected=.8, released=.2))
    assert R.values(metric) == (.2, .8)
    result = R.aggregate({'take': {'reporting': {'pair': metric}}})['pair']
    assert result['median_ncc'] == dict(released=.2, corrected=.8)


@pytest.mark.parametrize('dataset', ['castellaz', 'prism', 'humaps', 'kedl', 'underpressure', 'wgpd', 'hgom', 'step2motion', 'whip'])
def test_generated_dataset_reporting_contract(dataset):
    """Exercise real serialized releases without tracking data or generated fixtures."""
    import json
    import os
    release = os.environ.get('AUDIT_REPORT_RELEASE_ROOT')
    if not release:
        pytest.skip('AUDIT_REPORT_RELEASE_ROOT not set: no generated batch selected')
    path = Path(release) / dataset / f'{dataset}_alignment.json'
    assert path.is_file(), f'Missing selected release: {dataset}'
    doc = json.loads(path.read_text())
    assert doc['settings']['data']['dir'] == 'DATA_DIR'
    inventory = set()
    for take in doc['takes'].values():
        inventory.update(take['reporting'])
        assert all('.reporting.' not in key for key in take['reporting'])
        for decision in take['decision_metrics'].values():
            scores = decision['ncc']
            scores = scores.values() if isinstance(scores, dict) else [scores]
            assert all(isinstance(pair, list) and len(pair) == 2 for pair in scores)
        assert 'reporting' in take and 'decision_metrics' in take
        for metric in take['reporting'].values():
            if metric.get('kind') != 'paired':
                continue
            assert metric['edge_guard_s'] == doc['settings']['reporting']['edge_guard_s']
            assert set(metric['status'].values()) <= {'ok', 'no common samples', 'insufficient samples', 'constant signal', 'nonfinite score'}
            mask = support(metric)
            count = int(mask.sum())
            assert count == metric['support_frames']
            assert 0 <= count <= min(metric['before_frames'], metric['after_frames'])
            assert max(metric['before_frames'], metric['after_frames']) <= metric['window_frames'] <= metric['n_frames']
            assert metric['support_duration_s'] == pytest.approx(count / metric['fps'])
            assert metric['coverage'] == (count / metric['window_frames'] if metric['window_frames'] else None)
            if 'rms' in metric:
                assert metric['rms_units'] in ('m/s^2', 'rad/s', 'standardized units')
            if count < 2:
                assert all(x is None for x in metric['ncc'].values())
            if count == 0 and 'rms' in metric:
                assert all(x is None for x in metric['rms'].values())
            a, b = metric['ncc']['released'], metric['ncc']['corrected']
            assert metric['delta_ncc'] == (b - a if a is not None and b is not None else None)
            relative = (b - a) / abs(a) if a is not None and b is not None and a != 0 else None
            assert metric['relative_ncc_gain'] == relative
    assert len(inventory) >= {'prism': 9, 'humaps': 9, 'kedl': 32, 'underpressure': 8,
                              'wgpd': 11, 'hgom': 7, 'step2motion': 7, 'whip': 7, 'castellaz': 9}[dataset]
    assert any(key.endswith('L_Foot.pair') for key in inventory)
    assert any(key.endswith('R_Foot.pair') for key in inventory)
    assert 'ball' not in {key.split('.')[-1] for key in inventory}
    expected = R.aggregate(doc['takes'])
    assert doc['reporting_summary'] == expected
    for stats in expected.values():
        assert sum(stats[k] for k in ('paired_count', 'undefined_count', 'withheld_count', 'excluded_count', 'missing_count')) == len(doc['takes'])


def test_original_imu_components_are_not_promoted_by_processing_fills():
    acc, gyr = np.ones((5, 3)), np.ones((5, 3))
    acc[1] = np.nan; gyr[2] = np.nan
    body = R.imu_observations(acc, gyr, world=False)
    world = R.imu_observations(acc, gyr, world=True)
    assert body['acc'][2] and not world['acc'][2]
    assert body['angvel'][1] and world['angvel'][1]
    assert not body['acc'][1] and not body['angvel'][2]


def test_underpressure_force_fills_do_not_change_imu_reporting(monkeypatch):
    from audits.underpressure.metrics import foot_report
    monkeypatch.setattr(P, 'FOOT_CHANNELS', ['acc', 'angvel'], raising=False)
    monkeypatch.setattr(P, 'INSOLE_ACC_SIGNAL', 'body')
    n, fps = 50, 10.
    t = np.arange(n) / fps
    channels = dict(acc=np.sin(t), angvel=np.cos(t))
    series = np.column_stack(list(channels.values()))
    def run(filled, missing_acc=False):
        observed = np.ones(n, bool)
        if missing_acc:observed[20] = False
        s = dict(t=t, imu_data=observed, acc_data=observed, gyr_data=np.ones(n, bool), filled=filled)
        out = dict(ncc=dict(official=.1, single=.2, segmented=None), ncc_corr=.2, rms=(1., 1.),
                   margin=.5, ncc_channels={c: (.1, .2) for c in channels})
        foot_report(out, s, t, fps, 0, series, series, channels, channels, t, series)
        return out
    a = run(np.zeros(n, bool))
    b = run(np.ones(n, bool))
    assert a['reporting'] == b['reporting']
    partial = run(np.zeros(n, bool), missing_acc=True)['reporting']['channels']
    assert partial['angvel']['support_frames'] > partial['acc']['support_frames']
    keep = support(partial['acc'])
    assert not keep[20] and keep[[19, 21]].all()
    assert partial['acc']['gap_guard_s'] == 0.


def test_kedl_quality_neighborhood_is_not_dilated_twice():
    from audits.kedl.metrics import fit_report
    from audits.kedl.settings import OMC_FPS
    n, fps = 50, 10.
    t = np.arange(n) / fps
    channels = dict(acc=np.sin(t), angvel=np.cos(t))
    series = np.column_stack(list(channels.values()))
    quality = np.ones(n, bool); quality[10:15] = False
    observed = {c: np.ones(n, bool) for c in channels}
    sensor = {c: (v, v, quality) for c, v in channels.items()}
    native = np.arange(int(n * OMC_FPS / fps)) / OMC_FPS
    refs = {c: (np.sin(native), np.ones(len(native), bool)) for c in channels}
    out = dict(ncc=(.1, .2), rms=(1., 1.), margin=.5, ncc_channels={}, ins=series, ref0=series, ref_at=series)
    result = fit_report(out, fps, t, 0., sensor, refs, channels, channels, t, np.ones(n, bool), observed)
    keep = support(result['reporting']['pair'])
    assert keep[9] and keep[15]
    assert not keep[10:15].any()


def test_low_level_guard_metadata_is_explicit_and_nan_masks_are_missing():
    x = np.arange(10.)
    valid = np.ones(10); valid[4] = np.nan
    m = compare(x, x, x, x, before_valid=valid)
    assert m['edge_guard_s'] == 0.
    assert m['support_frames'] == 9 and not support(m)[4]
    assert compare(x, x, x, x, edge_guard_s=.2)['edge_guard_s'] == .2


def test_sensor_grid_intersects_native_guards_knots_and_both_interpolation_neighbors():
    n, fps = 12, 10.
    x = np.sin(np.arange(n))
    observed = np.ones(n, bool); observed[4] = False
    knots = np.ones(n, bool); knots[8] = False
    tau = (np.arange(n) + .5) / fps
    window = np.arange(n) < 10
    m = R.on_sensor_grid(x, x, tau, fps, sensor_valid=observed,
                         reference_valid=observed, ref_use=knots, window=window)
    # Native ends 0/11, missing observation 4 and either interpolation
    # neighbour 3/4, excluded spline knot 8 and either neighbour 7/8.
    expected = np.zeros(n, bool); expected[[1, 2, 5, 6, 9]] = True
    np.testing.assert_array_equal(support(m), expected)
    assert m['window_frames'] == 10
    assert m['coverage'] == .5 and m['edge_guard_s'] == .1
    assert m['ncc']['released'] == pytest.approx(1.)
    keep = support(m)
    after = R.sigproc.at_times(x, tau, fps, ref_use=knots)
    assert m['ncc']['corrected'] == pytest.approx(np.corrcoef(x[keep], after[keep])[0, 1])


def test_supplied_native_support_is_not_reguarded_on_the_evaluation_grid(monkeypatch):
    x = np.arange(10.)
    sv = np.ones(10, bool); sv[3] = False
    rv = np.ones(10, bool); rv[5] = False
    after = x.copy(); after[7] = np.nan
    # Supplied supports can be mapped from longer native records: the first
    # evaluation frame may then be a valid interior source observation.
    def no_interpolation(*args, **kwargs):
        raise AssertionError('precomputed after_reference must be reused')
    monkeypatch.setattr(R.sigproc, 'at_times', no_interpolation)
    m = R.on_sensor_grid(x, x, np.arange(10) / 10, 10., sensor_support=sv,
                         reference_support=rv, after_reference=after, edge_guard_s=.3)
    np.testing.assert_array_equal(support(m), ~np.isin(np.arange(10), [3, 5, 7]))
    assert m['edge_guard_s'] == .3


def test_validation_support_window_and_defined_cohort():
    x = np.arange(10.)
    before, after, reference = np.ones((3, 10), bool)
    before[2] = after[4] = reference[6] = False
    window = np.arange(10) < 8
    m = R.validation(x, -x, x, 10., name='force', before_valid=before,
                     after_valid=after, reference_valid=reference, window=window,
                     clock='reference', origin_s=5.)
    np.testing.assert_array_equal(support(m), ~np.isin(np.arange(10), [2, 4, 6, 8, 9]))
    assert m['coverage'] == 5 / 8 and m['origin_s'] == 5.
    assert R.values(m) == pytest.approx((1., -1.))
    assert 'rms' not in m


def test_collection_namespaces_lookup_and_withheld_banner():
    x = np.arange(10.)
    m = compare(x, x, x, x, name='pelvis')
    raw = dict(feet={'L_Foot': dict(reporting=dict(pair=m), decision_metrics=dict(ncc=(.2, .3)))},
               Newton=dict(reporting={'pelvis': m}))
    collected = R.collect(raw)
    assert set(collected) == {'feet.L_Foot.pair', 'Newton.pelvis'}
    assert R.collect_decisions(raw) == {'feet.L_Foot': {'ncc': (.2, .3)}}
    assert R.find(collected, name='pelvis', path='Newton') == m
    with pytest.raises(ValueError, match='Ambiguous'):
        R.find(collected, name='pelvis')
    banner = R.summary_html(collected, {'L_Foot': 'duplicate'})
    assert 'L_Foot' not in banner and 'Newton / pelvis' in banner
    assert '10 common frames' in banner
    nested = {'take': dict(reporting={'L_Foot': dict(pair=m)})}
    assert R.aggregate(nested)['L_Foot.pair']['paired_count'] == 1


def test_underpressure_newton_reporting_is_idempotent_and_excludes_filled_frames(monkeypatch):
    import copy
    from audits.underpressure import metrics, settings, signals
    monkeypatch.setattr(settings, 'NEWTON_REFS', ['pelvis'])
    monkeypatch.setattr(signals, 'NEWTON_REFS', ['pelvis'])
    monkeypatch.setattr(metrics.P, 'REPORT_EDGE_S', .1)
    monkeypatch.setattr(settings, 'EDGE_S', .1, raising=False)
    n, fps = 50, 10.
    t = np.arange(n) / fps
    x = np.sin(t)
    sig = dict(t_xsens=t, fps_xsens=fps, fps_insole=fps, force_sum_lp=x,
               newton_refs_lp={'pelvis': x})
    for foot in settings.FEET:
        filled = np.zeros(n, bool); filled[20] = True
        sig[foot] = dict(t=t, data=np.ones(n, bool), filled=filled,
                         seg=dict(tau=t, segs=[(0, n)]))
    cor = dict(force_sum_lp=x, newton_ncc={'pelvis': .123})
    metrics.newton_report(sig, cor)
    first = copy.deepcopy(cor['decision_metrics'])
    assert first['ncc']['pelvis'][1] == .123
    keep = support(cor['reporting']['pelvis'])
    assert not keep[20] and keep[[19, 21]].all()
    metrics.newton_report(sig, cor)
    assert cor['decision_metrics'] == first
    assert cor['newton_ncc']['pelvis'] == pytest.approx(1.)


def test_underpressure_decision_shape_and_repeated_foot_reporting(monkeypatch):
    from audits.underpressure.metrics import foot_report
    monkeypatch.setattr(P, 'FOOT_CHANNELS', ['acc', 'angvel'], raising=False)
    monkeypatch.setattr(P, 'INSOLE_ACC_SIGNAL', 'body')
    t = np.arange(30) / 10.
    channels = dict(acc=np.sin(t), angvel=np.cos(t))
    series = np.column_stack(list(channels.values()))
    s = dict(t=t, imu_data=np.ones(30, bool), acc_data=np.ones(30, bool), gyr_data=np.ones(30, bool))
    out = dict(ncc=dict(official=.1, single=.2, segmented=None), ncc_corr=.2,
               rms=(1., 2.), margin=.5, ncc_channels={c: (.1, .2) for c in channels})
    for _ in range(2):
        foot_report(out, s, t, 10., 0, series, series, channels, channels, t, series)
        assert R.decision(out) == (.1, .2)
        assert out['decision_metrics']['ncc_candidates']['single'] == .2
        assert out['reporting']['channels']['acc']['clock'] == 'insole'


def test_prefixed_gain_headers_and_rms_histogram_cohorts(tmp_path):
    indexpage.write_index(tmp_path, 'Treadmill', '', [('', ['Take']), ('Treadmill', ['L NCC Δ', 'R NCC Δ'])],
                          [([['A'], indexpage.GainCell(.1, .2), indexpage.GainCell(.2, .3)], None)])
    page = (tmp_path / 'index.html').read_text()
    for side in ('L', 'R'):
        assert f'>{side} NCC Δ</th>' in page
        assert f'data-gain-relative-label="{side} NCC ↑ (%)"' in page
    rows = [indexpage.rms_cells(1., 2.), indexpage.rms_cells(3., None)]
    assert 'n 1,' in indexpage.column_histogram([r[0] for r in rows])[1]
    assert 'n 1,' in indexpage.column_histogram([r[1] for r in rows])[1]


def test_release_config_preserves_comments_and_never_overwrites_source(tmp_path):
    import yaml
    from audit_core import runner
    source, dest = tmp_path / 'input.yaml', tmp_path / 'config.yaml'
    text = '# Context\ndata:\n  dir: INPUT # raw observations\noutput:\n  dir: OUTPUT\n'
    source.write_text(text)
    runner.copy_config(source, dest)
    assert '# Context' in dest.read_text() and '# raw observations' in dest.read_text()
    assert yaml.safe_load(dest.read_text())['data']['dir'] == 'DATA_DIR'
    assert source.read_text() == text
    with pytest.raises(ValueError, match='destination'):
        runner.copy_config(source, source)
    from audit_core.alignfile import portable_settings
    with pytest.raises(ValueError, match='Unclassified'):
        portable_settings({'new_section': {'new_path': '/INPUT'}})


def test_alignment_serializer_has_one_metadata_copy_and_compact_support(tmp_path):
    import json
    from audit_core import alignfile
    x = np.arange(10.)
    m = compare(x, x, x, x)
    cfg = tmp_path / 'input.yaml'
    cfg.write_text('data: {dir: INPUT}\nreporting: {edge_guard_s: 0.1}\n')
    nested = dict(reporting={'pair': m}, decision_metrics={'ncc': [.2, .3]})
    take = dict(feet={'L_Foot': nested}, reporting={'L_Foot.pair': m}, decision_metrics={})
    path = tmp_path / 'alignment.json'
    alignfile.write(path, cfg, {}, [], [], description='test', model={}, takes={'take': take})
    text = path.read_text()
    assert text.count('"support_runs"') == 1
    assert '"support_runs": [[0,10]]' in text
    assert json.loads(text)['takes']['take']['feet']['L_Foot'] == {}
    with pytest.raises(ValueError, match='canonical'):
        alignfile.write(path, cfg, {}, [], [], description='test', model={}, takes={'take': {}})
    with pytest.raises(ValueError, match='match'):
        alignfile.add_reporting({'take': {}}, [('other', {})])


def test_gain_toggle_executes_without_changing_offset_controls():
    import json
    import shutil
    import subprocess
    node = shutil.which('node')
    if not node:
        pytest.skip('Node.js unavailable for JavaScript behavior check')
    harness = r'''
const assert = require('assert');
let radios = ['delta', 'relative'].map(value => ({value, checked: false,
  addEventListener(_, fn) {this.change = fn;}}));
let content = {dataset: {gainRelative: '12.3%', gainDelta: '0.123'}, innerHTML: '0.123'};
let cell = {dataset: {gainKeyRelative: '.123', gainKeyDelta: '.0123', key: '.0123'}};
let head = {dataset: {gainRelativeLabel: 'L NCC ↑ (%)', gainDeltaLabel: 'L NCC Δ'}, textContent: 'L NCC Δ'};
let histHead = {dataset: {tip: 'absolute cohort'}};
let views = ['delta', 'relative'].map(gainView => ({dataset: {gainView, tip: gainView + ' cohort'},
  hidden: gainView !== 'delta', closest() {return histHead;}}));
let offset = {value: 'fit', checked: true};
let sorted = {dataset: {dir: 'asc'}};
let tip = {style: {display: 'block'}};
let sorts = 0;
function sortIndex(h, direction) {assert.equal(h, sorted); assert.equal(direction, 1); sorts++;}
const document = {
  querySelectorAll(s) {return ({'input[name="ncc-gain"]': radios,
    '[data-gain-relative]': [content], 'td[data-gain-key-relative]': [cell],
    '[data-gain-view]': views, 'th[data-gain-header]': [head]})[s] || [];},
  querySelector(s) {return s === 'th[data-dir]' ? sorted : null;},
  getElementById() {return tip;}
};
eval(SOURCE);
radios[1].checked = true; radios[1].change();
assert.equal(head.textContent, 'L NCC ↑ (%)'); assert.equal(cell.dataset.key, '.123');
assert.equal(content.innerHTML, '12.3%'); assert.equal(views[1].hidden, false);
assert.equal(histHead.dataset.tip, 'relative cohort');
radios[1].checked = false; radios[0].checked = true; radios[0].change();
assert.equal(head.textContent, 'L NCC Δ'); assert.equal(cell.dataset.key, '.0123');
assert.equal(content.innerHTML, '0.123'); assert.equal(views[0].hidden, false);
assert.equal(views[1].hidden, true); assert.equal(sorts, 2);
assert.deepEqual(offset, {value: 'fit', checked: true});
'''
    script = harness.replace('SOURCE', json.dumps(indexpage.INDEX_GAIN_JS))
    subprocess.run([node], input=script, text=True, check=True, capture_output=True)


@pytest.mark.parametrize('negative', [dict(review_verdict={'status':'known_wrong_correction'}),
    dict(flags=['manual negative control']), dict(take_flags=['known wrong correction'])])
def test_quality_summary_excludes_known_wrong_controls_but_keeps_advisory_flags(negative):
    from audit_core import reporting
    metric = lambda a, b: dict(kind='paired', ncc=dict(released=a, corrected=b))
    takes = dict(good=dict(reporting={'pair': metric(.2, .8)}),
                 advisory=dict(flags=['weak motion'], reporting={'pair': metric(.4, .6)}),
                 wrong=dict(**negative, reporting={'pair': metric(-1., 1.)}))
    summary = reporting.aggregate(takes)['pair']
    assert summary['paired_count'] == 2
    assert summary['excluded_count'] == 1
    assert summary['median_ncc']['corrected'] == pytest.approx(.7)
    included, excluded = reporting.summary_cohort(takes)
    assert set(included) == {'good', 'advisory'}
    assert set(excluded) == {'wrong'}
    assert len(takes) == 3


def test_foot_quality_summary_excludes_all_pairs_of_a_negative_control():
    def take(a, b, **extra):
        metric = dict(kind='paired', ncc=dict(released=a, corrected=b),
                      rms=dict(released=2., corrected=1.))
        return dict(reporting={'L_Foot.pair': metric, 'R_Foot.pair': metric}, **extra)
    takes = dict(healthy=take(.2, .8), advisory=take(.4, .6, flags=['weak motion']),
                 wrong=take(-1., 1., review_verdict={'status': 'known_wrong_correction'}))
    summary = R.foot_pair_summary(takes)
    assert summary['count'] == 4
    assert summary['median_ncc']['corrected'] == pytest.approx(.7)
    assert list(summary['excluded_takes']) == ['wrong']
    assert '4 foot pairs' in R.foot_summary_text(takes)
