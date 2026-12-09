"""Shared workflow contracts: decisions, missing-sample policies and isolated state."""

import importlib
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

from audit_core import deleva, figures, fitting, geometry, pageshell, pipeline, reporting, resampling, runner, takefigure
from audit_core import params as P
from audit_core.configspec import Grid
from audits.prism.settings import load_config


def test_configuration_replacement_overlay_and_exception_restore():
    previous = dict(P.current())
    with P.scope({'EDGE_S': .25, 'SITE_RATES_PPM': 'first audit'}):
        outer = P.current()
        with pytest.raises(TypeError):
            outer.settings['EDGE_S'] = 1
        P.apply({'REPORT_EDGE_S': .1})
        assert P.EDGE_S == .25 and P.REPORT_EDGE_S == .1
        with pytest.raises(RuntimeError):
            with P.scope({'EDGE_S': .75}):
                assert P.EDGE_S == .75
                assert not hasattr(P, 'SITE_RATES_PPM')
                assert P.INSOLE_ACC_SIGNAL == 'vqf_world'
                raise RuntimeError('restore even after a failed audit')
        assert P.EDGE_S == .25 and P.SITE_RATES_PPM == 'first audit'
        assert dict(outer) == {'INSOLE_ACC_SIGNAL': 'vqf_world', 'EDGE_S': .25,
                               'SITE_RATES_PPM': 'first audit'}
    assert dict(P.current()) == previous


def test_dataset_styles_are_selected_by_configuration_not_import_order():
    saved = [dict(figures.PAIR_LABELS), dict(figures.PAIR_COLORS),
             dict(figures.NEWTON_LABELS), list(figures.GROUP_BG)]
    try:
        with P.scope({}):
            for name in ('kedl', 'underpressure', 'prism', 'humaps', 'wgpd', 'hgom', 'step2motion'):
                before = [dict(figures.PAIR_LABELS), dict(figures.PAIR_COLORS),
                          dict(figures.NEWTON_LABELS), list(figures.GROUP_BG)]
                module = importlib.import_module(f'audits.{name}.settings')
                importlib.reload(module)
                assert before == [figures.PAIR_LABELS, figures.PAIR_COLORS,
                                  figures.NEWTON_LABELS, figures.GROUP_BG]
                _, settings = module.load_config(ROOT / f'cfg/audit_{name}.yaml')
                module.apply_settings(settings)
                if name == 'kedl':
                    assert figures.NEWTON_LABELS['pelvis'] == 'OMC pelvis'
                    assert len(figures.GROUP_BG) == 7
                elif name == 'underpressure':
                    assert figures.NEWTON_LABELS['pelvis'] == 'Pelvis origin'
                    assert 'Treadmill' not in figures.PAIR_COLORS
                    assert len(figures.GROUP_BG) == 4
                elif name == 'prism':
                    assert 'pelvis' not in figures.NEWTON_LABELS
                    assert figures.GROUP_BG == list(figures.DEFAULT_GROUP_BG)
                elif name == 'step2motion':
                    assert figures.NEWTON_LABELS == {'hips': 'Hips joint'}
    finally:
        for target, values in zip((figures.PAIR_LABELS, figures.PAIR_COLORS, figures.NEWTON_LABELS), saved[:3]):
            target.clear()
            target.update(values)
        figures.GROUP_BG[:] = saved[3]


@pytest.mark.parametrize('gapped', [False, True])
def test_pair_pipeline_matches_explicit_common_support_selection(gapped):
    """Shared orchestration retains masks/order and compares explicit common decision samples."""
    _, settings = load_config(ROOT / 'cfg/audit_prism.yaml')
    settings.update(CORR_RATES_PPM=Grid(np.arange(-200., 201., 100.), 200.),
                    CORR_OFFSETS_MS=Grid(np.arange(-20., 21., 2.), 10.),
                    CP_MAX_SHIFT_S=.15, CP_MIN_SPLIT_S=2., CP_MIN_COMMON_S=.5,
                    MIN_ACTIVE_S=.1, MIN_SEARCH_S=1., EDGE_S=.1)
    with P.scope(settings):
        fps = 50.
        t = np.arange(800) / fps
        wave = lambda x: np.column_stack([np.sin(x * 4.3) + .3 * np.cos(x * 8.1), np.cos(x * 2.7)])
        ref = wave(t)
        ins = wave(t - np.where(t < 8., .04, -.04))
        sensor, reference = np.ones((2, len(t)), bool)
        if gapped:
            sensor[90:110] = False
            reference[270:285] = False
        decision = sensor.copy()
        decision[:30] = decision[-30:] = False

        def legacy_fit(cuts, shifts):
            corr = fitting.correct(ins, ref, cuts, shifts, fps, use=sensor, ref_use=reference)
            tau = fitting.corrected_times(len(ins), fps, corr)
            at = pipeline.sigproc.CubicReference.from_samples(ref, fps, reference).guard(edge_s=P.EDGE_S).at(tau)
            use = decision & np.isfinite(at).all(axis=1)
            return corr, pipeline.sigproc.ncc0(ins[use], at[use]), tau, at, use

        def compare(first, second):
            common = first[4] & second[4]
            return dict(status='ok', ncc=[pipeline.sigproc.ncc0(ins[common], fit[3][common])
                                         for fit in (first, second)])

        edge = pipeline.sigproc.breakpoint_scored(len(ins), fps)

        def whole_shift(a, b):
            lo, hi = max(int(a), edge.start), min(int(b), edge.stop)
            if hi - lo < 2:
                lo, hi = int(a), int(b)
            return fitting.best_constant_shift(ins, ref, fps, sl=slice(lo, hi),
                                               use=sensor, ref_use=reference)

        # Keep the comparison oracle independent of the pipeline's support implementation.
        tests, cuts, shifts = fitting.find_breakpoints(ins, ref, fps, use=sensor, ref_use=reference)
        cuts, shifts, best = fitting.merge_drift(tests, cuts, shifts, legacy_fit, compare=compare,
                                                 whole_shift=whole_shift)
        cuts, shifts, best = fitting.identifiability_gate(tests, cuts, shifts, best, legacy_fit,
                                                          compare=compare, whole_shift=whole_shift)
        cuts, shifts, best, check = fitting.misfit_check(tests, cuts, shifts, best, legacy_fit,
                                                         compare=compare, whole_shift=whole_shift)
        selected = pipeline.fit_pair(ins, ref, fps, decision, use=sensor, ref_use=reference)
        assert selected.breakpoints == cuts and selected.shifts == shifts and selected.check == check
        for key in ('offsets', 'rates', 'centres', 'fit_status', 'fine_samples'):
            np.testing.assert_equal(selected.best[0][key], best[0][key])
        for got, expected in zip(selected.best[1:], best[1:]):
            np.testing.assert_equal(got, expected)
        assert not selected.best.use[~decision].any()


def test_pair_fit_profiles_breakpoint_locations_once(monkeypatch):
    """Candidate refits skip the cut profile; only the selected map pays for it."""
    _, settings = load_config(ROOT / 'cfg/audit_prism.yaml')
    settings.update(CORR_RATES_PPM=Grid(np.arange(-200., 201., 100.), 200.),
                    CORR_OFFSETS_MS=Grid(np.arange(-20., 21., 2.), 10.),
                    CP_MAX_SHIFT_S=.15, CP_MIN_SPLIT_S=2., CP_MIN_COMMON_S=.5,
                    MIN_ACTIVE_S=.1, MIN_SEARCH_S=1., EDGE_S=.1)
    with P.scope(settings):
        fps = 50.
        t = np.arange(800) / fps
        wave = lambda x: np.column_stack([np.sin(x * 4.3) + .3 * np.cos(x * 8.1), np.cos(x * 2.7)])
        ref = wave(t)
        ins = wave(t - np.where(t < 8., .04, -.04))
        calls = []
        original = fitting.breakpoint_locations
        def counted(*args, **kwargs):
            calls.append(1)
            return original(*args, **kwargs)
        monkeypatch.setattr(fitting, 'breakpoint_locations', counted)
        selected = pipeline.fit_pair(ins, ref, fps, np.ones(len(t), bool))
        assert len(calls) == 1
        assert 'breakpoint_locations' in selected.best.correction


def test_segment_resampling_overlap_gaps_and_standalone_agree():
    import reconstruct
    values = np.arange(6.)
    corr = dict(segs=[(0, 3), (3, 6)], centres=[0., 0.], offsets=[0., 1000.], rates=[0., np.nan])
    grid = np.arange(-.5, 4., .25)
    result = fitting.warp(values, 2., corr, grid)
    # At .5 and 1 s, the later segment owns the overlapping time interval.
    assert result[4] == 3 and result[6] == 4 and result[8] == 5
    assert np.isnan(result[0]) and np.isnan(result[9:]).all()
    segments = [dict(start_frame=a, end_frame=b, centre_s=c, offset_ms=d, rate_ppm=r)
                for (a, b), c, d, r in zip(corr['segs'], corr['centres'], corr['offsets'], (0., None))]
    times, ids = reconstruct.segment_times(segments, len(values), 2.)
    np.testing.assert_equal(reconstruct.resample(values, times, ids, grid)[:, 0], result)
    corr['offsets'][1] = -1000.
    result = fitting.warp(values, 2., corr, grid)
    assert np.isnan(result[(grid > 1.) & (grid < 2.5)]).all()


def test_missing_sample_policies_remain_distinct():
    times, grid = np.arange(5.), np.arange(0., 4.1, .5)
    values = np.array([0., 1., np.nan, 3., 4.])
    expected = np.array([0., .5, 1., np.nan, np.nan, np.nan, 3., 3.5, 4.])
    for policy in ('propagate', 'neighbors', 'filled_neighbors'):
        np.testing.assert_equal(resampling.on_grid(values, times, [(0, 5)], grid, missing=policy), expected)
    np.testing.assert_equal(resampling.on_grid(values, times, [(0, 5)], grid, missing='bridge'), grid)
    # Exact observations survive under every policy; no policy extrapolates a singleton.
    single = np.array([np.nan, 2., np.nan])
    np.testing.assert_equal(resampling.on_grid(single, times[:3], [(0, 3)], grid[:5], missing='neighbors'),
                            [np.nan, np.nan, 2., np.nan, np.nan])
    assert resampling.on_grid(single, times[:3], [(0, 3)], grid[:5], missing='filled_neighbors')[2] == 2.


def test_marker_geometry_and_mass_weighting_preserve_physical_invariants():
    markers = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    rotations = Rotation.from_euler('xyz', [[0., 0., 0.], [.2, -.4, .7], [-.5, .2, -.3]])
    points = np.stack([r.apply(markers) + translation for r, translation in
                       zip(rotations, ([0., 0., 0.], [2., 3., -1.], [-1., 4., 2.]))])
    np.testing.assert_allclose(geometry.rigid_rotation(points).as_matrix(), rotations.as_matrix(), atol=1e-14)
    rng = np.random.default_rng(5)
    landmarks = {(name, side): rng.normal(size=(5, 3)) for row in deleva.DE_LEVA.values()
                 for name in row[:2] for side in ('L', 'R', None)}
    for gender in ('female', 'male'):
        center = deleva.centre_of_mass(lambda name, side: landmarks[name, side], gender)
        moved = deleva.centre_of_mass(lambda name, side: 2 * landmarks[name, side] + [1., 2., -3.], gender)
        np.testing.assert_allclose(moved, 2 * center + [1., 2., -3.], atol=1e-14)


def test_report_view_does_not_mutate_decision_result():
    result = dict(ncc=(.2, .7), rms=(2., 1.), margin=.1)
    comparison = dict(ncc=dict(released=.3, corrected=.8), rms=dict(released=3., corrected=1.5))
    report = reporting.with_reporting(result, comparison)
    assert result == dict(ncc=(.2, .7), rms=(2., 1.), margin=.1)
    assert reporting.decision(report) == result['ncc']
    assert report['ncc'] == (.3, .8) and report['rms'] == (3., 1.5)


def test_staged_page_metadata_uses_slots_and_preserves_figure_html(tmp_path):
    source, target = tmp_path / 'staged.html', tmp_path / 'release/page.html'
    payload = '<script>const nested = "<details>kept</details>";</script>'
    source.write_text(payload + pageshell.PENDING_REPORTING + pageshell.PENDING_BANNER + '<div id="toolbar">')
    pageshell.finalize_metadata(source, target, banner='<div>final decision</div>')
    assert target.read_text() == payload + '<div>final decision</div><div id="toolbar">'
    assert pageshell.PENDING_BANNER in source.read_text()
    source.write_text(payload)
    with pytest.raises(ValueError, match='exactly one'):
        pageshell.finalize_metadata(source, target)


@pytest.mark.parametrize('banner', ['', '<aside>Foot pose warning</aside>'])
def test_staged_pages_match_legacy_banner_placement(tmp_path, banner):
    """Exercise the writer, not just manually ordered slots, with and without a warning."""
    _, settings = importlib.import_module('audits.humaps.settings').load_config(ROOT / 'cfg/audit_humaps.yaml')
    x = np.arange(4.)
    comparison = reporting.paired_metrics(x, x, x, x, fps=10., window=np.ones(4, bool))
    panels = takefigure.Panels()
    panels.reporting = {'L_Foot': comparison}
    for col in (None, 'wide'):
        p = panels.add('signal', title='Signal', col=col)
        p['lines'].append(figures.line(x, x, 'sensor', figures.C0))
    uuid = r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}'
    with P.scope(settings):
        expected = pageshell.write_pages(tmp_path / 'legacy', 'subject', 'take', panels, 'Take', 'Search',
                                         None, None, '')
        staged = pageshell.write_pages(tmp_path / 'staged', 'subject', 'take', panels, 'Take', 'Search',
                                       None, None, '', pending_metadata=True)
    for path in (staged, staged.with_name('take_search.html')):
        target = tmp_path / 'final' / 'subject' / path.name
        pageshell.finalize_metadata(path, target, banner=banner, comparisons=panels.reporting)
        old = expected.with_name(path.name).read_text().replace('<div id="toolbar">',
                                                               banner + '<div id="toolbar">', 1)
        assert re.sub(uuid, 'PLOT_UUID', target.read_text()) == re.sub(uuid, 'PLOT_UUID', old)


@pytest.mark.parametrize('use_name', [False, True])
def test_job_progress_can_name_staged_results_without_changing_results(tmp_path, capsys, use_name):
    jobs = [(tmp_path / f'{i}.html', f'subject/take{i}', {}) for i in range(2)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        options = {'result_name': lambda result: result[1]} if use_name else {}
        results = runner.run_jobs(pool, lambda result: result, jobs, 'page', **options)
    log = capsys.readouterr().out
    assert results == jobs
    for path, name, _ in jobs:
        assert (name if use_name else str(path)) in log
    if use_name:
        assert str(tmp_path) not in log


def test_humaps_finalized_results_survive_staging_cleanup(tmp_path):
    from audits.humaps.pages import mark_pages

    out = tmp_path / 'release'
    out.mkdir()
    name = 'subject/take'
    summary = dict(withheld={}, reporting={})
    # Staging and final output have independent roots; publication cannot rely
    # on a staging path being relative to the release directory.
    with TemporaryDirectory(prefix='staging-', dir=tmp_path) as directory:
        stage = Path(directory)
        source = stage / f'{name}.html'
        source.parent.mkdir()
        search = source.with_name('take_search.html')
        source.write_text(pageshell.PENDING_REPORTING + pageshell.PENDING_BANNER + '<div id="toolbar">take</div>')
        search.write_text(pageshell.PENDING_BANNER + '<div id="toolbar">search</div>')
        results = [(source, name, summary)]
        mark_pages(results, {name: ['Foot pose warning']}, out)
        assert results == [(out / f'{name}.html', name, summary)]
        assert results[0][2] is summary
    assert not stage.exists()
    for target in (results[0][0], results[0][0].with_name('take_search.html')):
        text = target.read_text()
        assert 'Foot pose warning' in text and '<div id="toolbar">' in text
        assert '<!--audit-page-' not in text


def test_staging_uses_explicit_scratch_without_writing_source_or_output(tmp_path, monkeypatch):
    from audit_core import configspec
    source, scratch, output = (tmp_path / p for p in ('readonly-source', 'work', 'release'))
    source.mkdir();output.mkdir()
    monkeypatch.setattr(configspec, 'REPO_ROOT', source)
    monkeypatch.setenv('AUDIT_SCRATCH_DIR', str(scratch))
    with runner.staging_directory('humaps-pages', output_dirs=[output]) as stage:
        assert stage.is_relative_to(scratch / 'humaps-pages')
        (stage / 'temporary.html').write_text('pending')
        assert not list(source.iterdir()) and not list(output.iterdir())
    assert not stage.exists()


def test_staging_never_falls_back_to_release_output(tmp_path, monkeypatch):
    scratch, output = tmp_path / 'scratch', tmp_path / 'release'
    output.mkdir()
    monkeypatch.setenv('AUDIT_SCRATCH_DIR', str(scratch))
    original = Path.mkdir
    def deny(path, *args, **kwargs):
        if path == scratch / 'humaps-pages':
            raise PermissionError('read only')
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'mkdir', deny)
    with pytest.raises(RuntimeError, match='AUDIT_SCRATCH_DIR'):
        with runner.staging_directory('humaps-pages', output_dirs=[output]):
            pytest.fail('Unwritable scratch cannot silently choose another directory')
    assert not list(output.iterdir())


def test_staging_rejects_a_release_directory_override(tmp_path, monkeypatch):
    output = tmp_path / 'release'
    monkeypatch.setenv('AUDIT_SCRATCH_DIR', str(output))
    with pytest.raises(ValueError, match='outside audit_ws and release output'):
        with runner.staging_directory('humaps-pages', output_dirs=[output]):
            pytest.fail('Release directories cannot contain staging')
