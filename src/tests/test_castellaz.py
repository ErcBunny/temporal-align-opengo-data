"""Castellaz native readers, author synchronization, point selection and paired force checks."""

import copy
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.signal import chirp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from audit_core import fitting, params as P, reporting as R
from audits.castellaz import author_sync, data, fit, settings, signals


@pytest.fixture(autouse=True)
def configured():
    old = P.current()
    _, values = settings.load_config(ROOT / 'cfg/audit_castellaz.yaml')
    settings.apply_settings(values)
    yield
    P.configure(old)


def write_shoes(directory, counters):
    directory.mkdir(parents=True, exist_ok=True)
    for serial in sum(data.SHOES.values(), ()):
        table = pd.DataFrame({'Counter': counters, 'Gyr_X': np.ones(len(counters)),
            'Gyr_Y': np.zeros(len(counters)), 'Gyr_Z': np.zeros(len(counters)),
            'Acc_X': np.zeros(len(counters)), 'Acc_Y': np.zeros(len(counters)),
            'Acc_Z': np.full(len(counters), 9.81),
            'Fz': np.arange(len(counters), dtype=float) + 10})
        table.to_csv(directory / (serial + '.txt'), sep='\t', index=False)


def test_force_shoe_rollover_gap_and_clock_agreement(tmp_path):
    write_shoes(tmp_path, [65534, 65535, 0, 2])
    shoes = data.read_shoes(tmp_path)
    assert shoes['n_frames'] == 5 and shoes['counter_origin'] == 65534
    for sensor in shoes['sensors'].values():
        assert np.isnan(sensor['force'][3])
        np.testing.assert_equal(sensor['force'][[0, 1, 2, 4]], [10, 11, 12, 13])
    p = tmp_path / '01322316.txt'
    table = pd.read_csv(p, sep='\t')
    table.loc[0, 'Counter'] = 65533
    table.to_csv(p, sep='\t', index=False)
    with pytest.raises(ValueError, match='identical packet counters'):
        data.read_shoes(tmp_path)


def test_moticon_grid_and_units_are_preserved(tmp_path):
    header = ['time']
    for side in ('left', 'right'):
        header += [side + ' ' + c for c in [*[f'acceleration {a}[g]' for a in 'XYZ'],
            *[f'angular {a}[dps]' for a in 'XYZ'], 'total force[N]', 'pressure 1[N/cm²]']]
    table = pd.DataFrame(np.arange(3 * len(header)).reshape(3, -1), columns=header, dtype=float)
    table['time'] = [7., 7.01, 7.03]
    path = tmp_path / 'AllTrials.txt'
    path.write_text('# Measurement\n# ' + '\t'.join(header) + '\n' + table.to_csv(sep='\t', index=False, header=False))
    got = data.read_insole(path)
    assert got['n_frames'] == 4 and got['missing_rows'] == 1 and got['time_origin_s'] == 7
    np.testing.assert_equal(got['insoles']['L_Foot']['acc'][[0, 1, 3]], table.iloc[:, 1:4])
    assert np.isnan(got['insoles']['R_Foot']['values'][2]).all()
    observed = author_sync.apply(got['insoles']['L_Foot']['values'], 4,
        dict(initial_delay_frames=1, final_shift_frames=0), observed=True)
    expected = got['insoles']['L_Foot']['values'].copy()
    expected[2] = np.nan
    np.testing.assert_array_equal(observed, expected)


def test_mvnx_uses_normal_frames_named_segments_and_points(tmp_path):
    xml = '<mvnx xmlns="urn:test"><subject frameRate="120"><segments>'
    xml += ''.join(f'<segment label="{name}" id="{j+1}"><points><point label="p{name}">'
                   f'<pos_b>{j+1} 0 0</pos_b></point></points></segment>'
                   for j, name in enumerate(['RightFoot', 'Pelvis', 'LeftFoot']))
    sensor_labels = [f'Sensor{k}' for k in range(7)] + ['LeftFoot']
    xml += '</segments><sensors>' + ''.join(f'<sensor label="{name}"/>' for name in sensor_labels)
    xml += '</sensors><frames>'
    for typ in ('identity', 'tpose', 'tpose-isb'):
        xml += f'<frame time="0" index="" type="{typ}"><orientation>1 0 0 0</orientation><position>0 0 0</position></frame>'
    for j in range(2):
        xml += f'<frame time="{j*9}" index="{j}" type="normal"><orientation>1 0 0 0 1 0 0 0 1 0 0 0</orientation><position>1 2 3 4 5 6 7 8 9</position>'
        xml += '<sensorFreeAcceleration>' + ' '.join(str(k) for k in range(24)) + '</sensorFreeAcceleration><centerOfMass>1 2 3 4 5 6 7 8 9</centerOfMass></frame>'
    xml += '</frames></subject></mvnx>'
    path = tmp_path / 'AllTrials.mvnx'
    path.write_text(xml)
    got = data.read_mvnx(path)
    assert got['fps'] == 120 and got['position'].shape == (2, 2, 3)
    np.testing.assert_equal(got['position'][0], [[7, 8, 9], [1, 2, 3]])
    np.testing.assert_equal(got['points'][('LeftFoot', 'pLeftFoot')], [3, 0, 0])
    reordered = xml.replace('<sensor label="Sensor0"/>', '<sensor label="LeftFoot"/>').replace(
        '<sensor label="LeftFoot"/></sensors>', '<sensor label="Sensor0"/></sensors>')
    path.write_text(reordered)
    with pytest.raises(ValueError, match='sensor 8.*LeftFoot'):
        data.read_mvnx(path)
    path.write_text(xml.replace('index="1"', 'index="2"'))
    with pytest.raises(ValueError, match='consecutive'):
        data.read_mvnx(path)


def test_foot_points_follow_underpressure_and_heel_extension():
    points = {
        ('LeftFoot', 'jLeftAnkle'): np.array([0., 0., 0.]),
        ('LeftFoot', 'pLeftHeelFoot'): np.array([-0.04, 0., -0.11]),
        ('LeftFoot', 'jLeftBallFoot'): np.array([0.18, 0., -0.09]),
        ('LeftFoot', 'pLeftHeelCenter'): np.array([0., 0., -0.12]),
        ('LeftToe', 'pLeftToe'): np.array([0.05, 0., -0.01]),
    }
    heel, toe = points[('LeftFoot', 'pLeftHeelFoot')], points[('LeftFoot', 'jLeftBallFoot')] + points[('LeftToe', 'pLeftToe')]
    np.testing.assert_allclose(signals.insole_point(points, 'Left'), heel + 0.5 * (toe - heel))
    np.testing.assert_allclose(signals.forceshoe_point(points, 'Left'), [0., 0., -0.14])


def test_display_curve_keeps_endpoints_spikes_and_gaps():
    from audit_core import figures
    x = np.arange(1000.)
    y = np.sin(x / 10.)
    y[500] = 100.
    y[300:320] = np.nan
    dx, dy = figures.display_curve(x, y, 100)
    assert len(dx) <= 120
    assert np.isnan(dy).any()
    assert np.nanmax(dy) == 100.
    assert dx[0] == x[0] and dx[-1] == x[-1]
    full_x, full_y = figures.display_curve(x, y, None)
    assert full_x is x and full_y is y


@pytest.mark.parametrize('x,y,expected', [
    ([1,2,3], [0,0,1,2,3], 2),
    ([0,0,0,1,2,3,0,0], [1,2,3,0], -3),
    ([0,1,2,3], [1,2,3,0,0,0,0,1,2,3,0,0], -1),
    ([0,1,0], [-1,0,-1], 1),
])
def test_author_finddelay_matlab_examples_and_absolute_peak_ties(x,y,expected):
    assert author_sync.finddelay(x,y) == expected


def test_author_finddelay_rejects_roundoff_level_coefficients_and_preserves_scale():
    from math import comb
    a=np.array([comb(32,k) for k in range(33)],float)
    b=a*(-1.)**np.arange(33)
    assert author_sync.finddelay(a,b)==0
    for scale in (1e-250,1.,1e250):
        assert author_sync.finddelay(np.array([1,2,3])*scale,np.array([0,0,1,2,3])*scale)==2
    assert author_sync.finddelay([0,0,1],[1])==-2
    assert author_sync.finddelay([0,0,0],[1])==0


def test_author_force_offset_dependency_has_clear_error_and_validates_metadata(tmp_path):
    raw=tmp_path/'Data/Subject42/raw'
    raw.mkdir(parents=True)
    with pytest.raises(ValueError,match='getSubjectData.m beside the Data/'):
        data.author_force_offset(raw)
    metadata=tmp_path/'getSubjectData.m'
    metadata.write_text('switch subjectNum\ncase 42\nparams.offset = [0 0 12.5];\notherwise\nend\n')
    assert data.author_force_offset(raw)==12.5
    metadata.write_text('switch subjectNum\ncase 42\nparams.offset = [0 0 NaN];\notherwise\nend\n')
    with pytest.raises(ValueError,match='vertical-only'):
        data.author_force_offset(raw)


def test_author_crop_is_one_based_and_drift_warp_has_published_direction():
    raw = np.arange(20., dtype=float)
    sync = dict(initial_delay_frames=3, final_shift_frames=2)
    expected = 2 + np.arange(10)/(1+2/9)
    np.testing.assert_allclose(author_sync.apply(raw,10,sync), expected)
    np.testing.assert_allclose(author_sync.apply(raw,10,sync,observed=True), expected)
    raw[5] = np.nan
    processed = author_sync.apply(raw,10,sync)
    observed = author_sync.apply(raw,10,sync,observed=True)
    assert np.isfinite(processed).all() and np.isnan(observed).any()
    compressed = dict(initial_delay_frames=3, final_shift_frames=-2)
    assert np.isfinite(author_sync.apply(np.arange(20.),10,compressed)).all()
    assert np.isnan(author_sync.apply(np.arange(20.),10,compressed,observed=True)[-1])


def test_author_terminal_delay_calls_keep_matlab_unequal_lengths(monkeypatch):
    calls=[]
    def delay(x,y):
        calls.append((np.array(x),np.array(y)))
        return 7 if len(calls)==1 else -2
    monkeypatch.setattr(author_sync,'finddelay',delay)
    result=author_sync.delays(np.arange(100.),np.arange(120.)+1000)
    assert result['initial_delay_frames']==7 and result['final_shift_frames']==2
    np.testing.assert_equal(calls[0][0],np.arange(10.))
    np.testing.assert_equal(calls[1][0],np.arange(89.,100.))
    np.testing.assert_equal(calls[1][1],np.arange(96.,106.)+1000)


def test_author_resample_preserves_grid_and_constant_interior():
    x=np.ones((1200,3))
    y=author_sync.resample_mvn(x,120.)
    assert y.shape==(1000,3)
    np.testing.assert_allclose(y[20:-20],1,atol=.001)


def test_author_processing_fills_happen_before_crop():
    raw=np.array([0.,10.,np.nan,30.,40.,50.,60.])
    sync=dict(initial_delay_frames=3,final_shift_frames=0)
    np.testing.assert_equal(author_sync.apply(raw,4,sync),[20.,30.,40.,50.])
    assert np.isnan(author_sync.apply(raw,4,sync,observed=True)[0])


def test_author_sync_preserves_missing_row_gap_without_shifting_later_rows():
    raw=np.arange(12.,dtype=float).reshape(6,2)
    raw[2]=np.nan
    sync=dict(initial_delay_frames=1,final_shift_frames=0)
    observed=author_sync.apply(raw,6,sync,observed=True)
    processing=author_sync.apply(raw,6,sync)
    assert np.isnan(observed[2]).all()
    np.testing.assert_array_equal(observed[[0,1,3,4,5]],raw[[0,1,3,4,5]])
    np.testing.assert_array_equal(processing[2],[4.,5.])
    # A fractional drift query over the missing frame also stays unobserved.
    warped=author_sync.apply(raw,6,dict(initial_delay_frames=1,final_shift_frames=1),observed=True)
    assert np.isnan(warped[2:4]).all()
    np.testing.assert_allclose(warped[4,0],6+2*(4/1.2-3),atol=1e-9)


def test_author_synchronize_wires_left_references_and_shared_maps(monkeypatch):
    n=20
    parts={}
    for j,serial in enumerate(sum(data.SHOES.values(),())):
        parts[serial]=dict(force=np.arange(n,dtype=float)+10*j,
            acc=np.column_stack([np.arange(n)+j,np.full(n,j),np.ones(n)]))
    insoles={}
    for j,(foot,side) in enumerate(zip(data.SHOES,('left','right'))):
        cols=[side+' '+c for c in [*[f'acceleration {a}[g]' for a in 'XYZ'],
            *[f'angular {a}[dps]' for a in 'XYZ'],'total force[N]']]
        values=np.arange(30*7,dtype=float).reshape(30,7)+100*j
        insoles[foot]=dict(columns=cols,values=values,force=values[:,-1])
    motion=dict(fps=120.,left_sensor_free_acc=np.arange(90.).reshape(30,3),
        position=np.arange(180.).reshape(30,2,3),quaternion=np.ones((30,2,4)),com=np.ones((30,9)))
    raw=dict(shoes=dict(n_frames=n,missing_rows=0,sensors=parts),motion=motion,
             insoles_rows=insoles,right_force_offset_n=12.5)
    calls=[]
    pi=dict(initial_delay_frames=3,final_shift_frames=2)
    mv=dict(initial_delay_frames=4,final_shift_frames=-1)
    def delays(x,y):
        calls.append((np.array(x),np.array(y)))
        return pi if len(calls)==1 else mv
    monkeypatch.setattr(author_sync,'delays',delays)
    monkeypatch.setattr(author_sync,'resample_mvn',lambda x,fps: x.copy())
    synced,reference,metadata=author_sync.synchronize(raw)
    np.testing.assert_array_equal(calls[0][0],parts['01321169']['force']+parts['01322259']['force'])
    np.testing.assert_array_equal(calls[0][1],insoles['L_Foot']['force'])
    np.testing.assert_allclose(calls[1][0],np.linalg.norm(parts['01321169']['acc']+parts['01322259']['acc'],axis=1))
    np.testing.assert_allclose(calls[1][1],np.linalg.norm(motion['left_sensor_free_acc'],axis=1))
    for foot in data.SHOES:
        np.testing.assert_allclose(synced[foot]['values'],author_sync.apply(insoles[foot]['values'],n,pi,observed=True),equal_nan=True)
    np.testing.assert_allclose(reference['position'],author_sync.apply(motion['position'],n,mv))
    assert metadata['insole'] is pi and metadata['mvn'] is mv
    assert metadata['force_validation_independent'] is False


def force_fixture():
    fps, rfps = 100., 100.
    n, nr = 2000, 2000
    t, rt = np.arange(n) / fps, np.arange(nr) / rfps
    mass = 70.
    wave = lambda q, side: 300 + 110 * chirp(q, f0=.3 + .07 * side, f1=2.3, t1=20)
    sig = dict(t_reference=rt)
    data = dict(fps=fps, reference_fps=rfps, mass_kg=mass, right_force_offset_n=0.,
                info={'forceshoe_serials': {
                    'L_Foot': dict(anterior='La', posterior='Lp'),
                    'R_Foot': dict(anterior='Ra', posterior='Rp')}},
                shoes={'sensors': {}})
    res = {}
    for j, foot in enumerate(data['info']['forceshoe_serials']):
        force = wave(t, j)
        force[700:720] = np.nan
        sig[foot] = {'force': force}
        res[foot] = dict(segs=[(0, n)], offsets=[0.], centres=[0.], rates=[0.])
        res[f'{foot[0]}_ForceShoe'] = dict(segs=[(0, n)], offsets=[0.], centres=[0.], rates=[0.])
        for serial in data['info']['forceshoe_serials'][foot].values():
            data['shoes']['sensors'][serial] = {'force': wave(t, j) / 2}
    sig['newton_reference'] = sum(wave(rt, j) for j in range(2)) / mass
    return data, sig, res


def test_force_checks_keep_corrections_separate_and_use_common_frames():
    d, sig, res = force_fixture()
    frozen = copy.deepcopy(res)
    nw, fw, cross = fit.force_checks(d, sig, res)
    assert res == frozen
    assert nw['ncc']['com'][1] > .999
    assert fw['ncc']['forceshoe'][1] > .999
    for foot in sigproc_feet():
        assert cross[foot]['ncc'][1] > .999
    altered = copy.deepcopy(sig)
    altered['newton_reference'][:] = np.nan
    nw2, fw2, cross2 = fit.force_checks(d, altered, res)
    assert nw2['support_frames'] == 0 and fw2['support_frames'] == 0
    assert res == frozen


def sigproc_feet():
    from audit_core import sigproc
    return sigproc.FEET


def test_shared_fit_recovers_subframe_offset_with_original_missing_observations():
    from audit_core import accel, configspec, pipeline, sigproc
    from audits.castellaz.metrics import foot_report
    fps = 100.
    t = np.arange(1600) / fps
    wave = lambda q: dict(acc=9.81 + np.sin(2.9*q) + .3*np.cos(5.7*q),
                         angvel=2 + np.cos(3.7*q) + .4*np.sin(7.1*q))
    ref, sensor = wave(t), wave(t - .037)
    valid = np.ones(len(t), bool)
    valid[400:410] = False
    for c in sensor:
        sensor[c][~valid] = np.nan
    shown, fitted, fit_ref = sigproc.foot_channels(sensor, sensor, ref)
    s = dict(aligned=sensor, report_aligned=sensor, reference=ref, fitted=fitted, fit_ref=fit_ref,
             valid=valid, ref_valid=np.ones(len(t), bool), report_observed={c: valid for c in sensor},
             report_reference_support=R.guarded(np.ones(len(t), bool), fps))
    with P.scope(dict(P.current()) | {'CORR_RATES_PPM': configspec.Grid(np.arange(-50, 51, 5.), 25.),
                  'CP_MAX_SHIFT_S': .2, 'MARGIN_RANGE_S': .2}):
        result = foot_report(s, pipeline.fit_sensor_pair(s, fps), fps)
    assert len(result['segs']) == 1
    assert result['offsets'][0] == pytest.approx(37., abs=.15)
    # 16 s plateau varies by ~4e-7 NCC across +/-50 ppm; float32 MPS adds ~2e-7 rounding noise.
    assert abs(result['rates'][0]) < (15 if accel.accelerator() == 'mps' else 5)
    assert result['ncc'][1] > .99999
    assert result['reporting']['pair']['before_kind'] == 'author_sync'


def test_standalone_reconstruct_applies_author_baseline_and_both_maps(tmp_path):
    spec=importlib.util.spec_from_file_location('castellaz_reconstruct',ROOT/'src/reconstruct.py')
    rc=importlib.util.module_from_spec(spec);spec.loader.exec_module(rc)
    raw=tmp_path/'Subject1/raw';(raw/'PI/dataFiles').mkdir(parents=True)
    cols=['time','left total force[N]','right total force[N]']
    source=pd.DataFrame([[0,10,20],[.01,11,21],[.03,np.nan,22],[.04,13,23],[.05,14,24]],columns=cols)
    path=raw/'PI/dataFiles/AllTrials.txt'
    path.write_text('# '+'\t'.join(cols)+'\n'+source.to_csv(sep='\t',index=False,header=False))
    write_shoes(raw/'FS/dataFiles',[65534,65535,0,1])
    segment=[dict(start_frame=0,end_frame=4,centre_s=0,offset_ms=0,rate_ppm=0)]
    take=dict(file=path.relative_to(tmp_path).as_posix(),fps=100.,n_frames=4,
        author_sync=dict(n_frames=4,insole=dict(initial_delay_frames=2,final_shift_frames=1)),
        forceshoe_serials={'L_Foot': {'anterior':'01321169','posterior':'01322259'},
                           'R_Foot': {'anterior':'01322316','posterior':'01322260'}},
        pairs={f:dict(segments=segment) for f in ('L_Foot','R_Foot','L_ForceShoe','R_ForceShoe')})
    actual=rc.rebuild_castellaz({'takes':{'Subject1/AllTrials':take}},tmp_path,'Subject1/AllTrials')
    np.testing.assert_allclose(actual['left total force[N]'],[11,np.nan,np.nan,np.nan],equal_nan=True)
    np.testing.assert_allclose(actual['right total force[N]'],[21,np.nan,np.nan,22.25],equal_nan=True)
    np.testing.assert_array_equal(actual['ForceShoe/01321169/Fz'],[10,11,12,13])
    np.testing.assert_array_equal(actual['ForceShoe/01322316/Fz'],[10,11,12,13])


def test_strict_reconstruction_matches_warp_at_exact_half_frame_and_ulp_boundaries():
    spec=importlib.util.spec_from_file_location('strict_reconstruct',ROOT/'src/reconstruct.py')
    rc=importlib.util.module_from_spec(spec);spec.loader.exec_module(rc)
    fps=100.
    corr=dict(segs=[(0,3),(3,6)],offsets=[0.,5.],centres=[0.,0.],rates=[0.,0.])
    segments=[dict(start_frame=a,end_frame=b,offset_ms=d,centre_s=c,rate_ppm=r)
        for (a,b),d,c,r in zip(corr['segs'],corr['offsets'],corr['centres'],corr['rates'])]
    times,seg=rc.segment_times(segments,6,fps)
    grid=np.unique(np.r_[np.arange(6)/fps,times,np.nextafter(times,-np.inf),np.nextafter(times,np.inf)])
    values=np.array([[1,np.nan],[np.nan,np.nan],[3,30],[4,40],[5,50],[6,60]],float)
    actual=rc.resample(values,times,seg,grid,missing='propagate')
    expected=fitting.warp(values,fps,corr,grid=grid)
    np.testing.assert_array_equal(np.isnan(actual),np.isnan(expected))
    np.testing.assert_allclose(actual,expected,equal_nan=True)


@pytest.mark.parametrize('take,subject,publishes',[(None,None,True),('AllTrials',None,True),('AllTrials','Subject1',False)])
def test_full_selection_publishes_even_when_alltrials_is_explicit(monkeypatch,tmp_path,take,subject,publishes):
    from contextlib import nullcontext
    from audits.castellaz import run
    config=tmp_path/'config.yaml'
    run_config=dict(data=dict(dir=tmp_path,subject=subject,take=take),
                    output=dict(dir=tmp_path/'out',alignment_dir=tmp_path/'out'),run=dict(jobs=1,serve=None))
    every=[('Subject1','AllTrials',tmp_path/'one.txt'),('Subject2','AllTrials',tmp_path/'two.txt')]
    monkeypatch.setattr(run,'load_config',lambda _: (run_config,{}))
    monkeypatch.setattr(run,'apply_settings',lambda _:None)
    monkeypatch.setattr(run,'iter_takes',lambda root,sub=None,take=None: (row for row in every if sub is None or row[0]==sub))
    monkeypatch.setattr(run.runner,'gpu_server',nullcontext)
    monkeypatch.setattr(run,'ProcessPoolExecutor',lambda **kw:nullcontext(None))
    monkeypatch.setattr(run.runner,'run_jobs',lambda *a:[(None,'Subject1/AllTrials','AllTrials',{})])
    monkeypatch.setattr(run,'print_summary',lambda _:None)
    monkeypatch.setattr(run.runner,'finish',lambda *a:None)
    calls=[]
    monkeypatch.setattr(run,'write_alignment',lambda *a:calls.append('alignment'))
    monkeypatch.setattr(run,'write_index',lambda *a:calls.append('index'))
    monkeypatch.setattr(run.runner,'copy_config',lambda *a:calls.append('config'))
    run.main(config)
    assert calls==(['alignment','index','config'] if publishes else [])


def test_validation_anomalies_appear_in_summary(monkeypatch,tmp_path,capsys):
    from audits.castellaz import report,results
    summary=dict(Newton={'com':(.5,.6)},Newton_ForceShoe={'forceshoe':(.4,.45)},
        InsoleForceShoe={'L_Foot':(.9,.95),'R_Foot':(.4,.45)},
        L_Foot={'ncc':(.9,.95)},R_Foot={'ncc':(.9,.95)},
        L_ForceShoe={'ncc':(.9,.95)},R_ForceShoe={'ncc':(.9,.95)})
    flags=results.validation_flags(summary)
    assert flags=={'Newton.com':'low validation NCC','Newton_ForceShoe.forceshoe':'low validation NCC',
                   'InsoleForceShoe.R_Foot':'low validation NCC'}
    summary['Newton_ForceShoe']['forceshoe']=(.4,np.nan)
    assert results.validation_flags(summary)['Newton_ForceShoe.forceshoe']=='undefined validation NCC'


def test_newton_panels_mark_the_corrections_they_follow():
    from audit_core import sigproc, takefigure
    from audits.castellaz import pages
    n = 20
    z = np.zeros(n)
    sig = dict(t_reference=np.arange(n) / 100., newton_reference=z)
    newton = dict(raw_released=z, force_released=z, reference_lp=z, raw_corrected=z, force_lp=z,
                  ncc={'forceshoe': (.5, .6)}, support_frames=n)
    panels = takefigure.Panels()
    pages.newton_panel(panels, 'insole', sig, newton, 'insole Newton', 'F')
    pages.newton_panel(panels, 'forceshoe', sig, newton, 'ForceShoe Newton', 'F')
    assert panels[0]['pairs'] == tuple(sigproc.FEET)
    assert panels[1]['pairs'] == tuple(settings.FORCESHOE_PAIRS)


def test_author_reporting_clock_and_baseline_are_documented():
    document=(ROOT/'doc/audit_note/reporting_metrics.md').read_text()
    assert '`author_sync`' in document and '`author-synchronized ForceShoe`' in document


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q']))
