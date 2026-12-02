"""Cross-source contracts for native references, frozen observations and weak fits."""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.interpolate import CubicSpline

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
from audit_core import accel, channels, configspec, fitting, pair, params as P, resampling, runner
from audit_core.reference import CubicReference


@pytest.fixture
def state():
    from audits.prism.settings import load_config
    values = load_config(ROOT/'cfg/audit_prism.yaml')[1]
    values.update(CORR_RATES_PPM=configspec.Grid(np.arange(-200., 201., 100.), 200.),
                  CORR_OFFSETS_MS=configspec.Grid(np.arange(-20., 21., 2.), 10.),
                  MIN_ACTIVE_S=100., EDGE_S=.1)
    return values


def test_channel_statistics_scale_a_vector_by_its_axis_rms():
    rng = np.random.default_rng(19)
    values = np.column_stack((rng.normal(5., 2., 80), rng.normal(-1., .5, 80), np.zeros(80)))
    stats = channels.statistics(values)
    np.testing.assert_allclose(stats['mean'], values.mean(axis=0))
    # A zero axis is a component of one physical vector, not a separate channel.
    np.testing.assert_allclose(stats['std'], np.sqrt(np.mean(values.var(axis=0))))
    assert stats['status'] == 'ok'


def test_native_origin_affine_and_guard_do_not_change_coefficients():
    fps, origin = 128., -.173
    t = origin+np.arange(700)/fps
    values = np.column_stack([np.sin(t*13), np.cos(t*9)])
    ref = CubicReference.from_samples(values, fps, origin_s=origin)
    guarded = ref.guard(edge_s=.2)
    assert guarded.coefficients is ref.coefficients
    q = t[30:-30]+.003
    np.testing.assert_allclose(guarded.at(q), CubicSpline(t, values)(q), atol=1e-13)
    clock = guarded.retime(origin_s=.431, scale=1.002)
    np.testing.assert_allclose(clock.at(.431+1.002*q), guarded.at(q), atol=1e-12)


def test_frozen_statistics_ignore_invalid_fills_and_reference_padding(state):
    t, rt = np.arange(900)/100., np.arange(1152)/128.
    sensor = dict(acc=10+np.sin(t*7), angvel=3+np.cos(t*5))
    refs = dict(acc=10+np.sin(rt*7), angvel=3+np.cos(rt*5))
    observed = np.ones(len(t), bool); observed[120:180] = False
    with P.scope(state):
        first = pair.prepare(sensor, sensor, refs, 100., 128., sensor_observed=observed)
        changed = {c: np.where(observed, v, 1e9) for c, v in sensor.items()}
        second = pair.prepare(changed, changed, refs, 100., 128., sensor_observed=observed)
    assert first['normalization'] == second['normalization']
    np.testing.assert_allclose(first['fitted'][observed], second['fitted'][observed])
    assert np.isnan(second['fitted'][~observed]).all()


def test_selected_constant_channel_is_explicit_and_not_silently_dropped(state):
    t = np.arange(1000)/100.
    values = dict(acc=np.full(len(t), .1), angvel=np.sin(t*5))
    with P.scope(state):
        p = pair.prepare(values, values, values, 100., 100.)
        assert p['normalization']['status'] == 'cannot_normalize'
        c = fitting.correct(p['fitted'], p['fit_ref'], [], [12.], 100., use=p['valid'],
                            reference=p['prepared_reference'])
    assert c['fit_status'] == ['cannot_normalize']
    assert c['offsets'] == [12.] and np.isnan(c['rates'][0])


def test_finite_weak_motion_keeps_fitted_candidate(state):
    t = np.arange(800)/100.
    x = np.column_stack([np.sin(t*7), np.cos(t*11)])
    with P.scope(state):
        c = fitting.correct(x, x, [], [0.], 100.)
    assert c['active'] == [True] and np.isfinite(c['rates'][0])
    assert c['motion_evidence'][0]['status'] == 'weak motion'


def test_resample_singleton_later_missing_and_roundoff_match_standalone():
    import reconstruct
    t = np.array([0., .01, .02, .01, .02])
    values = np.array([1., 2., 3., np.nan, np.nan])
    grid = np.array([0., .01, .02])
    segments = [(0, 3), (3, 5)]
    common = resampling.on_grid(values, t, segments, grid)
    independent = reconstruct.resample(values, t, np.array([0, 0, 0, 1, 1]), grid)[:, 0]
    np.testing.assert_equal(common, independent)
    np.testing.assert_equal(common, [1., np.nan, np.nan])
    values = np.array([np.nan, 2., np.nan])
    for mode in ('propagate', 'neighbors', 'filled_neighbors', 'bridge'):
        np.testing.assert_equal(resampling.on_grid(values, grid, [(0, 3)], grid, missing=mode), values)


@pytest.mark.parametrize('device', ['cpu', 'local', 'shared'])
def test_native_origin_cell_scores_match_cpu(device):
    if device != 'cpu' and not accel.gpu_available():
        pytest.skip('CUDA/Triton unavailable')
    import contextlib
    from unittest.mock import patch
    fps, origin = 128., -.3
    t = origin+np.arange(900)/fps
    ref = CubicReference.from_samples(np.column_stack([np.sin(7*t), np.cos(11*t)]), fps,
                                     origin_s=origin).guard(edge_s=.1)
    q = np.arange(30, 600)/100.
    x = ref.at(q); x = np.ascontiguousarray((x-x.mean(axis=0)).T); xx = np.vdot(x,x)
    expected = accel._cell_nccs_numpy(ref, q, x, xx, np.array([0., 50.]), np.array([0., 5.]), 3.)
    with patch.object(accel, '_mode', None):
        context = runner.gpu_server() if device == 'shared' else contextlib.nullcontext()
        with context:
            if device != 'shared':
                accel._mode = device
            got = accel.cell_nccs(accel.reference(ref), q, x, xx, np.array([0.,50.]), np.array([0.,5.]), 3.)
    atol = 1e-5 if device != 'cpu' and accel.accelerator() == 'mps' else 2e-12
    np.testing.assert_allclose(got, expected, atol=atol)


def test_native_vector_pair_preserves_physical_axis_weights(state):
    t = np.arange(900)/100.
    vector = np.column_stack([np.sin(7*t), 2*np.cos(5*t), np.zeros(len(t))])
    with P.scope(state):
        p = pair.prepare({'acc': vector}, {'acc': vector}, {'acc': vector}, 100., 100., names=['acc'])
    np.testing.assert_equal(p['fitted'], vector)
    assert p['normalization']['sensor']['acc']['count'] == len(t)
    assert p['motion'].thresholds == {'acc': .1}


def test_nonselected_constant_channel_does_not_disable_requested_fit(state):
    t = np.arange(900)/100.
    values = dict(acc=np.zeros(len(t)), angvel=np.sin(7*t))
    with P.scope(state):
        p = pair.prepare(values, values, values, 100., 100., names=['angvel'])
    assert p['normalization']['status'] == 'ok'
    assert p['normalization']['channels'] == ['angvel']


def test_imbalansense_grid_version_and_explicit_events(tmp_path):
    import pandas as pd
    import reconstruct
    from audit_core import opengo
    from audits.imbalansense.data import read
    root = tmp_path/'raw_recordings'; root.mkdir()
    columns = ['time']+opengo.txt_columns('left')+opengo.txt_columns('right')+['right steps[]', 'right event']
    values = np.column_stack([np.array([0.,.01,.03,.04,.05])]+[np.arange(5.)+10+k for k in range(12)]
                             +[np.array([0,1,0,2,0]), np.array([1,0,3,0,0])])
    path = root/'example.txt'
    with path.open('w') as stream:
        stream.write('# '+ '\t'.join(columns)+'\n')
        pd.DataFrame(values).to_csv(stream, sep='\t', index=False, header=False)
    left,right,bad,info = read(path,0)
    assert len(left)==6 and info['omitted_rows']==1 and bad[2].all()
    take = dict(correction_rows=1)
    old = reconstruct.rebuild_imbalansense(dict(takes={'example':take}),tmp_path,'example')
    kinds = opengo.column_kinds(path)
    kinds['right event'] = 'event_code_tied_to_stream'
    new = reconstruct.rebuild_imbalansense(dict(takes={'example':dict(take,grid_version=2,column_kinds=kinds)}),
                                           tmp_path,'example')
    assert len(old)==5 and len(new)==6
    assert np.isfinite(old['right total force[N]'][1]) and np.isnan(new['right total force[N]'][1])
    assert np.isnan(new['right steps[]'][1]) and new['right steps[]'][0]==1
    assert new['right event'][0]==0
    assert new['right event'][2]==3


def test_dependency_closure_includes_cross_subject_duplicate_members():
    from audit_core.dependencies import group_closure
    assert group_closure(['A/1','A/2'], [['A/1','B/3'],['B/3','C/4']]) == ['A/1','A/2','B/3','C/4']


def test_manual_negative_controls_are_available_without_page_module():
    from audits.wgpd.verdicts import MANUAL_TAKE_FLAGS
    assert set(MANUAL_TAKE_FLAGS) == {'WPD015/FreeWalk','WPD017s2/SelfPace'}
    assert all('known wrong correction' in flags[0] and 'undetermined' in flags[0]
               for flags in MANUAL_TAKE_FLAGS.values())


def test_merged_seed_uses_exact_fitter_moments(state):
    t = np.arange(1200)/100.
    y = np.column_stack((np.sin(t*5)*(1+.9*np.tanh(t-4)), np.cos(t*7)))
    with P.scope(state):
        segments = fitting.correct(y,y,[(4.,0.,0.,.1)],[0.,0.],100.)
        single = fitting.correct(y,y,[],[0.],100.)
    assert fitting.merged_centre(segments,range(2)) == pytest.approx(single['centres'][0],abs=1e-13)
    lengths = np.array([b-a for a,b in segments['segs']])
    legacy = np.dot(lengths,segments['centres'])/lengths.sum()
    assert abs(legacy-single['centres'][0]) > .1


def test_timestamp_events_transform_values_and_codes_move_without_interpolation(tmp_path):
    import pandas as pd
    import reconstruct
    table=pd.DataFrame({'time':np.arange(6)/100., 'right steps[]':[np.nan,np.nan,np.nan,21,np.nan,np.nan],
        'right event_s':[np.nan,np.nan,np.nan,.03,np.nan,np.nan],
        'right global':[np.nan,np.nan,np.nan,7,np.nan,np.nan]})
    path=tmp_path/'events.txt'
    path.write_text('# '+ '\t'.join(table.columns)+'\n'+table.to_csv(sep='\t',index=False,header=False))
    take=dict(file=path.name,correction_rows=1,column_kinds={'right steps[]':'event_code_tied_to_stream',
        'right event_s':'event_timestamp_tied_to_stream','right global':'global_annotation'})
    out=reconstruct.rebuild_gaitvibe(dict(takes={'events':take}),tmp_path,'events')
    assert out['right steps[]'][2] == 21 and out['right event_s'][2] == pytest.approx(.02)
    assert out['right global'][3] == 7 and np.isnan(out['right global'][2])


@pytest.mark.parametrize('dataset',['gaitvibe','wipperman'])
def test_real_steps_follow_own_foot_in_typed_releases(dataset):
    import reconstruct
    from audit_core import opengo
    if dataset == 'gaitvibe':
        root=ROOT/'data/public/GaitVibe'
        paths=sorted(root.glob('**/P18/Pressure Insole/walk.txt'))
    else:
        root=ROOT/'data/public/wipperman_digital_wearable_insole_ML'
        paths=sorted((root/'data/Moticon_timeseries/raw').glob('*HC_04_04_f.txt'))
    if not paths:
        pytest.skip('Original typed-event export unavailable')
    path=paths[0];source,_=opengo.parse(path)
    kinds=opengo.column_kinds(path)
    assert kinds['right steps[]']=='event_code_tied_to_stream'
    take=dict(file=path.relative_to(root).as_posix(),correction_rows=2,column_kinds=kinds,grid_version=2)
    result=reconstruct.rebuild_gaitvibe(dict(takes={'take':take}),root,'take')
    frame=reconstruct.frames_by_time(source['time'],100.)
    values=np.full(len(result),np.nan);values[frame]=source['right steps[]']
    np.testing.assert_equal(result['right steps[]'][:-2],values[2:])
    left=np.full(len(result),np.nan);left[frame]=source['left steps[]']
    np.testing.assert_equal(result['left steps[]'],left)


def test_kedl_selected_main_report_ignores_nonselected_missing_channel(state,monkeypatch):
    from audits.kedl import fit,settings as S
    monkeypatch.setattr(S,'FOOT_CHANNELS',['acc'],raising=False)
    t=np.arange(1200)/100.;rt=np.arange(1600)/128.
    x=10+np.sin(7*(t-.2));ref=10+np.sin(7*rt)
    results=[]
    for missing in (False,True):
        other=np.full(len(t),np.nan) if missing else np.cos(5*t)
        reference_other=np.full(len(rt),np.nan) if missing else np.cos(5*rt)
        sensor=dict(acc=(x,x,np.ones(len(t),bool)),angvel=(other,other,np.isfinite(other)))
        references=dict(acc=(ref,np.ones(len(rt),bool)),angvel=(reference_other,np.isfinite(reference_other)))
        with P.scope(dict(state,FOOT_CHANNELS=['acc'])):
            result=fit.fit_channels(100.,t-.2,.2,sensor,references,
                __import__('audit_core.sigproc',fromlist=['foot_channels']).foot_channels)
        results.append(result)
    a,b=results
    assert a['reporting']['pair']['support_runs']==b['reporting']['pair']['support_runs']
    np.testing.assert_allclose(a['ncc'],b['ncc'],atol=1e-12)
    assert b['reporting']['channels']['angvel']['support_frames']==0
