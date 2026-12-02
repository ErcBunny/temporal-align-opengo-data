"""Direct native cubic parity against independent SciPy queries and NCCs."""

import os
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from scipy.interpolate import CubicSpline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_core import accel, correction_costs, runner, sigproc
from audit_core.reference import CubicReference


def oracle(values, fps, query, valid=None):
    """SciPy directly on original runs, independent of stored coefficient lookup."""
    values, query = np.asarray(values), np.asarray(query)
    out = np.full(query.shape + values.shape[1:], np.nan)
    observed = np.isfinite(values.reshape(len(values), -1)).all(1) if len(values) else np.zeros(0, bool)
    if valid is not None:
        observed &= valid
    for a, count in sigproc.runs(observed):
        times = np.arange(a, a + count) / fps
        if count == 1:
            out[query == times[0]] = values[a]
        else:
            keep = (query >= times[0]) & (query <= times[-1])
            out[keep] = CubicSpline(times, values[a:a + count], axis=0)(query[keep])
    return out


@pytest.mark.parametrize('fps', [30., 59.94, 128.])
@pytest.mark.parametrize('channels', [1, 3])
@pytest.mark.parametrize('n', [0, 1, 2, 3, 41])
def test_original_knots_subframes_gaps_and_singletons(fps, channels, n):
    t = np.arange(n) / fps
    values = np.column_stack([np.sin((c + 1) * 9.1 * t) + t**3 for c in range(channels)])
    valid = np.ones(n, bool)
    if n > 10:
        valid[4:8] = valid[11:14] = False
        valid[-3:-1] = False  # final observation is isolated
        values[~valid] = 1.e8  # processing placeholders must never become knots
    if channels == 1:
        values = values[:, 0]
    query = np.r_[t, np.nextafter(t, -np.inf), np.nextafter(t, np.inf),
                  np.linspace(-1 / fps, (n + 1) / fps, 219), np.nan, np.inf, -np.inf]
    expected = oracle(values, fps, query, valid)
    ref = CubicReference.from_samples(values, fps, valid)
    np.testing.assert_allclose(ref.at(query), expected, atol=2e-12, rtol=2e-14, equal_nan=True)
    np.testing.assert_allclose(ref.numpy_evaluator()(query), expected, atol=2e-12, rtol=2e-14, equal_nan=True)
    np.testing.assert_allclose(sigproc.at_times(values, query, fps, valid), expected,
                               atol=2e-12, rtol=2e-14, equal_nan=True)


def case(fps=30.):
    t = np.arange(421) / fps
    values = np.column_stack((np.sin(9.1*t) + .2*np.cos(17.3*t), np.cos(6.7*t)))
    valid = np.ones(len(t), bool)
    valid[90:110] = False
    valid[230:240] = False
    valid[235] = True  # exact isolated observation
    values[~valid] = np.nan
    eligible = valid.copy()
    eligible[:6] = eligible[-6:] = False
    # Eligibility guards must not change spline coefficients at adjacent queries.
    eligible[45:47] = False
    sensor = np.column_stack((np.sin(9.1*(t-.013)), np.cos(6.7*(t-.013))))
    rates = np.array([-7000., -700., 0., 900., 8000., 0.])
    offsets = np.array([20., -13., 0., 37., -120., 1.e7])
    ref = CubicReference.from_samples(values, fps, valid)
    coarse = []
    for rate, off in zip(rates, offsets):
        q = t - off/1000 - rate*1e-6*(t-7.)
        y = oracle(values, fps, q, valid)
        # Original observations define interpolation; eligibility only defines scoring.
        support = np.isfinite(oracle(np.where(eligible, 1., np.nan), fps, q))
        keep = support & np.isfinite(y).all(1)
        coarse.append(sigproc.ncc0(sensor[keep], y[keep]) if keep.sum() >= 30 else -np.inf)
    fine = sigproc.common_reference_support(t, 7., [-7000, 8000], [-120, 37], eligible, fps)
    ft = np.ascontiguousarray(t[fine])
    x = sensor[fine] - sensor[fine].mean(0)
    x = np.ascontiguousarray(x.T)
    expected = [sigproc.ncc0(sensor[fine], oracle(values, fps, ft-off/1000-rate*1e-6*(ft-7.), valid))
                for rate, off in zip(rates[:-1], offsets[:-1])]
    return ref, t, sensor, eligible, rates, offsets, coarse, ft, x, np.vdot(x, x), expected


def test_cpu_coarse_and_fine_equal_direct_report_queries():
    ref, t, sensor, eligible, rates, offs, coarse, ft, x, xx, expected = case()
    got = correction_costs.numpy_scores(ref, t, sensor.T, None, rates, offs, 7.,
                                         ref_use=eligible, min_count=30)
    np.testing.assert_allclose(got, coarse, atol=2e-12, rtol=0)
    got = accel._cell_nccs_numpy(ref, ft, x, xx, rates[:-1], offs[:-1], 7.)
    np.testing.assert_allclose(got, expected, atol=2e-12, rtol=0)
    assert np.isnan(accel._cell_nccs_numpy(ref, ft, x, xx, rates[-1:], offs[-1:], 7.)).all()


def test_multiaxis_queries_preserve_sample_shape():
    rng = np.random.default_rng(912)
    values = rng.normal(size=(31, 3, 3))
    query = rng.uniform(0., .3, size=(4, 7))
    ref = CubicReference.from_samples(values, 100.)
    np.testing.assert_allclose(ref.at(query), oracle(values, 100., query), atol=2e-12)
    np.testing.assert_allclose(ref.numpy_evaluator()(query), oracle(values, 100., query), atol=2e-12)


@pytest.mark.parametrize('shape', [(), (1,), (3,), (2, 2)])
def test_compiled_cpu_queries_preserve_coefficients_and_scalar_shape(shape):
    values = np.arange(31 * (int(np.prod(shape)) if shape else 1), dtype=float).reshape((31,) + shape)
    valid = np.ones(31, bool)
    valid[3:7] = valid[15:19] = False
    ref = CubicReference.from_samples(values, 59.94, valid)
    before = ref.coefficients.copy()
    evaluate = ref.numpy_evaluator()
    np.testing.assert_array_equal(ref.coefficients, before)
    for q in [0., 2/59.94, 3/59.94, 30/59.94, np.nan, np.inf]:
        np.testing.assert_allclose(evaluate(q), oracle(values, 59.94, q, valid), atol=2e-12,
                                   rtol=2e-14, equal_nan=True)
    np.testing.assert_array_equal(ref.coefficients, before)


@pytest.mark.parametrize('valid', [np.zeros(9, bool), np.array([1, 1, 1, 0, 1, 1, 0, 0, 0], bool)])
def test_all_missing_and_invalid_record_tail(valid):
    values = np.column_stack((np.arange(9.)**2, np.arange(9.)))
    t = np.arange(9) / 59.94
    q = np.r_[t, (t[:-1] + t[1:])/2, np.nextafter(t, np.inf), -.1, 1., np.nan]
    ref = CubicReference.from_samples(values, 59.94, valid)
    expected = oracle(values, 59.94, q, valid)
    np.testing.assert_allclose(ref.at(q), expected, atol=2e-12, equal_nan=True)
    np.testing.assert_allclose(ref.numpy_evaluator()(q), expected, atol=2e-12, equal_nan=True)


@pytest.mark.parametrize('n', [0, 1, 9])
@pytest.mark.parametrize('query_shape', [(0,), (2, 0)])
def test_empty_queries(n, query_shape):
    ref = CubicReference.from_samples(np.zeros((n, 2)), 100.)
    q = np.empty(query_shape)
    assert ref.at(q).shape == query_shape + (2,)
    assert ref.numpy_evaluator()(q).shape == query_shape + (2,)
    assert all(a.shape == query_shape for a in ref.coordinates(q))


@pytest.mark.parametrize('fps', [0., -100., np.nan, np.inf])
def test_invalid_frame_rate_is_rejected(fps):
    with pytest.raises(ValueError, match='frame rate'):
        CubicReference.from_samples(np.ones(7), fps)


def test_invalid_sample_rank_and_mask_shapes_are_rejected():
    with pytest.raises(ValueError, match='sampled values'):
        CubicReference.from_samples(1., 100.)
    with pytest.raises(ValueError, match='validity'):
        CubicReference.from_samples(np.ones(7), 100., np.ones(6, bool))
    ref = CubicReference.from_samples(np.ones(7), 100.)
    with pytest.raises(ValueError, match='eligibility'):
        ref.coordinates([0.], np.ones(6, bool))


def test_removed_upsampling_config_requires_explicit_migration(tmp_path):
    import yaml
    from audits.prism.settings import load_config
    root = Path(__file__).resolve().parents[2]
    config = yaml.safe_load((root / 'cfg/audit_prism.yaml').read_text())
    config['correction']['reference_upsample'] = 4
    path = tmp_path / 'legacy.yaml'
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(SystemExit, match='unknown.*reference_upsample'):
        load_config(path)
    del config['correction']['reference_upsample']
    path.write_text(yaml.safe_dump(config))
    load_config(path)


def test_coordinate_ownership_and_query_eligibility_are_independent_of_knots():
    fps = 59.94
    values = np.arange(9.)**3
    valid = np.array([1, 1, 1, 0, 1, 1, 0, 1, 1], bool)
    eligible = valid.copy()
    eligible[1] = False
    ref = CubicReference.from_samples(values, fps, valid)
    t = np.arange(9) / fps
    q = np.r_[t, np.nextafter(t, -np.inf), np.nextafter(t, np.inf), (t[:-1] + t[1:])/2, -.1, 1.]
    before = ref.coefficients.copy()
    index, dt, supported = ref.coordinates(q, eligible)
    expected_index = np.clip(np.searchsorted(t, q, side='right') - 1, 0, len(t) - 1)
    np.testing.assert_array_equal(index, expected_index)
    np.testing.assert_array_equal(dt, q - t[index])
    expected_support = np.isfinite(oracle(np.where(eligible, 1., np.nan), fps, q))
    np.testing.assert_array_equal(supported, expected_support)
    np.testing.assert_array_equal(ref.coefficients, before)


def bounded_case(bounds):
    fps = 100.
    t = np.arange(101) / fps
    values = np.column_stack((np.sin(9.1*t), np.cos(6.7*t)))
    sensor = np.column_stack((np.sin(9.1*(t-.01)), np.cos(6.7*(t-.01))))
    valid = np.ones(len(t), bool)
    valid[40:44] = False
    ref = CubicReference.from_samples(values, fps, valid)
    rates, offsets = np.array([-300., 0., 700.]), np.array([0., 2., -5.])
    expected = []
    for rate, offset in zip(rates, offsets):
        q = t - offset/1000 - rate*1e-6*(t-.5)
        y = oracle(values, fps, q, valid)
        keep = np.isfinite(y).all(1) & (q >= bounds[0]) & (q <= bounds[1])
        expected.append(sigproc.ncc0(sensor[keep], y[keep]) if keep.sum() >= 3 else -np.inf)
    return ref, t, sensor.T.copy(), rates, offsets, expected


@pytest.mark.parametrize('bounds', [(.1, .7), (.25, .25), (2., 3.)])
def test_coarse_explicit_bounds_match_real_pair_oracle(bounds):
    ref, t, x, rates, offsets, expected = bounded_case(bounds)
    actual = correction_costs.numpy_scores(ref, t, x, None, rates, offsets, .5, bounds=bounds, min_count=3)
    np.testing.assert_allclose(actual, expected, atol=3e-12, rtol=0)


@patch.dict(os.environ, {'AUDIT_DEVICE': 'cuda'})
def test_cuda_explicit_bounds_and_constant_reference_cells():
    if not accel.cuda_available():
        pytest.skip('CUDA/Triton unavailable')
    for bounds in [(.1, .7), (.25, .25), (2., 3.)]:
        ref, t, x, rates, offsets, expected = bounded_case(bounds)
        actual = correction_costs.cuda_scores(accel._gpu_reference(ref), t, x, None, rates, offsets, .5,
                                              bounds=bounds, min_count=3)
        np.testing.assert_allclose(actual, expected, atol=3e-12, rtol=0)
    t = np.arange(2051) / 100.
    values = np.full((len(t), 3), .1)
    ref = CubicReference.from_samples(values, 100.)
    sensor = np.column_stack((np.sin(t), np.cos(t), np.sin(3*t)))
    x = np.ascontiguousarray((sensor - sensor.mean(0)).T)
    rates, offsets = np.array([-100., 0., 100.]), np.zeros(3)
    q = t[30:-30].copy()
    x = np.ascontiguousarray(x[:, 30:-30])
    x -= x.mean(1, keepdims=True)
    cpu = accel._cell_nccs_numpy(ref, q, x, np.vdot(x, x), rates, offsets, float(q.mean()))
    cuda = accel._cell_nccs_cuda(accel._gpu_reference(ref), q, x, np.vdot(x, x), rates, offsets, float(q.mean()))
    assert np.isnan(cpu).all()
    assert np.isnan(cuda).all()


@patch.dict(os.environ, {'AUDIT_DEVICE': 'cuda'})
def test_cuda_knot_neighbors_and_long_record_coordinates():
    if not accel.cuda_available():
        pytest.skip('CUDA/Triton unavailable')
    fps = 59.94
    t = np.arange(41) / fps
    values = np.column_stack((np.sin(19*t), np.cos(11*t)))
    valid = np.ones(len(t), bool)
    valid[4:8] = valid[11:14] = valid[-3:-1] = False
    ref = CubicReference.from_samples(values, fps, valid)
    x = np.array([[.3, 1.5, -.8], [.9, -.7, .2]])
    x -= x.mean(1, keepdims=True)
    gpu = accel._gpu_reference(ref)
    # Include exact ends adjacent to holes, an isolated point and both nearby ulps.
    for knot in t[[0, 3, 8, 10, 14, -1]]:
        for q in [np.nextafter(knot, -np.inf), knot, np.nextafter(knot, np.inf)]:
            query = np.array([t[15], t[16], q])
            y = oracle(values, fps, query, valid)
            expected = sigproc.ncc0(x.T, y) if np.isfinite(y).all() else np.nan
            actual = accel._cell_nccs_cuda(gpu, query, x, np.vdot(x, x), np.zeros(1), np.zeros(1), 0.)
            np.testing.assert_allclose(actual, [expected], atol=3e-12, rtol=0, equal_nan=True)
    # Large absolute frame times must retain the subframe fraction in float64.
    fps = 2.
    t = np.arange(50001) / fps
    values = np.column_stack((np.sin(t), np.cos(1.7*t)))
    ref = CubicReference.from_samples(values, fps)
    query = t[-302:-2] + .017
    y = oracle(values, fps, query - .023)
    x = np.ascontiguousarray((y - y.mean(0)).T)
    rates, offsets = np.array([-17., 0., 33.]), np.array([7., 23., -19.])
    expected = [sigproc.ncc0(x.T, oracle(values, fps, query-o/1000-r*1e-6*(query-query.mean())))
                for r, o in zip(rates, offsets)]
    got = accel._cell_nccs_cuda(accel._gpu_reference(ref), query, x, np.vdot(x, x),
                               rates, offsets, float(query.mean()))
    np.testing.assert_allclose(got, expected, atol=3e-12, rtol=0)


@patch.dict(os.environ, {'AUDIT_DEVICE': 'cuda'})
def test_cuda_fixed_moments_keep_undefined_blocks_undefined():
    if not accel.cuda_available():
        pytest.skip('CUDA/Triton unavailable')
    fps = 59.94
    t = np.arange(2200) / fps
    values = np.column_stack((np.sin(9.1*t), np.cos(6.7*t)))
    valid = np.ones(len(t), bool)
    valid[1100:1107] = False
    ref = CubicReference.from_samples(values, fps, valid)
    gpu = accel._gpu_reference(ref)
    for length in [1023, 1024, 1025, 2051]:
        query = t[12:12 + length]
        sensor = values[12:12 + length]
        x = np.ascontiguousarray((sensor - sensor.mean(0)).T)
        rates, offsets = np.array([0., -300., 300.]), np.array([0., 1., -1.])
        expected = []
        for rate, off in zip(rates, offsets):
            y = oracle(values, fps, query - off/1000 - rate*1e-6*(query-query.mean()), valid)
            expected.append(sigproc.ncc0(sensor, y) if np.isfinite(y).all() else np.nan)
        got = accel._cell_nccs_cuda(gpu, query, x, np.vdot(x, x), rates, offsets, float(query.mean()))
        np.testing.assert_allclose(got, expected, atol=3e-12, rtol=0, equal_nan=True)


@patch.dict(os.environ, {'AUDIT_DEVICE': 'cuda'})
def test_local_and_shared_cuda_equal_direct_report_queries():
    if not accel.cuda_available():
        pytest.skip('CUDA/Triton unavailable')
    ref, t, sensor, eligible, rates, offs, coarse, ft, x, xx, expected = case(59.94)
    def check(mode):
        accel._mode = None
        assert accel.mode() == mode
        transferred = accel.reference(ref)
        got = accel.intersection_nccs(transferred, t, sensor.T.copy(), rates, offs, 7., eligible, 30)
        np.testing.assert_allclose(got, coarse, atol=3e-12, rtol=0)
        for _ in range(2):
            got = accel.cell_nccs(transferred, ft, x, xx, rates[:-1], offs[:-1], 7.)
            np.testing.assert_allclose(got, expected, atol=3e-12, rtol=0)
        assert np.isnan(accel.cell_nccs(transferred, ft, x, xx, rates[-1:], offs[-1:], 7.)).all()
    try:
        check('local')
        with runner.gpu_server():
            check('remote')
    finally:
        if accel._client is not None:
            accel._client.conn.close()
        accel._client = None
        accel._mode = None
