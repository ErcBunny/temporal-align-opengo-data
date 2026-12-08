"""Paired reporting on explicit, reproducible support, independent of fit decisions.

Empirical recording-edge guards retain original missing-observation masks without
widening internal gaps. Signal values, interpolation and normalization stay fixed.
"""

import copy
import html

import numpy as np

from . import params as P, sigproc

DESCRIPTION = (
    'Paired NCC and applicable residual RMS use identical samples before and after. '
    'NCC demeans each channel and normalizes summed products by total channel energies; '
    'residual RMS is the square root of the mean squared difference-vector norm. '
    'Signal definitions and fixed normalization are in signal_metrics and settings. '
    'Reporting omits empirical recording edges and original missing observations, '
    'without extending internal gaps. Existing quality masks are retained; '
    'never a search-radius margin. Each channel records its support, retaining any '
    'joint observation constraints imposed by the input reader. '
    'Support runs are half-open evaluation-grid indices; duration is frames / fps. '
    'Quality flags use their original decision_metrics, not thresholds on these report scores. '
    'Merge/misfit selection compares candidates on intersected decision masks; selection_comparisons '
    'records that support and both scores. A boundary next to an inactive, weak-motion, or rate-at-grid-end '
    'segment is dropped before that comparison; the veto does not depend on corrected NCC. '
    'Insufficient or undefined common support retains the current model.')


def finite(value):
    return float(value) if value is not None and np.isfinite(value) else None


def rows_finite(values):
    values = np.asarray(values)
    if values.ndim not in (1, 2):
        raise ValueError('Reporting series must have shape (frames,) or (frames, channels)')
    return np.isfinite(values) if values.ndim == 1 else np.isfinite(values).all(axis=1)


def imu_observations(acc, gyr, rows=None, *, world=None):
    """Original component observations, before processing fills or quality dilation.

    World acceleration also needs gyro input; angular speed needs only gyro.
    Quality masks must be intersected after guarding these observations.
    """
    acc, gyr = rows_finite(acc), rows_finite(gyr)
    if acc.shape != gyr.shape:
        raise ValueError('IMU observation grids must agree')
    if rows is not None:
        rows = np.asarray(rows, bool)
        if rows.shape != acc.shape:
            raise ValueError('IMU row mask must match its component grid')
        acc, gyr = acc & rows, gyr & rows
    world = P.INSOLE_ACC_SIGNAL != 'body' if world is None else world
    return dict(acc=acc & gyr if world else acc, angvel=gyr)


def guarded(valid, fps, *, edge_s=None):
    """Original observations with empirical native recording ends excluded.

    Internal missing runs are not widened. Existing quality masks remain the
    caller's responsibility and are intersected without additional dilation.
    """
    raw = np.asarray(valid)
    valid = np.isfinite(raw) & raw.astype(bool)
    if valid.ndim != 1 or not np.isfinite(fps) or fps <= 0:
        raise ValueError('A 1-D observation mask and a positive finite fps are required')
    edge_s = P.REPORT_EDGE_S if edge_s is None else edge_s
    if not np.isfinite(edge_s) or edge_s < 0:
        raise ValueError('Reporting edge guard must be finite and nonnegative')
    t = np.arange(len(valid)) / fps
    keep = valid.copy()
    if len(t):
        keep &= (t >= edge_s) & (t <= t[-1] - edge_s)
    return keep


def paired_metrics(before_a, before_b, after_a, after_b, *, fps, window,
                   before_valid=None, after_valid=None, name='pair',
                   before_kind='released', clock='sensor', origin_s=0.,
                   window_kind='recording', role='fit', residual=True, residual_units='signal units',
                   edge_guard_s=0.):
    """Compute a comparison once; no hidden pair-specific finite-row dropping.

    before_valid/after_valid already combine each state's independently built
    source masks. No interpolation, processing or estimation occurs here. This
    low-level function applies no guard: edge_guard_s describes guards already
    applied on native source grids, and defaults to zero.
    """
    arrays = [np.asarray(v, dtype=float) for v in (before_a, before_b, after_a, after_b)]
    if any(v.shape != arrays[0].shape for v in arrays):
        raise ValueError('All paired reporting series must have identical shapes')
    n = len(arrays[0])
    if (not np.isfinite(fps) or fps <= 0 or not np.isfinite(origin_s)
            or not np.isfinite(edge_guard_s) or edge_guard_s < 0):
        raise ValueError('Invalid reporting grid')
    def mask(value):
        raw = np.ones(n, bool) if value is None else np.asarray(value)
        out = np.isfinite(raw) & raw.astype(bool)
        if out.shape != (n,):
            raise ValueError('Reporting masks must match the evaluation grid')
        return out.copy()
    window = mask(window)
    before = window & mask(before_valid) & rows_finite(arrays[0]) & rows_finite(arrays[1])
    after = window & mask(after_valid) & rows_finite(arrays[2]) & rows_finite(arrays[3])
    keep = before & after
    count = int(keep.sum())
    def score(a, b):
        a, b = a[keep], b[keep]
        status = 'ok'
        value = None
        if count < 2:
            status = 'no common samples' if count == 0 else 'insufficient samples'
        else:
            x, y = a - a.mean(axis=0), b - b.mean(axis=0)
            denom = np.sqrt(np.sum(x * x) * np.sum(y * y))
            if denom > 0:
                value = finite(np.sum(x * y) / denom)
                if value is None:
                    status = 'nonfinite score'
            else:
                status = 'constant signal'
        rms = finite(np.sqrt(np.sum((a - b) ** 2) / count)) if residual and count else None
        return value, rms, status
    b, rb, sb = score(*arrays[:2])
    a, ra, sa = score(*arrays[2:])
    delta = finite(a - b) if a is not None and b is not None else None
    return dict(name=name, kind='paired', role=role, before_kind=before_kind,
                window_kind=window_kind, clock=clock, origin_s=float(origin_s), fps=float(fps),
                n_frames=n, edge_guard_s=float(edge_guard_s), gap_guard_s=0.,
                ncc=dict(released=b, corrected=a),
                **(dict(rms=dict(released=rb, corrected=ra), rms_units=residual_units) if residual else {}),
                delta_ncc=delta, relative_ncc_gain=finite(delta / abs(b)) if delta is not None and b != 0 else None,
                status=dict(released=sb, corrected=sa), window_frames=int(window.sum()),
                before_frames=int(before.sum()), after_frames=int(after.sum()), support_frames=count,
                support_runs=[[int(start), int(start + length)] for start, length in sigproc.runs(keep)],
                support_duration_s=count / float(fps),
                coverage=count / int(window.sum()) if window.any() else None)


def on_sensor_grid(sensor, reference, tau, fps, *, sensor_valid=None, reference_valid=None,
                   ref_use=None, name='pair', before_kind='released', after_reference=None, residual=True,
                   sensor_support=None, reference_support=None, window=None, window_kind='recording',
                   residual_units='m/s^2', role='fit', clock='sensor', origin_s=0., edge_guard_s=None):
    """Keep existing signal values and the existing reference interpolator's knots.

    reference_valid is the original (not reporting-guarded) reference mask on
    this evaluation grid; ref_use is the unchanged interpolation support.
    Supplied sensor_support/reference_support must already include the declared
    native recording guards. Do not guard a resampled or padded grid again.
    """
    sensor_valid = rows_finite(sensor) if sensor_valid is None else np.asarray(sensor_valid) & rows_finite(sensor)
    reference_valid = rows_finite(reference) if reference_valid is None else reference_valid
    sv = guarded(sensor_valid, fps) if sensor_support is None else sensor_support
    rv = guarded(reference_valid, fps) if reference_support is None else reference_support
    after = (sigproc.at_times(reference, tau, fps, ref_use=ref_use)
             if after_reference is None else after_reference)
    at = sigproc.valid_on_grid(rv, np.arange(len(rv)) / fps, tau)
    return paired_metrics(sensor, reference, sensor, after, fps=fps,
                          window=window, before_valid=sv & rv,
                          after_valid=sv & at, name=name, before_kind=before_kind, residual=residual,
                          window_kind=window_kind, residual_units=residual_units, role=role,
                          clock=clock, origin_s=origin_s,
                          edge_guard_s=P.REPORT_EDGE_S if edge_guard_s is None else edge_guard_s)


def validation(before, after, reference, fps, *, name, before_kind='released',
               before_valid=None, after_valid=None, reference_valid=None,
               window=None, clock='reference', origin_s=0., edge_guard_s=None):
    """NCC-only validation on a fixed grid.

    Supplied validity masks must include the declared native source guards;
    otherwise finite native observations are guarded here.
    """
    bv = guarded(rows_finite(before), fps) if before_valid is None else before_valid
    av = guarded(rows_finite(after), fps) if after_valid is None else after_valid
    rv = guarded(rows_finite(reference), fps) if reference_valid is None else reference_valid
    return paired_metrics(before, reference, after, reference, fps=fps, window=window,
                          before_valid=np.asarray(bv) & rv, after_valid=np.asarray(av) & rv,
                          name=name, before_kind=before_kind, role='validation', residual=False,
                          clock=clock, origin_s=origin_s,
                          edge_guard_s=P.REPORT_EDGE_S if edge_guard_s is None else edge_guard_s,
                          window_kind='task intervals' if window is not None else 'recording')


def values(metric, key='ncc'):
    return tuple(np.nan if metric[key][state] is None else metric[key][state]
                 for state in ('released', 'corrected'))


def cohort(values):
    """Equal-weight comparisons with both NCC states defined."""
    array = np.asarray(list(values), dtype=float).reshape(-1, 2)
    return array[np.isfinite(array).all(axis=1)], len(array)


def cohort_text(values):
    array, total = cohort(values)
    med = np.median(array, axis=0) if len(array) else [np.nan, np.nan]
    return (f'median NCC {med[0]:.3f} -> {med[1]:.3f}; paired {len(array)}/{total}, '
            f'undefined {total - len(array)}; lower after in '
            f'{int((array[:, 1] < array[:, 0]).sum())}/{len(array)}')


def summary_cohort(takes):
    """Keep known-wrong controls visible but outside quality statistics."""
    from .evidence import positive_exclusion
    excluded = {name: reason for name, take in takes.items()
                if (reason := positive_exclusion(take))}
    return {name: take for name, take in takes.items() if name not in excluded}, excluded


def foot_pair_summary(takes):
    """Foot quality medians with explicit negative-control exclusion."""
    included, excluded = summary_cohort(takes)
    pairs = [metric for take in included.values()
             for key, metric in collect(take.get('reporting', {})).items()
             if key.endswith(('L_Foot.pair', 'R_Foot.pair')) and metric.get('kind') == 'paired'
             and not is_withheld(key, take.get('withheld', {}))]
    def median(field, state):
        values = [m.get(field, {}).get(state) for m in pairs]
        values = [v for v in values if v is not None and np.isfinite(v)]
        return float(np.median(values)) if values else None
    return dict(count=len(pairs), excluded_takes=excluded,
                median_ncc={s: median('ncc', s) for s in ('released', 'corrected')},
                median_rms={s: median('rms', s) for s in ('released', 'corrected')})


def foot_summary_text(takes):
    summary = foot_pair_summary(takes)
    show = lambda v: 'undefined' if v is None else f'{v:.4f}'
    return (f"Quality summary: {summary['count']} foot pairs; median NCC "
            f"{show(summary['median_ncc']['released'])} → {show(summary['median_ncc']['corrected'])}; "
            f"median RMS {show(summary['median_rms']['released'])} → {show(summary['median_rms']['corrected'])}. "
            f"Excluded known-wrong controls: {len(summary['excluded_takes'])} takes.")


def aggregate(takes):
    """One vote per take and metric; withheld comparisons never enter a median."""
    from .evidence import positive_exclusion
    groups = {}
    for take in takes.values():
        for key, metric in collect(take.get('reporting', {})).items():
            if metric.get('kind') != 'paired':
                continue
            group = groups.setdefault(key, dict(values=[], present=0, withheld=0, excluded=0))
            group['present'] += 1
            if positive_exclusion(take):
                group['excluded'] += 1
            elif is_withheld(key, take.get('withheld', {})):
                group['withheld'] += 1
            else:
                group['values'].append([metric['ncc']['released'], metric['ncc']['corrected']])
    out = {}
    for key, group in groups.items():
        array, total = cohort(group['values'])
        med = np.median(array, axis=0) if len(array) else [None, None]
        out[key] = dict(paired_count=len(array), undefined_count=total - len(array),
                        excluded_count=group['excluded'], withheld_count=group['withheld'], missing_count=len(takes) - group['present'],
                        median_ncc=dict(released=finite(med[0]), corrected=finite(med[1])),
                        median_delta_ncc=finite(np.median(array[:, 1] - array[:, 0])) if len(array) else None)
    return out


def collect(result, prefix=''):
    """Collect lightweight reporting definitions, without copying signal arrays."""
    out = {}
    if not isinstance(result, dict):
        return out
    if result.get('kind') in ('paired', 'single', 'diagnostic'):
        return {prefix: result}
    for key, value in result.items():
        if isinstance(value, dict):
            path = prefix if key == 'reporting' else '.'.join(x for x in (prefix, str(key)) if x)
            found = collect(value, path)
            if out.keys() & found.keys():
                raise ValueError('Duplicate reporting comparison path')
            out.update(found)
    return out


def collect_decisions(result, prefix=''):
    out = {}
    if not isinstance(result, dict):
        return out
    if 'decision_metrics' in result:
        out[prefix] = result['decision_metrics']
    for key, value in result.items():
        if key not in ('decision_metrics', 'reporting') and isinstance(value, dict):
            out.update(collect_decisions(value, '.'.join(x for x in (prefix, str(key)) if x)))
    return out


def is_withheld(path, withheld):
    return any(part in withheld for part in path.split('.'))


def find(comparisons, *, name, path=None):
    """Find a uniquely named comparison, optionally within a declared namespace."""
    found = [m for key, m in collect(comparisons).items()
             if m.get('name') == name and (path is None or path in key.split('.'))]
    if len(found) > 1:
        raise ValueError(f'Ambiguous reporting comparison: {name}')
    return found[0] if found else None


def summary_html(comparisons, withheld=None):
    def label(path, metric):
        parts = [p for p in path.split('.') if p not in ('pair', 'channels', 'feet', 'fits', 'reporting')]
        return ' / '.join(parts) or metric['name']
    lines = [f'<li>{html.escape(label(name, m))}: {html.escape(support_text(m))}</li>'
             for name, m in collect(comparisons).items()
             if m.get('kind') == 'paired' and not is_withheld(name, withheld or {})]
    return ('<details><summary>Reporting samples</summary><p>' + html.escape(DESCRIPTION)
            + '</p><ul>' + ''.join(lines) + '</ul></details>') if lines else ''


def with_reporting(result, comparison, channels=None):
    """Return a report view, preserving the input's decision scores and arrays."""
    result = dict(result)
    if 'decision_metrics' not in result:
        result['decision_metrics'] = copy.deepcopy({k: result[k] for k in
            ('ncc', 'rms', 'margin', 'ncc_channels', 'ncc_corr', 'selection_comparisons') if k in result})
    result['reporting'] = dict(pair=comparison, channels=channels or {})
    result['ncc'] = values(comparison)
    if 'rms' in comparison:
        result['rms'] = values(comparison, 'rms')
    if channels is not None:
        result['ncc_channels'] = {c: values(v) for c, v in channels.items()}
    return result


def attach(result, comparison, channels=None):
    """In-place report adapter."""
    result.update(with_reporting(result, comparison, channels))
    return result


def decision(result, key='ncc'):
    """Decision score, also for transient fits that have not been reported yet."""
    saved = result.get('decision_metrics', {})
    return saved[key] if key in saved else result[key]


def support_text(metric):
    coverage = metric['coverage']
    return (f"{metric['support_frames']} common frames, {metric['support_duration_s']:.3f} s, "
            + (f'{coverage:.1%} coverage' if coverage is not None else 'empty window')
            + f"; empirical edges {metric['edge_guard_s']:g} s; "
            + (f"gap neighborhoods {metric['gap_guard_s']:g} s; " if metric.get('gap_guard_s', 0) else '')
            + f"{metric['clock']} clock; before: {metric['before_kind']}")
