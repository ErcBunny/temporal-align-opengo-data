"""KEDL reporting on fixed sensor/QTM grids, preserving all fit placements."""

import numpy as np
from audit_core import reporting as R, sigproc
from .settings import OMC_FPS


def fit_report(out, fps, rel, delta, sensor, refs, aligned, on_frames, tau, search_reference,
               observed=None, *, before_kind='author', names=None):
    names = list(sensor) if names is None else names
    native_t = np.arange(len(next(iter(refs.values()))[0])) / OMC_FPS
    support = {}
    sensor_support = {}
    channels = {}
    for c in sensor:
        native = R.guarded(np.isfinite(refs[c][0]), OMC_FPS) & refs[c][1]
        support[c] = sigproc.valid_on_grid(native, native_t, rel)
        original = sensor[c][2] if observed is None else observed[c]
        sensor_support[c] = R.guarded(original, fps) & sensor[c][2] & np.isfinite(sensor[c][1])
        channels[c] = R.on_sensor_grid(aligned[c], on_frames[c], tau, fps,
            sensor_support=sensor_support[c], reference_support=support[c], ref_use=search_reference,
            name=c, before_kind=before_kind, residual=False,
            after_reference=out['raw_references'][c].at(tau) if 'raw_references' in out else None)
    m = R.on_sensor_grid(out['ins'], out['ref0'], tau, fps,
        sensor_support=np.logical_and.reduce([sensor_support[c] for c in names]),
        reference_support=np.logical_and.reduce([support[c] for c in names]), ref_use=search_reference,
        after_reference=out['ref_at'], before_kind=before_kind,
        residual_units='m/s^2' if 'acc' in names else 'rad/s')
    for metric in [m, *channels.values()]:
        metric['baseline_time_origin_s'] = float(rel[0])
        metric['baseline_step_s'] = 1 / fps
    return R.with_reporting(out, m, channels)


def validation_report(sig, fits, out, *, before_kind='author'):
    from .signals import on_qtm
    grid = sig['t_qtm']
    before, after = {}, {}
    for foot, pr in sig['feet'].items():
        r = fits[foot]
        valid = R.guarded(np.isfinite(pr['force']), pr['fps']).astype(float)
        whole = [(0, len(valid))]
        before[foot] = on_qtm(grid, pr['released'], valid, whole) > 1 - 1e-9
        after[foot] = on_qtm(grid, r['tau'] if r else pr['released'], valid, r['segs'] if r else whole) > 1 - 1e-9
        f, tm = out['forces'][foot], out['treadmill'][foot]
        tm['decision_metrics'] = {'ncc': tm['ncc']}
        m = R.validation(f['released'], f['corrected'], pr['belt'], OMC_FPS, name=foot,
            before_kind=before_kind, before_valid=before[foot],
            after_valid=after[foot], reference_valid=R.guarded(np.isfinite(pr['belt']), OMC_FPS) & pr['belt_valid'],
            clock='QTM')
        tm['reporting'] = {'treadmill': m}
        tm['ncc'] = R.values(m)
        tm['frames'] = m['support_frames']
    nw = out['newton']
    nw['decision_metrics'] = {'ncc': dict(nw['ncc'])}
    nw['reporting'] = {}
    for name, (ref, valid) in sig['newton'].items():
        m = R.validation(nw['released'], nw['corrected'], nw['refs'][name][1], OMC_FPS,
            name=name, before_kind=before_kind,
            before_valid=np.logical_and.reduce(list(before.values())),
            after_valid=np.logical_and.reduce(list(after.values())),
            reference_valid=R.guarded(np.isfinite(ref), OMC_FPS) & valid, clock='QTM')
        nw['reporting'][name] = m
        nw['ncc'][name] = R.values(m)
