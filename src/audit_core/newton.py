"""Held-out force-sum validation shared by native-grid reference audits.

Each foot is filtered before its own map is applied. Reporting intersects original
before/after observations on the fixed reference grid; force never selects a map.
"""

import numpy as np

from . import fitting, sigproc, reporting as R, params as P


def finite_filter(x, fps, *, return_values=False, edge_s=None):
    """Keep legacy filtered values and optionally expose the pre-edge-mask values.

    Both outputs use identical runs, input lengths and filter calls. Short runs
    remain missing in both; the extra output does not change estimation.
    """
    out = np.full_like(x, np.nan, dtype=float)
    values = np.full_like(out, np.nan) if return_values else None
    edge = int(np.ceil((P.EDGE_S if edge_s is None else edge_s) * fps))
    for a, count in sigproc.runs(np.isfinite(x)):
        if count <= max(3 * (P.NCC_LP_ORDER + 1), 2 * edge):
            continue
        out[a:a + count] = sigproc.lowpass(x[a:a + count], fps)
        if return_values:
            values[a:a + count] = out[a:a + count]
        out[a:a + edge] = np.nan
        if edge:
            out[a + count - edge:a + count] = np.nan
    return (out, values) if return_values else out


def force_sum_check(sig, res, fps, reference_fps, *, before_kind='released',
                    clock='reference', name='hips', filter_func=finite_filter):
    """Both force sums scored on identical finite reference frames; no fitting.

    The single display scale takes nominal mean force to mean g+a_y. It is not
    measured body mass and is never used to select an IMU correction.
    """
    rfps = reference_fps
    grid = sig['t_reference']
    raw_before, raw_after, before, after = np.zeros((4, len(grid)))
    report_before, report_after = np.zeros((2, len(grid)))
    for foot in sigproc.FEET:
        force = sig[foot]['force']
        nominal = dict(segs=[(0, len(force))] if len(force) else [], offsets=[0.], centres=[0.], rates=[0.])
        lp, report_lp = filter_func(force, fps, return_values=True)
        raw_before += fitting.warp(force, fps, nominal, grid=grid)
        raw_after += fitting.warp(force, fps, res[foot], grid=grid)
        before += fitting.warp(lp, fps, nominal, grid=grid)
        after += fitting.warp(lp, fps, res[foot], grid=grid)
        report_before += fitting.warp(report_lp, fps, nominal, grid=grid)
        report_after += fitting.warp(report_lp, fps, res[foot], grid=grid)
    ref = sig['newton_reference_lp']
    keep = np.zeros(len(grid), bool)
    keep[sigproc.scored(len(grid), rfps)] = True
    keep &= np.isfinite(before) & np.isfinite(after) & np.isfinite(ref)
    with np.errstate(divide='ignore', invalid='ignore'):
        decision_ncc = tuple(sigproc.ncc0(x[keep], ref[keep]) if keep.sum() >= 2 else float('nan')
                             for x in (before, after))
    bv, av = np.ones((2, len(grid)), bool)
    for foot in sigproc.FEET:
        valid = R.guarded(np.isfinite(sig[foot]['force']), fps).astype(float)
        nominal = dict(segs=[(0, len(valid))] if len(valid) else [], offsets=[0.], centres=[0.], rates=[0.])
        bv &= fitting.warp(valid, fps, nominal, grid=grid) > 1 - 1e-9
        av &= fitting.warp(valid, fps, res[foot], grid=grid) > 1 - 1e-9
    metric = R.validation(report_before, report_after, sig['newton_reference_lp_report'],
                          rfps, name=name, before_kind=before_kind,
                          before_valid=bv, after_valid=av, clock=clock, origin_s=float(grid[0]) if len(grid) else 0.,
                          reference_valid=R.guarded(np.isfinite(sig['newton_reference']), rfps))
    ncc = R.values(metric)
    scale = float(np.mean(ref[keep]) / np.mean(before[keep])) if keep.any() and np.mean(before[keep]) > 0 else np.nan
    return dict(ncc={name: ncc}, raw_released=raw_before * scale, raw_corrected=raw_after * scale,
                force_released=before * scale, force_lp=after * scale,
                support_frames=metric['support_frames'], display_force_scale=scale,
                decision_metrics={'ncc': {name: decision_ncc}}, reporting={name: metric})
