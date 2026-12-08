"""Residual per-pair timing after author synchronization; fixed-reference force checks.

Both the insole and the posterior ForceShoe IMU are fitted independently to the
author-synchronized MVN foot; the two insole feet are then reconciled across the
pair (pipeline.reaccept_groups()). Force never selects a timing correction.
"""

import numpy as np

from audit_core import fitting, newton, pipeline, reporting as R, sigproc, params as P
from . import settings as S
from .metrics import foot_report
from .signals import extract_signals


def nominal(n):
    return dict(segs=[(0, n)], offsets=[0.], centres=[0.], rates=[0.])


def _warp_foot(force, corr, fps, grid, offset=0.):
    """A foot's low-passed force before / after its correction, and the two observation masks."""
    lp = newton.finite_filter(force, fps, return_values=True)[1] + offset
    old = nominal(len(force))
    before = fitting.warp(lp, fps, old, grid=grid)
    after = fitting.warp(lp, fps, corr, grid=grid)
    valid = R.guarded(np.isfinite(force), fps).astype(float)
    bv = fitting.warp(valid, fps, old, grid=grid) > 1 - 1e-9
    av = fitting.warp(valid, fps, corr, grid=grid) > 1 - 1e-9
    return before, after, bv, av, lp


def force_checks(data, sig, res):
    """Insole and ForceShoe Newton checks plus the per-foot insole vs ForceShoe check.

    The ForceShoe force in the cross-check stays at its author-synchronized placement;
    each force follows its own stream's correction in its Newton check. No force enters
    any residual timing fit.
    """
    fps, rfps = data['fps'], data['reference_fps']
    grid = sig['t_reference']
    mass = data['mass_kg']
    ref = sig['newton_reference']
    ref_lp = newton.finite_filter(ref, rfps, return_values=True)[1]
    ref_valid = R.guarded(np.isfinite(ref), rfps)

    insole, shoe = {}, {}
    for foot in sigproc.FEET:
        force = sig[foot]['force']
        before, after, bv, av, lp = _warp_foot(force, res[foot], fps, grid)
        raw_before = fitting.warp(force, fps, nominal(len(force)), grid=grid)
        raw_after = fitting.warp(force, fps, res[foot], grid=grid)
        insole[foot] = dict(before=before, after=after, bv=bv, av=av, lp=lp,
                            raw_before=raw_before, raw_after=raw_after)

        serials = data['info']['forceshoe_serials'][foot]
        parts = [data['shoes']['sensors'][s]['force'] for s in serials.values()]
        force = np.sum(parts, axis=0)
        offset = data['right_force_offset_n'] if foot == 'R_Foot' else 0.
        before, after, bv, av, lp = _warp_foot(force, res[f'{foot[0]}_ForceShoe'], fps, grid, offset=offset)
        raw_before = fitting.warp(force + offset, fps, nominal(len(force)), grid=grid)
        raw_after = fitting.warp(force + offset, fps, res[f'{foot[0]}_ForceShoe'], grid=grid)
        shoe[foot] = dict(before=before, after=after, bv=bv, av=av, lp=lp,
                          raw_before=raw_before, raw_after=raw_after, raw_force=force + offset)

    def total(parts, key):
        return sum(parts[foot][key] for foot in sigproc.FEET)

    def newton_metric(parts, name):
        bv = np.logical_and.reduce([parts[foot]['bv'] for foot in sigproc.FEET])
        av = np.logical_and.reduce([parts[foot]['av'] for foot in sigproc.FEET])
        metric = R.validation(total(parts, 'before') / mass, total(parts, 'after') / mass, ref_lp, rfps,
            name=name, before_kind='author_sync', before_valid=bv, after_valid=av,
            clock='author-synchronized ForceShoe', origin_s=0., reference_valid=ref_valid)
        return dict(ncc={name: R.values(metric)}, reporting={name: metric},
                    support_frames=metric['support_frames'],
                    raw_released=total(parts, 'raw_before') / mass,
                    raw_corrected=total(parts, 'raw_after') / mass,
                    force_released=total(parts, 'before') / mass,
                    force_lp=total(parts, 'after') / mass, reference_lp=ref_lp)

    nw = newton_metric(insole, 'com')
    fw = newton_metric(shoe, 'forceshoe')

    cross = {}
    for foot in sigproc.FEET:
        fs = shoe[foot]
        # The ForceShoe force is the fixed author-synchronized reference here.
        metric = R.validation(insole[foot]['before'], insole[foot]['after'], fs['lp'], fps,
            name=foot, before_kind='author_sync', before_valid=insole[foot]['bv'],
            after_valid=insole[foot]['av'], reference_valid=fs['bv'],
            clock='author-synchronized ForceShoe', origin_s=0.)
        cross[foot] = dict(ncc=R.values(metric), reporting=metric,
                           before=insole[foot]['before'], after=insole[foot]['after'],
                           reference=fs['lp'], raw_before=insole[foot]['raw_before'],
                           raw_after=insole[foot]['raw_after'], raw_reference=fs['raw_force'])
    return nw, fw, cross


def audit(data):
    """Signals and the four pair fits, then the two Newton checks and the cross-check."""
    sig = extract_signals(data)
    fps = data['fps']
    selections = {key: pipeline.sensor_pair_selection(sig[key], fps) for key in S.PAIRS}
    selections = pipeline.reaccept_groups(selections, groups=[tuple(sigproc.FEET)],
                                          window_s=P.REACCEPT_WINDOW_S)
    res = {key: foot_report(sig[key], pipeline.sensor_pair_result(sig[key], fps, selections[key]), fps)
           for key in S.PAIRS}
    res['Newton'], res['Newton_ForceShoe'], res['InsoleForceShoe'] = force_checks(data, sig, res)
    return sig, res
