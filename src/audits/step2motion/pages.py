"""STEP2MOTION take and search pages using the shared panels, curves and shell."""

import numpy as np

from .results import summarize

from audit_core import figures, pageshell, sigproc, takefigure
from . import settings as S
from .data import load_take
from .fit import audit
from .settings import apply_settings


def build_panels(data, *, sig=None, res=None, summary=None):
    if sig is None or res is None:
        sig, res = audit(data)
    if summary is None:
        summary = summarize(data, sig, res)
    fps, rfps = data['fps'], data['reference_fps']
    t = sig['t']
    panels = takefigure.Panels()
    takefigure.reference_foot_panels(panels, sig, res, fps, 'BVH')

    newton = res['Newton']
    takefigure.newton_proxy_panel(panels, sig, newton, 'BVH')

    # The existing line style, with bounded interpolation and explicit gap shading.
    p = takefigure.ncc_delta_panel(panels, sigproc.FEET)
    for foot in sigproc.FEET:
        s, r = sig[foot], res[foot]
        diagnostic = lambda x, ref: sigproc.sliding_ncc_with_gaps(
            x, ref, fps, S.NCC_MAX_GAP_S, valid_a=s['valid'])
        (c, delta), (_, delta_aligned) = (diagnostic(x, s['fit_ref']) for x in (s['shown'], s['fitted']))
        (c2, delta2), (_, delta2_aligned) = (diagnostic(x, r['ref_at']) for x in (s['shown'], s['fitted']))
        takefigure.ncc_delta_curves(p, foot, figures.PAIR_LABELS[foot], (c, delta, delta_aligned),
            (np.interp(c2, t, r['tau']), delta2, delta2_aligned))
    takefigure.force_sum_delta(p, newton, sig['newton_reference'], rfps, origin_s=data['delta_s'])
    takefigure.ncc_delta_gap_bands(p, S.NCC_MAX_GAP_S)
    takefigure.ncc_delta_range(p)
    takefigure.search_rows(panels, [(res[foot], j, takefigure.segment_row_title(
        figures.PAIR_LABELS[foot], res[foot], j, a / fps, b / fps, res[foot]['centres'][j]))
        for foot in sigproc.FEET for j, (a, b) in enumerate(res[foot]['segs'])], S.SEARCH_ROW_HEIGHT,
        steps=figures.coarse_steps_text(sites='no additional IMU sites'))
    takefigure.breakpoint_marks(panels, {foot: takefigure.marks_of(res[foot]) for foot in sigproc.FEET})
    panels.reporting = summary['reporting']
    return panels, summary


def page_job(job):
    subject, take, path, out_dir, previous, following, settings = job
    apply_settings(settings)
    data = load_take(path)
    sig, res = audit(data)
    summary = summarize(data, sig, res)
    panels, summary = build_panels(data, sig=sig, res=res, summary=summary)
    name = f'{subject}/{take}'
    out = pageshell.write_pages(out_dir, subject, take, panels, name, name + ': correction search',
        previous, following, pageshell.page_curve_toggle(figures.smoothed_like_omc(), filtered=True))
    return out, name, take, summary
