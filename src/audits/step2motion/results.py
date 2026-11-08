"""Dataset result projection, independent of page construction."""

from audit_core import reporting, sigproc
from audit_core.results import pair_summary


def summarize(data, sig, res):
    """Build the established index/alignment summary from an audited take."""
    fps, rfps = data['fps'], data['reference_fps']
    newton = res['Newton']
    summary = {foot: pair_summary(res[foot]) | {'fps': fps} for foot in sigproc.FEET}
    summary.update(Newton=newton['ncc'], newton_support_frames=newton['support_frames'],
                   display_force_scale=newton['display_force_scale'], fps=fps, reference_fps=rfps,
                   delta_s=data['delta_s'], **data['info'])
    summary['reporting'] = reporting.collect(res)
    summary['decision_metrics'] = reporting.collect_decisions(res)
    return summary
