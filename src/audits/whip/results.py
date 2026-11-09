"""WHIP take summaries independent of page construction."""

from audit_core import reporting, sigproc
from audit_core.results import pair_summary


def summarize(data, sig, res):
    fps = data['fps']
    summary = {foot: pair_summary(res[foot]) | {'fps': fps} for foot in sigproc.FEET}
    newton = res['Newton']
    summary.update(Newton=newton['ncc'], newton_support_frames=newton['support_frames'],
                   display_force_scale=newton['display_force_scale'], fps=fps, **data['info'])
    summary['reporting'] = reporting.collect(res)
    summary['decision_metrics'] = reporting.collect_decisions(res)
    return summary
