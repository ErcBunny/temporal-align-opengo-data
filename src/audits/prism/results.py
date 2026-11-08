"""Dataset result projection, independent of page construction."""

from audit_core import reporting, fitting
from audit_core.results import pair_summary


def summarize(data, sig, res):
    """Build the established index/alignment summary from an audited take."""
    fps = data['info']['data_info']['fps']
    t = sig['force_sum']
    summary = ({name: pair_summary(res[name]) | {'fps': fps}
                for name in fitting.pairs()}
               | {'Newton': res['Newton']['ncc'], 'fps_check': res['fps_check'], 'fps': fps,
                  'n_frames': len(t)})
    summary['reporting'] = reporting.collect(res)
    summary['decision_metrics'] = reporting.collect_decisions(res)
    return summary
