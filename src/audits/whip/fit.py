"""Independent per-foot fitting using the shared reference-pair pipeline, reconciled across the feet."""

from audit_core import pipeline, sigproc, newton, params as P
from .metrics import foot_report
from .signals import extract_signals


def newton_check(data, sig, res):
    """Apply the two IMU maps to held-out force; score on published motion frames."""
    return newton.force_sum_check(sig, res, data['fps'], data['fps'], clock='published motion')


def audit(data):
    sig = extract_signals(data)
    fps = data['fps']
    selections = {foot: pipeline.sensor_pair_selection(sig[foot], fps) for foot in sigproc.FEET}
    selections = pipeline.reaccept_groups(selections, groups=[tuple(sigproc.FEET)],
                                          window_s=P.REACCEPT_WINDOW_S)
    res = {foot: foot_report(sig[foot], pipeline.sensor_pair_result(sig[foot], fps, selections[foot]), fps)
           for foot in sigproc.FEET}
    res['Newton'] = newton_check(data, sig, res)
    return sig, res
