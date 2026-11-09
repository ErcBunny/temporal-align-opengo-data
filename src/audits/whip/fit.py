"""Independent per-foot fitting using the shared reference-pair pipeline."""

from audit_core import pipeline, sigproc, newton
from .metrics import foot_report
from .signals import extract_signals


def newton_check(data, sig, res):
    """Apply the two IMU maps to held-out force; score on published motion frames."""
    return newton.force_sum_check(sig, res, data['fps'], data['fps'], clock='published motion')


def audit(data):
    sig = extract_signals(data)
    fps = data['fps']
    res = {foot: foot_report(sig[foot], pipeline.fit_sensor_pair(sig[foot], fps), fps)
           for foot in sigproc.FEET}
    res['Newton'] = newton_check(data, sig, res)
    return sig, res
