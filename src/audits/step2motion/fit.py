"""Existing shared per-foot breakpoint/correction pipeline, cross-foot re-acceptance and independent Newton check."""

from audit_core import pipeline, sigproc, newton, params as P
from .signals import extract_signals, finite_filter


def fit_pair(s, fps):
    """Shared native-sensor fit followed by this dataset's reporting adapter."""
    from .metrics import foot_report
    return foot_report(s, pipeline.fit_sensor_pair(s, fps), fps)


def newton_check(data, sig, res):
    """Held-out Hips waveform check through the shared force-sum validator."""
    return newton.force_sum_check(sig, res, data['fps'], data['reference_fps'],
                                 before_kind='nominal_sync', clock='native BVH', filter_func=finite_filter)


def audit(data):
    from .metrics import foot_report
    sig = extract_signals(data)
    fps = data['fps']
    selections = {foot: pipeline.sensor_pair_selection(sig[foot], fps) for foot in sigproc.FEET}
    selections = pipeline.reaccept_groups(selections, groups=[tuple(sigproc.FEET)],
                                          window_s=P.REACCEPT_WINDOW_S)
    res = {foot: foot_report(sig[foot], pipeline.sensor_pair_result(sig[foot], fps, selections[foot]), fps)
           for foot in sigproc.FEET}
    res['Newton'] = newton_check(data, sig, res)
    return sig, res
