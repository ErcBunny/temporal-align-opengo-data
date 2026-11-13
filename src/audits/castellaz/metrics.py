"""Paired reporting on original observations; before means the published author synchronization."""

from audit_core import reporting as R, sigproc


def foot_report(s, result, fps):
    """Attach the paired report view to a pair fit, on the author-synchronized clock."""
    clock = 'author-synchronized ForceShoe'
    channels = {c: R.on_sensor_grid(s['report_aligned'][c], s['reference'][c], result['tau'], fps,
        sensor_valid=s['report_observed'][c], reference_support=s['report_reference_support'],
        ref_use=s['ref_valid'], name=c, before_kind='author_sync', residual=False,
        clock=clock, origin_s=0.) for c in sigproc.FOOT_CHANNEL_NAMES}
    m = R.on_sensor_grid(s['fitted'], s['fit_ref'], result['tau'], fps,
        sensor_valid=s['valid'], reference_support=s['report_reference_support'],
        ref_use=s['ref_valid'], after_reference=result['ref_at'], before_kind='author_sync',
        clock=clock, origin_s=0.)
    return R.with_reporting(result, m, channels)
