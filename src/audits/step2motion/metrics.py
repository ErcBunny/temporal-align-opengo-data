"""STEP2MOTION reports retain native reference support and the nominal baseline."""

from audit_core import reporting as R, sigproc


def foot_report(s, result, fps):
    channels = {c: R.on_sensor_grid(s.get('report_aligned', s['aligned'])[c], s['reference'][c], result['tau'], fps,
        sensor_valid=s.get('report_observed', {c: s['valid']})[c], reference_support=s['report_reference_support'],
        ref_use=s['ref_valid'], name=c, before_kind='nominal_sync', residual=False,
        after_reference=s['raw_references'][c].at(result['tau']) if 'raw_references' in s else None)
        for c in sigproc.FOOT_CHANNEL_NAMES}
    m = R.on_sensor_grid(s['fitted'], s['fit_ref'], result['tau'], fps,
        sensor_valid=s['valid'], reference_support=s['report_reference_support'],
        ref_use=s['ref_valid'], after_reference=result['ref_at'], before_kind='nominal_sync')
    return R.with_reporting(result, m, channels)
