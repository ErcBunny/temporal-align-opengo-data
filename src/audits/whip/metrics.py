"""Paired WHIP scores on original published sensor observations."""

from audit_core import reporting as R, sigproc


def foot_report(s, result, fps):
    reference_support = R.guarded(s['ref_valid'], fps)
    channels = {c: R.on_sensor_grid(s.get('report_aligned', s['aligned'])[c], s['reference'][c],
        result['tau'], fps, sensor_valid=s.get('report_observed', {}).get(c, s['valid']),
        reference_support=reference_support, ref_use=s['ref_valid'], name=c, residual=False,
        after_reference=s['raw_references'][c].at(result['tau']) if 'raw_references' in s else None)
        for c in sigproc.FOOT_CHANNEL_NAMES}
    metric = R.on_sensor_grid(s['fitted'], s['fit_ref'], result['tau'], fps,
        sensor_valid=s['valid'], reference_support=reference_support, ref_use=s['ref_valid'],
        after_reference=result['ref_at'])
    return R.with_reporting(result, metric, channels)
