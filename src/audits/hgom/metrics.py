"""HGOM per-foot and Newton reports, separate from clock/crop search diagnostics."""

from audit_core import reporting as R, sigproc
from .settings import INSOLE_FPS


def foot_report(out, ins_ch, ref, ref_raw, m, keep, pok, pt, Tr, ref_use, native_observed, native_fps, held):
    native = R.guarded(native_observed, native_fps) & pok
    rv = sigproc.valid_on_grid(native, pt, Tr)
    sv = R.guarded(held, INSOLE_FPS) & keep
    metric = R.on_sensor_grid(ins_ch, ref, out['tau'], INSOLE_FPS,
        sensor_support=sv, reference_support=rv, ref_use=ref_use, before_kind='coarse_lag',
        after_reference=out['ref_at'])
    channels = {c: R.on_sensor_grid(m[f'{c}_m'], ref_raw[:, k], out['tau'], INSOLE_FPS,
        sensor_support=sv, reference_support=rv, ref_use=ref_use, name=c,
        before_kind='coarse_lag', residual=False,
        after_reference=out['raw_references'][c].at(out['tau']) if 'raw_references' in out else None)
        for k, c in enumerate(('acc', 'angvel'))}
    return R.with_reporting(out, metric, channels)
