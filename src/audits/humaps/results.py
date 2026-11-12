"""Dataset result projection, independent of page construction."""

import numpy as np

from audit_core import reporting, fitting
from audit_core.results import pair_summary
from . import settings as S
from .settings import FEET
from .signals import sensor_fps


def summarize(data, sig, res):
    """Build the established index/alignment summary from an audited take."""
    fps_o, t_o = data['fps']['omc'], sig['t_omc']
    for name in fitting.pairs():
        res[name]['flags'] = fitting.quality_flags(res[name]) + ([] if sig.get(f'{name}_flat', True) else ['no flat stance'])
    omc_last = t_o[-1]
    ends = {name: dict(first_s=float(res[name]['tau'][0]), last_s=float(res[name]['tau'][-1]),
                       last_released_s=float(sig[f'{name}_t'][-1])) for name in fitting.pairs()}
    summary = ({name: pair_summary(res[name], extra=('flags', 'ball_ncc'))
                | {'ends': ends[name], 'fps': sensor_fps(data, name)}
                for name in fitting.pairs()}
               | {'Newton': res['Newton']['ncc'], 'fps_check': res['fps_check'], 'fps': fps_o,
                  'n_frames': len(t_o), 'n_frames_insole': len(sig[f'{FEET[0]}_t']), 'omc_last_s': float(omc_last),
                  'insole_gaps': data['insoles']['gaps'], 'omc_gaps': data['skeleton']['gaps'],
                  'feet_difference_ms': res['feet_difference_ms'], 'time0': data['time0'],
                  'foot_pitch_deg': {foot: sig[f'{foot}_pitch_deg'] for foot in FEET}})
    summary['reporting'] = reporting.collect(res)
    summary['decision_metrics'] = reporting.collect_decisions(res)
    return summary


def mark_foot_poses(results):
    """Retain the existing cross-take pose flags and return their evidence."""
    outliers = []
    for foot in FEET:
        by_subject = {}
        for _, name, summary in results:
            by_subject.setdefault(name.split('/')[0], []).append((name, summary))
        for runs_ in by_subject.values():
            if len(runs_) < 3:
                continue
            med = float(np.median([s_['foot_pitch_deg'][foot] for _, s_ in runs_]))
            for name, s_ in runs_:
                pitch = s_['foot_pitch_deg'][foot]
                if abs(pitch - med) > S.QUALITY_MAX_PITCH_DEV_DEG and 'foot pose off' not in s_[foot]['flags']:
                    s_[foot]['flags'].append('foot pose off')
                    outliers.append((name, foot, pitch, med, s_))
    return outliers


def dependency_job(job):
    """Fit a group member for ownership/pose decisions without writing a page."""
    from .settings import apply_settings
    from .data import load_take
    from .fit import audit
    subj, take, files, settings = job
    apply_settings(settings)
    data = load_take(files)
    sig, res = audit(data)
    summary = summarize(data, sig, res)
    return None, f'{subj}/{take}', summary
