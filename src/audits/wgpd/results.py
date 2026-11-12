"""Dataset result projection, independent of page construction."""

import numpy as np

from audit_core import reporting, fitting
from audit_core.results import pair_summary
from .settings import FEET, FPS, NEWTON_REFS, SIDE, WALKWAY_LABELS
from .signals import sync_flags
from .fit import decide_status, take_flags
from .verdicts import MANUAL_TAKE_FLAGS


def summarize(data, sig, res):
    """Build the established index/alignment summary from an audited take."""
    n, cont = data['n'], data['continuity']
    t = np.arange(n) / FPS
    for foot in FEET:
        res[foot]['flags'] = fitting.quality_flags(res[foot]) + sync_flags(res['sync'][foot])
    status = decide_status(data, res)
    def ends(foot):
        has, tau = sig[foot]['data'], res[foot]['tau']
        a, b = int(np.argmax(has)), int(n - 1 - np.argmax(has[::-1]))
        return dict(first_released_s=a / FPS, last_released_s=b / FPS, first_s=float(tau[a]), last_s=float(tau[b]))

    nan2 = (float('nan'), float('nan'))
    checks = {key: (res['checks'][key]['ncc'] if res['checks'][key] else nan2) for key in WALKWAY_LABELS}

    def walkway_xsens(wx):
        """The walkway on the Xsens clock (and on the insoles' as released) for the summary."""
        if wx is None:
            return None
        fit = lambda f: None if f is None else dict(
            offset=f['offsets'][0], offset_span=f['offset_spans'][0], rate=f['rates'][0],
            rate_span=f['rate_spans'][0], centre=f['centres'][0], flags=f['flags'],
            fit_status=f['fit_status'][0], fine_samples=f['fine_samples'][0], rate_search=f['rate_search'][0],
            midpoint=(sum(f['segs'][0]) - 1) / (2 * FPS),
            ncc=f['ncc'], rms=f['rms'], margin=f['margin'], reporting=f['reporting'])
        return dict(cover_s=wx['cover_s'], stride_s=wx['stride_s'], max_shift_s=wx['max_shift_s'],
                    xsens=fit(wx['xsens']), released=fit(wx['released']), passes=wx['passes'])

    summary = ({foot: pair_summary(res[foot], extra=('flags',), required=True) | {'ends': ends(foot), 'fps': FPS} for foot in FEET}
               | {'Newton': {ref: (res['checks'][ref]['ncc'] if res['checks'][ref] else nan2) for ref in NEWTON_REFS},
                  'walkway': checks, 'walkway_xsens': walkway_xsens(res['checks']['walkway_xsens']),
                  'n_frames': n, 'last_frame_s': float(t[-1]),
                  'insole_gaps': {SIDE[f]: data['feet'][f]['gaps'] for f in FEET},
                  'xsens_errors': {SIDE[f]: data['feet'][f]['xsens_errors'] for f in FEET}
                  | {'LowerBack': data['lowerback_errors']},
                  'continuity': cont,
                  'take_flags': take_flags(data, res) + status['flags']
                                + MANUAL_TAKE_FLAGS.get(data.get('take'), []), 'native_units': data['native_units'],
                  'weight_kg': data['weight_kg'], 'status': status, 'shank_sync': res['sync']})
    summary['reporting'] = reporting.collect(res)
    if data.get('take') in MANUAL_TAKE_FLAGS:
        summary['review_verdict'] = dict(status='known_wrong_correction',
            source='manual negative control', device_attribution='undetermined')
    summary['decision_metrics'] = reporting.collect_decisions(res)
    return summary
