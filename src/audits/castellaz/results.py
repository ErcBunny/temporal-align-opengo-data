"""Small take summaries shared by index and alignment serializers."""

import numpy as np

from audit_core import reporting, sigproc
from audit_core.results import pair_summary
from . import settings as S


def validation_pairs(summary):
    yield 'Newton.com', summary['Newton']['com']
    yield 'Newton_ForceShoe.forceshoe', summary['Newton_ForceShoe']['forceshoe']
    for foot in sigproc.FEET:
        yield 'InsoleForceShoe.' + foot, summary['InsoleForceShoe'][foot]


def validation_flags(summary):
    """Waveform screening only; never enters residual fitting or IMU quality flags."""
    return {name: ('undefined validation NCC' if not np.isfinite(pair[1]) else 'low validation NCC')
            for name, pair in validation_pairs(summary)
            if not np.isfinite(pair[1]) or pair[1] < S.QUALITY_MIN_NCC}


def summarize(data, sig, res):
    fps = data['fps']
    summary = {key: pair_summary(res[key]) | {'fps': fps} for key in S.PAIRS}
    summary.update(fps=fps, reference_fps=data['reference_fps'], **data['info'],
        author_sync=data['author_sync'], mass_kg=data['mass_kg'],
        Newton=res['Newton']['ncc'], newton_support_frames=res['Newton']['support_frames'],
        Newton_ForceShoe=res['Newton_ForceShoe']['ncc'],
        forceshoe_newton_support_frames=res['Newton_ForceShoe']['support_frames'],
        InsoleForceShoe={foot: res['InsoleForceShoe'][foot]['ncc'] for foot in sigproc.FEET})
    summary['reporting'] = reporting.collect(res)
    summary['decision_metrics'] = reporting.collect_decisions(res)
    summary['validation_flags'] = validation_flags(summary)
    return summary
