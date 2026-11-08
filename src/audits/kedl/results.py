"""KEDL result projection and internal timeline, independent of page rendering."""

from audit_core import reporting
from audit_core.results import pair_summary
from .settings import FEET
from .fit import xsens_timeline


def summarize(sig, fits, val, start, xr, xfits):
    """Build the existing summary after all stream fits and validations."""
    xs = sig['xsens']
    tl = (xsens_timeline(xr, {k: r for k, r in xfits.items() if r}, xs)
          if xs is not None and xs['segments'] else None)
    point = lambda f: {k: sig['feet'][f]['omc'][k] for k in ('along_m', 'below_m', 'set_on')}
    summary = {f: pair_summary(fits[f], extra=('centres_q',), required=True) | {'fps': sig['feet'][f]['fps'], 'delta': sig['feet'][f]['delta'],
                                                   'n_frames': len(sig['feet'][f]['released']), 'point': point(f)}
               if fits[f] else None for f in FEET}
    summary['Xsens'] = None if xs is None else dict(
        suit=None if not xr else (pair_summary(xr, extra=('centres_q', 'fps'), required=True) | {'delta': xs['delta'], 'excluded': xr['excluded'],
                                                                 'channel_ncc': xr['ncc_channels']}),
        segments={k: (pair_summary(r, extra=('centres_q', 'fps'), required=True) | {'delta': xs['segments'][k]['delta']})
                  for k, r in xfits.items() if r},
        present=list(xs['segments']), lost=xs['lost'], n_frames=xs['n_frames'], timeline=tl)
    summary.update(start=start, Newton=val['newton']['ncc'], Treadmill={f: val['treadmill'][f]['ncc'] for f in FEET},
                   authors=sig['authors'], shoe_m=sig['shoe_m'], n_qtm=sig['n_qtm'], insole_t0_ms=sig['insole_t0_ms'],
                   insole_step_ms=sig['insole_step_ms'])
    summary['reporting'] = reporting.collect(dict(fits=fits, validations=val, suit=xr, sensors=xfits))
    summary['decision_metrics'] = reporting.collect_decisions(dict(fits=fits, validations=val, suit=xr, sensors=xfits))
    return summary
