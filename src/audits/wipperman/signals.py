"""Estimate the gait period from active, gap-free windows to bound local timing refinement."""

import numpy as np

from audits.imbalansense.windows import active_starts, stride_s


def stride_ms(L, R, bad, cfg):
    """Median per-foot force period in the scoring-sized active windows, or None without a clear period.
    Only bounds refinement; it is not an independent timing reference."""
    win = min(len(L), cfg['data']['window_samples'])
    if win < cfg['data']['min_window']:
        return None
    starts = np.unique(np.linspace(0, len(L) - win, cfg['session']['n_windows']).astype(int))
    starts = starts[active_starts(L, R, win, cfg, starts)]
    periods = []
    for start in starts:
        if bad[start:start + win].any():
            continue
        for x in (L, R):
            period = stride_s(x[start:start + win, 0], 1000 / cfg['data']['grid_ms'])
            if period is not None:
                periods.append(period)
    return None if not periods else float(np.median(periods)) * 1000


def confirm_peak(scorer, L, R, bad, cfg, correction_rows, options):
    """Require support across the moving windows before accepting a jump from a weak local peak.
    Windows may overlap; agreement is a consistency check, not independent timing validation."""
    grid = cfg['data']['grid_ms']
    span = cfg['session']['span_ms'] // grid
    curves, starts = scorer.curves(L, R, span, cfg, bad=bad, center=correction_rows, shrink=True)
    if curves is None:
        return dict(accepted=False, fraction=None, n_windows=0, reason='no_windows')
    residual = (curves.argmax(axis=1) - span) * grid
    vote = ((np.abs(residual) <= options['rescue_vote_tolerance_ms'])
            & (curves[:, span] >= options['rescue_min_score']))
    fraction = float(vote.mean())
    enough = len(starts) >= options['rescue_min_windows']
    accepted = enough and fraction >= options['rescue_vote_fraction']
    return dict(accepted=bool(accepted), fraction=fraction, n_windows=int(len(starts)),
                reason='accepted' if accepted else 'insufficient_windows' if not enough else 'window_disagreement')
