"""Lightweight result projections shared by page and release consumers.

Decision metrics and empirical reporting remain separate namespaces. Top-level
metric aliases are part of the release contract.
"""

PAIR_FIELDS = ('segs', 'cut_times', 'breakpoints', 'offsets', 'centres', 'rates',
               'rate_widths', 'rate_spans', 'offset_spans', 'ellipses', 'fit_status',
               'fine_samples', 'rate_search', 'ncc', 'rms', 'margin', 'active',
               'ncc_channels', 'reporting', 'decision_metrics', 'normalization', 'motion_evidence')


def pair_summary(result, *, extra=(), required=False):
    """Project the common pair contract without copying search/signal arrays."""
    fields = PAIR_FIELDS + tuple(extra) + tuple(k for k in ('entering_offsets', 'breakpoint_locations') if k in result)
    return {key: result[key] for key in fields if required or key in result}
