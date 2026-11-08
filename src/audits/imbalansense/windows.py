"""Compatibility exports for the shared L/R windows implementation."""

from audit_core.lr_windows import (
    CAND_STEP,
    split_subjects,
    onsets,
    active_starts,
    stride_s,
    locks,
    sample_deltas,
    Sessions,
    ContrastiveWindows
)

__all__ = ['CAND_STEP', 'split_subjects', 'onsets', 'active_starts', 'stride_s', 'locks', 'sample_deltas',
           'Sessions', 'ContrastiveWindows']
