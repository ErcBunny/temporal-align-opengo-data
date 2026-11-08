"""Compatibility exports for the shared L/R score implementation."""

from audit_core.lr_score import (
    FEATURES,
    Scorer,
    features,
    stride_ms,
    confirm_peak,
    refinement
)

__all__ = ['FEATURES', 'Scorer', 'features', 'stride_ms', 'confirm_peak', 'refinement']
