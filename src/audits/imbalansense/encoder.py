"""Compatibility exports for the shared L/R encoder implementation."""

from audit_core.lr_model import (
    ConvNet,
    conv_mlp,
    align_pair,
    align_hard,
    valid_mask,
    align_pair_m,
    align_hard_m,
    MoCoV3,
    load_model_config,
    NormStats,
    compute_norm_stats,
    ValueAugment
)

__all__ = ['ConvNet', 'conv_mlp', 'align_pair', 'align_hard', 'valid_mask', 'align_pair_m', 'align_hard_m',
           'MoCoV3', 'load_model_config', 'NormStats', 'compute_norm_stats', 'ValueAugment']
