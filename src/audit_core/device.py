"""Shared execution-device selection for reference fitting and learned models."""

import os


def requested(explicit=None):
    """Explicit argument, then AUDIT_DEVICE, then auto."""
    value = str(explicit if explicit is not None else os.environ.get('AUDIT_DEVICE', 'auto')).lower().strip()
    value = value or 'auto'
    if explicit is None and value.startswith('cuda:'):
        raise ValueError('AUDIT_DEVICE must be auto, cpu or cuda; indexed devices require an explicit model argument')
    if value not in ('auto', 'cpu', 'cuda') and not (value.startswith('cuda:') and value[5:].isdigit()):
        raise ValueError('Execution device must be auto, cpu, cuda or cuda:<index>')
    return value


def resolve(explicit=None, *, cuda_available=None):
    """Use CPU when requested or CUDA is unavailable, matching reference fallback."""
    value = requested(explicit)
    if value == 'cpu':
        return 'cpu'
    if cuda_available is None:
        try:
            import torch
            cuda_available = torch.cuda.is_available()
        except ImportError:
            cuda_available = False
    if not cuda_available:
        return 'cpu'
    return 'cuda' if value == 'auto' else value
