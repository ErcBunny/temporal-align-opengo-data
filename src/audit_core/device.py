"""Shared execution-device selection for reference fitting and learned models."""

import os


def requested(explicit=None):
    """Explicit argument, then AUDIT_DEVICE, then auto."""
    value = str(explicit if explicit is not None else os.environ.get('AUDIT_DEVICE', 'auto')).lower().strip()
    value = value or 'auto'
    if explicit is None and value.startswith('cuda:'):
        raise ValueError('AUDIT_DEVICE must be auto, cpu, cuda or mps; indexed devices require an explicit model argument')
    if value not in ('auto', 'cpu', 'cuda', 'mps') and not (value.startswith('cuda:') and value[5:].isdigit()):
        raise ValueError('Execution device must be auto, cpu, cuda, mps or cuda:<index>')
    return value


def resolve(explicit=None, *, cuda_available=None, mps_available=None):
    """Use CPU when requested or the requested accelerator is unavailable, matching reference fallback."""
    value = requested(explicit)
    if value == 'cpu':
        return 'cpu'
    try:
        import torch
    except ImportError:
        return 'cpu'
    if value == 'mps':
        available = mps_available if mps_available is not None else torch.backends.mps.is_available()
        return 'mps' if available else 'cpu'
    available = cuda_available if cuda_available is not None else torch.cuda.is_available()
    if available:
        return 'cuda' if value == 'auto' else value
    if value == 'auto':
        mps = mps_available if mps_available is not None else torch.backends.mps.is_available()
        return 'mps' if mps else 'cpu'
    return 'cpu'
