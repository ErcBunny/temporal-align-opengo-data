"""Keep an explicitly requested CPU pytest session off CUDA."""

import os


def pytest_configure(config):
    # Configure visibility before test collection imports PyTorch. Some parity
    # tests request CUDA locally; they must skip in a CPU-only session too.
    if os.environ.get('AUDIT_DEVICE', '').lower() == 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
