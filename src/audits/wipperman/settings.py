"""The configuration: its sections and keys (SPEC, checked on loading) and the paths."""

import os

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

from audit_core import configspec as _configspec, runner as _runner
from audit_core import lr_config as _lr_config

# Dataset modules retain these shared path/worker helpers as their public entry points.
resolve = _configspec.resolve
physical_cores = _runner.physical_cores

# The six channels each foot's reader returns, in their order: the trained L/R encoder's input (the model's
# config.yaml has the same channels; the corpus readers of the ImbalanSense audit built them on OpenGo's six).
CHANNELS = _lr_config.CHANNELS
MODEL_SOURCE = 'ImbalanSense L/R model'


def spec():
    """The existing strict inference schema with this dataset's section names."""
    return _lr_config.inference_spec('wipperman')


def load_config(path):
    """Load this dataset's unchanged L/R configuration contract."""
    return _lr_config.load_inference_config(path, 'wipperman')
