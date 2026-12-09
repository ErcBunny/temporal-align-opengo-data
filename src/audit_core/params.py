"""Explicit configuration snapshots with the ``P.NAME`` read interface.

Every audit reads them from its YAML config (configspec.load()) and selects a complete configuration with configure(), in main()
and again in each worker process. configure() replaces the complete audit state;
apply() overlays partial display settings. scope() supports
isolated calls without leaving another dataset's parameters installed.

Configuration belongs to the current context. New threads do not automatically
inherit it: pass a snapshot to configure() inside each task, or submit each task
through its own copy_context().run. Do not share one Context across concurrent
tasks. Dataset settings modules and figure styles remain process-wide; concurrent
dataset audits use separate worker processes, not threads.
"""

from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from types import MappingProxyType

# signal processing (sigproc)
OMC_LP_HZ: float
OMC_LP_ORDER: int
OMC_CENTRAL_DIFFS: int
GLITCH_SIGMAS: float
GLITCH_WINDOW_S: float
MATCH_OMC: bool
FOOT_CHANNELS: list
INSOLE_ACC_SIGNAL: str
IMU_LOWPASS_HZ: float
NCC_LP_HZ: float
NCC_LP_ORDER: int
NCC_WIN_S: float
NCC_STEP_S: float
NCC_MAXLAG_S: float
NCC_MAX_GAP_S: float
# empirical reporting support, independent of estimation
REPORT_EDGE_S: float
# breakpoints and correction (fitting)
CP_MAX_SHIFT_S: float
EDGE_S: float
MIN_SEARCH_S: float
CP_MIN_SHIFT_MS: float
CP_MIN_GAIN: float
CP_MEDIAN_WINDOW_S: float
CP_MIN_COMMON_S: float
CP_LOCAL_SUPPORT_FRACTION: float
CP_MIN_SPLIT_S: float
CP_MIN_SIDE_NCC: float
MERGE_MAX_STEP_MS: float
MERGE_MAX_NCC_LOSS: float
MIN_MISFIT_REMOVED: float
REACCEPT_WINDOW_S: float
CORR_RATES_PPM: tuple    # configspec.Grid
SITE_RATES_PPM: tuple    # configspec.Grid
CORR_OFFSETS_MS: tuple   # configspec.Grid
PEAK_TIE_TOL: float
RATE_PLATEAU_TOL: float
RATE_REFINEMENT: dict   # adaptive rate grid: enabled, min_points, min_step_ppm
ELLIPSE_FIT_DROP: float
MIN_EXCITATION: float
ACTIVITY_WINDOW_S: float
MIN_ACTIVE_S: float
MOTION_THRESHOLDS: dict  # selected physical acc/angvel diagnostics
VECTOR_HAMPEL_MODE: str
MARGIN_RANGE_S: float
MARGIN_EXCLUDE_MS: float
# quality flags (fitting.quality_flags(); only in an audit with a quality section)
QUALITY_MIN_NCC: float
QUALITY_MIN_MARGIN: float
# figures, pages and index
CURVES: str
MIN_WIDTH_PX: int
SEARCH_NCC_RANGE: float
SEARCH_CONTOURS: list
SEARCH_NCC_DECIMALS: int
ROW_HEIGHT_PX: int
VALIDATE_FIGURES: bool
COLORBAR_SPACE_PX: int
FIGURE_TITLE_PX: int
# the audit's pairs besides the feet, and its Newton check's references (set by each audit)
XSENS_SITES: list
NEWTON_REFS: list


@dataclass(frozen=True)
class Configuration(Mapping):
    """A read-only settings mapping, also usable through named attributes."""
    settings: Mapping

    def __post_init__(self):
        object.__setattr__(self, 'settings', MappingProxyType(dict(self.settings)))

    def __getitem__(self, name):
        return self.settings[name]

    def __iter__(self):
        return iter(self.settings)

    def __len__(self):
        return len(self.settings)

    def __getattr__(self, name):
        try:
            return self.settings[name]
        except KeyError:
            raise AttributeError(name) from None


_DEFAULTS = {'INSOLE_ACC_SIGNAL': 'vqf_world'}
_configuration = ContextVar('audit_configuration', default=Configuration(_DEFAULTS))
_known_names = set(__annotations__)


def __getattr__(name):
    return getattr(_configuration.get(), name)


def current():
    """Snapshot of the active configuration, including explicit overrides."""
    return Configuration(dict(_configuration.get()) | {k: globals()[k] for k in _known_names if k in globals()})


def configure(settings):
    """Install a complete configuration; omitted dataset settings do not leak."""
    _known_names.update(settings)
    for name in _known_names:
        globals().pop(name, None)
    configuration = Configuration(_DEFAULTS | dict(settings))
    _configuration.set(configuration)
    return configuration


def apply(settings):
    """Overlay partial settings."""
    return configure(dict(current()) | dict(settings))


@contextmanager
def scope(settings):
    """Temporarily select a complete configuration and restore it on every exit."""
    previous = _configuration.get()
    overrides = {k: globals()[k] for k in _known_names if k in globals()}
    configure(settings)
    try:
        yield current()
    finally:
        for name in _known_names:
            globals().pop(name, None)
        globals().update(overrides)
        _configuration.set(previous)
