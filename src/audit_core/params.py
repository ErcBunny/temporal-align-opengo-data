"""The tunable settings the shared code reads, as ``P.NAME`` (``from audit_core import params as P``).

Every audit reads them from its YAML config (configspec.load()) and sets them here with apply(), in main()
and again in each worker process (a worker does not see main()'s values). An audit that has no use for one
(e.g. no Xsens sites, no OMC smoothing) leaves it unset; the code that reads it is then never reached."""

# signal processing (sigproc)
OMC_LP_HZ: float
OMC_LP_ORDER: int
OMC_CENTRAL_DIFFS: int
GLITCH_SIGMAS: float
GLITCH_WINDOW_S: float
MATCH_OMC: bool
FOOT_CHANNELS: list
INSOLE_ACC_SIGNAL = 'vqf_world'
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
CP_MIN_COMMON_S: float
CP_MIN_SPLIT_S: float
CP_MIN_SIDE_NCC: float
MERGE_MAX_STEP_MS: float
MERGE_MAX_NCC_LOSS: float
MIN_MISFIT_REMOVED: float
CORR_RATES_PPM: tuple    # configspec.Grid
SITE_RATES_PPM: tuple    # configspec.Grid
CORR_OFFSETS_MS: tuple   # configspec.Grid
PEAK_TIE_TOL: float
RATE_PLATEAU_TOL: float
RATE_REFINEMENT: dict   # adaptive rate grid: enabled, min_points, min_step_ppm
ELLIPSE_FIT_DROP: float
REFERENCE_UPSAMPLE: int
MIN_EXCITATION: float
ACTIVITY_WINDOW_S: float
MIN_ACTIVE_S: float
MARGIN_RANGE_S: float
MARGIN_EXCLUDE_MS: float
# quality flags (fitting.quality_flags(); only in an audit with a quality section)
QUALITY_MIN_NCC: float
QUALITY_MIN_MARGIN: float
QUALITY_SHIFT_EDGE_S: float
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


def apply(settings):
    """Set the settings ({NAME: value}; names the shared code does not read are kept too, unused)."""
    globals().update(settings)
