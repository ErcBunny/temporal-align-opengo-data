# Running the audit tests

Activate an environment with pytest and the audit dependencies before running
the tests. NumPy, pandas, SciPy, PyYAML and Plotly are needed by the audits;
dataset readers also use packages such as h5py and ezc3d. CUDA checks require
PyTorch with CUDA and Triton. Find a suitable environment among the installed
mamba/conda environments by checking these dependencies, then activate it.

Run from the repository root:

```bash
mamba env list  # or: conda env list
# Activate a suitable environment from the list before running the commands below.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
AUDIT_DEVICE=cpu python -m pytest src/tests -q
AUDIT_DEVICE=cuda python -m pytest src/tests/test_fitting.py src/tests/test_accel.py src/tests/test_ncc_costs.py src/tests/test_breakpoint_costs.py src/tests/test_breakpoint_performance.py src/tests/test_correction_search.py src/tests/test_review_edges.py src/tests/test_ncc_gaps.py src/tests/test_step2motion.py -q
AUDIT_DEVICE=cpu python src/tests/test_reconstruct.py
```

Use separate processes for the CPU and CUDA commands. For an explicitly requested
CPU pytest session, `conftest.py` hides CUDA before collection, including from
tests that request CUDA locally. GPU-only cases then skip. The CUDA command
includes checks of both local kernels and the shared GPU service; if CUDA or
Triton is unavailable, GPU-only cases skip and do not establish GPU coverage.
An unset `AUDIT_DEVICE` permits automatic device selection and is not a CPU-only
verification.

Correction-search regressions cover sparse-plateau refinement and grid-row reuse,
undefined midpoint/sub-grid fallbacks, global search edges, support reselection
before refinement, and page/index diagnostics. Deterministic cell-evaluation
checks guard unnecessary work; full-run timing belongs in release provenance,
not hardware-dependent wall-clock assertions in unit tests.

The `python src/tests/test_*.py` entry points that invoke pytest require pytest
as well. The standalone reconstruction checks also need the original datasets
and their generated alignment files. Unavailable dataset-specific checks use
explicit pytest skips. The direct reconstruction entry point reports passed,
skipped, failed and error counts plus unavailable datasets in RECONSTRUCT_RESULT;
its multi-dataset check still tests every available dataset.

For a verification record, save passed and skipped counts separately, preferably
from pytest's JUnit XML (`--junitxml=...`), together with the exit status, explicit
device environment, Python version and dependency versions. Do not prescribe or
publish a machine-local environment name; select a suitable mamba/conda environment
using its installed dependencies.

The seven reference-based audits default to `methods.insole_acc_signal: vqf_world`.
Install their orientation dependencies in the selected environment:

```bash
python -m pip install -r src/requirements-inertial.txt
```

`vqf_world` uses offlineVQF 6D; `mahony_world` uses the AHRS Mahony IMU filter.
`body` retains component filtering followed by the norm and requires neither
orientation package. The selection affects only the insole acceleration used for
alignment. See [insole acceleration signals](../../doc/audit_note/insole_acc_signals.md).
Run logs and XML reports are local verification artifacts, not tracked files.

STEP2MOTION coverage (`test_step2motion.py`) checks native timestamp gaps, exact
calibration origins, BVH channel-order kinematics, per-foot acc/gyro fitting,
force independence, common-frame Hips validation, standard index columns,
NCC delta line style and standalone reconstruction. Set `data.dir` in its config
to the extracted BVH/TXT/JSON root. The shared CUDA checks also exercise its
warp-to-native-grid and per-foot fitting paths.

`test_ncc_gaps.py` verifies bounded interpolation for the shared NCC delta
diagnostic: exact dense-input parity, the configured short-gap limit, unfilled
recording edges, no diagnostic low-pass across long gaps, global window stride,
all-missing/short records, and gray missing-window shading with the existing line
style. Cross-dataset checks cover the shared configuration and original support
through processing fills and grid changes. `ncc_delta.max_gap_s` affects this
diagnostic only, not fitting or metrics.

`test_reporting.py` checks identical paired sample identities (including equal-size
but different masks), empty/single/constant inputs, residual units, empirical native
guards, preserved quality decisions, and independent gain/offset table views.
Report contract version 1 uses `reporting.edge_guard_s` at recording ends, never
the search radius. Original missing observations remain excluded without extra
internal-gap widening; existing quality masks are retained. See
[paired report metrics](../../doc/audit_note/reporting_metrics.md).

Set `AUDIT_RECONSTRUCT_RELEASE_ROOT=RELEASE_DIR` to check a separately generated
batch laid out as `RELEASE_DIR/<dataset>/<dataset>_alignment.json`, without
changing the default release directory. The default remains the audit output root;
datasets absent from an explicitly selected batch are reported as unavailable.

Set `AUDIT_REPORT_RELEASE_ROOT=RELEASE_DIR` when running `test_reporting.py` to
validate all seven generated alignment contracts, serialized support intervals/counts,
units, portable provenance and paired-cohort summaries. Without an explicitly
selected batch, these seven artifact checks skip; synthetic contract tests still run.
