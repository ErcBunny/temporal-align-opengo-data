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
AUDIT_DEVICE=cuda python -m pytest src/tests/test_reference.py src/tests/test_fitting.py src/tests/test_accel.py src/tests/test_ncc_costs.py src/tests/test_breakpoint_costs.py src/tests/test_breakpoint_performance.py src/tests/test_correction_search.py src/tests/test_review_edges.py src/tests/test_ncc_gaps.py src/tests/test_step2motion.py src/tests/test_whip.py -q
AUDIT_DEVICE=cpu python src/tests/test_reconstruct.py
```

On Apple Silicon, `AUDIT_DEVICE=mps` runs reference fitting through PyTorch's Metal backend (float32; MPS has no
float64) and `AUDIT_DEVICE=cpu` remains the exact NumPy baseline for comparisons. CUDA-only checks skip when the
host has no CUDA.

Use separate processes for the CPU and CUDA commands. For an explicitly requested
CPU pytest session, `conftest.py` hides CUDA before collection, including from
tests that request CUDA locally. GPU-only cases then skip. The CUDA command
includes checks of both local kernels and the shared GPU service; if CUDA or
Triton is unavailable, GPU-only cases skip and do not establish GPU coverage.
An unset `AUDIT_DEVICE` permits automatic device selection and is not a CPU-only
verification.

Shared workflow coverage (`test_shared_workflows.py`, `test_lr_pipeline.py`)
checks reference-pair selection against the established merge, identifiability and misfit sequence,
independent decision and estimation masks, configuration replacement and scope
restoration, dataset style selection without import-time mutation, segment
overlaps and gaps, standalone reconstruction parity, optical rotations and
mass-weighting invariants, non-mutating report views, staged page metadata, and
learned sweeps with full, short and unavailable window support. The learned
tests use synthetic score curves and do not require a trained checkpoint.

The unified audit entry (`test_entry.py`) checks that every `cfg/audit_<dataset>.yaml`
names its audit (`audit:`) and dispatches to that package's `run.py`, that every
config loads through its own strict settings, and that only the audit's own stages
are accepted (audits without stages reject stage arguments, staged audits reject
unknown names). It does not run an audit. `test_train_lr.py` checks the separate
shared-model entry (`src/train_lr.py`, `cfg/train_lr.yaml`): the config lists the
audited datasets whose alignment files and raw data build the corpus, and missing
or empty inputs are reported together before any stage runs.

The shared reference pipeline uses each dataset's filter-edge-protected decision window;
max_shift_s only controls lag candidates and never reserves scoring support. A breakpoint
cut is nominated only where each side's nominated lag has local_support_fraction of its
min_common_s-long adjacent window as common samples, so a cut inside a sampling gap is not
nominated. After correction and the drift merge, a boundary next to an inactive, weak-motion, or
rate-at-grid-end segment is dropped before the misfit comparison; corrected NCC cannot override this check.
Merge/misfit compares candidate NCCs on intersected decision masks, with
min_common_s of finite samples. Insufficient or undefined common support keeps the current model; these
comparisons are serialized in selection_comparisons within each pair's
decision_metrics namespace. Reporting support remains separate.
test_selection_support.py covers misleading own-support gains, conservative
fallback, perfect-single fits and cross-pair re-acceptance of a rejected candidate
near an unpaired confirmed breakpoint. KEDL's MVC coarse search excludes missing sensor samples using joint
channel validity, retains per-channel standardization, and requires at least half
of the joint-valid sensor frames at each lag. `test_kedl_coarse.py` checks these
scores and the overlap rule against explicit real-pair NCC calculations.
Independent sensor/reference validity and common-support comparisons remain in force. Incomparable
UnderPressure misfit summaries report the comparison status instead of a numeric gain.

`test_dataset_decision_support.py` covers the actual dataset callers: PRISM saves
the selection cohort in decision metrics; WGPD preserves unknown attribution,
original walkway/force masks, shifted reference edges and per-lag coverage;
KEDL and HUMAPS retain native continuous support across different frame grids.
Its synthetic KEDL/HUMAPS checks execute search, correction and reporting.

Learned page/report checks retain recording order, missing-after probabilities,
calibration curves, refinement diagnostics and dataset-specific descriptions.
Wipperman release checks verify calibrated-head agreement and caveat membership;
a particular recording is not required to remain on one side of P(desync)=0.5
after a model change. Its selected wide-curve peak and unchanged initial correction
are checked independently of that probability.

Correction-search regressions cover sparse-plateau refinement and grid-row reuse,
undefined midpoint/sub-grid fallbacks, global search edges, support reselection
before refinement, and page/index diagnostics. Deterministic cell-evaluation
checks guard unnecessary work; full-run timing belongs in local run logs,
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

The reference-based audits default to `methods.insole_acc_signal: vqf_world`.
The key covers all raw measured IMU acceleration, including Physilog, Xsens DorsalFoot
and Delsys sites. Already-world and position-derived vectors retain their frames;
Delsys gyro supplies orientation only. Original acc and gyro validity is required for world acc.
Install their orientation dependencies in the selected environment:

```bash
# Orientation estimators used by methods.insole_acc_signal in reference-based audits.
python -m pip install vqf==2.1.2 ahrs==0.4.0
```

`vqf_world` uses offlineVQF 6D; `mahony_world` uses the AHRS Mahony IMU filter.
`body` retains component filtering followed by the norm and requires neither
orientation package. The selection covers raw measured IMU acceleration used for alignment;
already-world and position-derived vectors retain their frames. See [insole acceleration signals](../../doc/audit_note/insole_acc_signals.md).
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
Reporting uses `reporting.edge_guard_s` at recording ends, never
the search radius. Original missing observations remain excluded without extra
internal-gap widening; existing quality masks are retained. See
[paired report metrics](../../doc/audit_note/reporting_metrics.md).

Set `AUDIT_RECONSTRUCT_RELEASE_ROOT=RELEASE_DIR` to check a separately generated
batch laid out as `RELEASE_DIR/<dataset>/<dataset>_alignment.json`, without
changing the default release directory. The default remains the audit output root;
datasets absent from an explicitly selected batch are reported as unavailable.

Set `AUDIT_REPORT_RELEASE_ROOT=RELEASE_DIR` when running `test_reporting.py` to
validate all generated alignment contracts, serialized support intervals/counts,
units, portable output settings and paired-cohort summaries. Without an explicitly
selected batch, these artifact checks skip; synthetic contract tests still run.

Set `AUDIT_LR_RELEASE_ROOT=RELEASE_DIR` for Wipperman's learned release checks.
Missing releases explicitly skip. Generic table/head/flag contracts run for every
selected model. The direct Wipperman test entry point invokes pytest as well.

`test_lr_presentation.py` builds small scored/unscored releases and exercises all
the recording-page adapters, NPZ navigation order, the Wipperman
view, and shared report statistics. `test_lr_snapshot.py` covers frozen training
tables, changed workspace inputs, model compatibility, saved calibration arrays
and the explicit fallback source. These tests need no raw datasets or checkpoint.
`test_shared_workflows.py` also checks `AUDIT_SCRATCH_DIR`, scratch errors and the
prohibition on staging in release directories.

`test_reference.py` compares native-grid cubic queries and coarse/fine NCCs with
independent SciPy evaluations. It covers empty/short records, original knots and
neighboring float64 timestamps, subframe queries, finite processing placeholders,
gaps, isolated observations and separate query-eligibility guards. CPU, local
CUDA and shared CUDA evaluate the same stored coefficients. Compiled CPU queries
also preserve scalar/multiaxis shapes and never mutate the original coefficients.
Correction and peak margin use the native-grid cubic representation. The execution
configuration does not accept `correction.reference_upsample`, and the strict loader
rejects configs containing it. Alignment metadata may carry
`settings.correction.reference_upsample`; standalone reconstruction uses its saved
mapping. Pair reports and candidate decisions query the same native coefficients;
dataset-specific inputs, masks and edge guards may differ. See [reference interpolation](../../doc/audit_note/reference_interpolation.md).

`test_search_range_support.py` varies lag radii with fixed maps and checks identical decision support, scores, margins and quality across all reference configurations. It also checks KEDL eligibility, UnderPressure windows, real-pair walkway coarse search and attribution, independent walkway range configuration, and the current `quality` fields.

`test_foot_reference.py` checks the shared Leg/Foot/ToeBase frame and configurable
ToeBase-fixed offset across HUMAPS, STEP2MOTION and WHIP, invalid configuration
and pose support, and each dataset's raw/robust angular-speed source.
HUMAPS standing-pitch settings are diagnostic only. Execution configs use
`omc.foot_offset_m`. Saved time maps still rebuild.
The loaders (including KEDL and HGOM) require three finite metre coordinates, each within
[-0.25, 0.25], to catch accidental millimetre values.

`test_marker_foot_reference.py` checks KEDL's LM-first/MM-fallback triangle plane,
M origin and CAL_proj-to-M axis, HGOM's HEE/AJC/TOE frame and TOE origin,
dorsal z for both feet under rigid motion, configurable local offsets, missing
and degenerate pose support, and HGOM's independent HEE/TOE/FMH plate assignment.
KEDL and HGOM execution configs use `omc.foot_offset_m`. Saved maps still reconstruct.

Castellaz coverage (`test_castellaz.py`) checks Moticon rows and timestamp gaps,
ForceShoe counter rollover and shared-clock agreement, named MVNX normal frames and
segment points, MATLAB finddelay examples, author one-based crops, terminal-delay
slice lengths, Kaiser FIR resampling, the UnderPressure insole point and the
ForceShoe heel extension, independent insole/ForceShoe fitting to MVN, the two
Newton checks and the per-foot insole-vs-ForceShoe check, and standalone
reconstruction of both maps. Set `data.dir` to the extracted `Data/` directory
containing `Subject*/raw/`; the companion `getSubjectData.m` supplies the published
right-force offset. MATLAB is not required.

WHIP coverage (`test_whip.py`) checks the published 30 Hz TAR/NPZ reader,
three-point foot frames and assumed sensor offset, independent per-foot maps,
original observation support, shared pages and standalone reconstruction of all
per-foot sampled fields. Held-out Hips Newton checks cover independent force maps,
common observed samples, missing/short support, force/Hips isolation from IMU fitting,
shared STEP2MOTION presentation and validation-only metadata. Author code is not required at runtime.

`test_foot_robustness.py` checks ankle-marker priority and fallback, near-collinear
conditioning, guarded plane switches, dorsal sign flips and ambiguous guides,
continuous HGOM polarity under missing/jittering FMH, all-invalid MVC references,
rotation-equivariant vector Hampel filtering and angular speed, exact dropout-mask
lengths for short records, and physical insole motion diagnostics that retain finite weak candidates, plus configuration validation. KEDL/HGOM execution configs specify `omc.foot_min_triangle_sine` and
`omc.foot_max_angular_speed_rad_s`; KEDL additionally specifies
`correction.motion_thresholds.acc` and `correction.motion_thresholds.angvel`. These guards
affect estimation, not standalone reconstruction of the saved sensor mappings.

`test_pair_contract.py` checks frozen original-observation statistics, native affine reference clocks, selected-channel support, exact derivative moments for merged search seeds, typed event codes/timestamp values, real OpenGo step columns, and standalone grid-version parity. The KEDL metadata test also generates an index with active and inactive segments.

`test_parameter_policy.py` checks all default configurations, effective release metadata, measured/derived filter frequency responses through actual dataset callers, and native-rate pose protection. Custom configurations remain configurable and serialize their effective values.

`test_lr_support.py` checks per-foot missingness, retention of healthy-foot samples,
coarse shift/radius invariance, real-read edge support, pairwise comparisons with
one computable window, narrow fixed-cohort head features, explicit negative-control
exclusion, CPU device selection on a CUDA host, and local CPU/CUDA score parity.
`AUDIT_DEVICE=cpu` applies to both reference fitting and learned inference/training;
an explicit model device argument takes precedence. Backend unavailability retains
the existing CPU fallback. Frozen model artifacts are not retrained by these checks.


Final release verification explicitly selects the generated batch; missing selected
releases fail rather than skip. Run the ordinary CPU/CUDA suites separately, then:

```bash
AUDIT_DEVICE=cpu AUDIT_REPORT_RELEASE_ROOT=RELEASE_DIR python -m pytest src/tests/test_reporting.py -q
AUDIT_DEVICE=cpu AUDIT_RECONSTRUCT_RELEASE_ROOT=RELEASE_DIR AUDIT_RECONSTRUCT_ALL=1 python src/tests/test_reconstruct.py
```

The reconstruction release run checks every HGOM, KEDL and UnderPressure take
against the audit readers and saved affine equations, including HGOM without foot
pairs and case-insensitive KEDL MVNX names. Normal runs sample their first and last
takes; the other dataset checks retain their documented coverage. The explicit
all-recordings mode also widens learned reconstruction cases and stream-end checks.
Training saves corpus tables and NPZ arrays alongside the model. Calibration
reads those saved arrays. A model bundle without its original arrays retains the
existing calibrated heads; rebuilding references does not recover its training
inputs. Audit results do not require a manifest, content-hash binding or
publication gate.
