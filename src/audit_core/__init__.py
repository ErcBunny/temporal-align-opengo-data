"""The machinery the time-alignment audits share; each dataset's audit (src/audits/<dataset>/, run by the single
entry src/run_audit.py) is built on it with its own loading, signals, figure, index and alignment file.

Modules
-------
- params: configuration snapshots and scopes, with compatible P.NAME reads; configure() selects an audit
- configspec: config types, the sections every audit has, load()
- channels, pair: frozen native observation statistics and shared physical motion evidence
- dependencies: deterministic context closure for cross-take decisions
- reference: native-grid cubic coefficients and matching NumPy/Triton queries, with explicit gap support
- sigproc: filters, OMC-style derivatives, the feet's channels, NCC and residual, NCC delta
- inertial: selectable insole acc magnitude (offlineVQF world frame by default, Mahony world frame, or body frame)
- deleva: de Leva's segment parameters (the centre of mass of the Newton check)
- geometry: rigid marker rotations, filled marker positions and trusted optical-reference support
- resampling: segment-local interpolation with explicit missing-sample policies
- opengo: text-export parsing, timing classes and bounded gap filling; dataset adapters retain their grids
- lr_refine: common-support L/R anchor selection (simple) and legacy bounded adaptive refinement (legacy)
- lr_model, lr_windows, lr_score: shared encoder, training windows and learned L/R score sweeps
- lr_audit: learned L/R inference, calibrated heads and output tables
- lr_config: shared inference-only L/R configuration schema and validation
- lr_pages: learned L/R recording, training and calibration figures and page workers
- lr_report: learned L/R report statistics and per-recording alignment projections
- lr_snapshot: saved training tables and arrays for model reports and calibration
- fitting: the breakpoint search and the per-segment correction of a pair
- pipeline: common reference-pair orchestration, retaining each dataset's decision support
- results: lightweight pair projections; datasets project their own take summaries before rendering
- reporting: paired empirical report metrics, separate from decision metrics
- legacy_costs: residual/fixed-support objectives used by tests and direct callers
- breakpoint_costs: real-pair NCC lag proposals and common-sample SSE split gains
- ncc_costs: fixed-support NCC statistics used by the auxiliary acceleration utilities
- ncc_best_gpu: fused float64 sufficient statistics for those NCC refits on the GPU
- accel: the inner loops of the breakpoint search and the correction on the accelerator (PyTorch with CUDA and
  Triton, or Apple MPS in float32 with torch.compile-fused cell batches) where one is available, else NumPy;
  one process holds the accelerator and serves the workers (AUDIT_DEVICE=cpu: NumPy)
- figures: colors, curves, notes and subtitles, render_plotly()
- takefigure: the building blocks of a take's figure (panels, breakpoint-search panels, correction-search rows,
  breakpoint marks, NCC delta curves)
- pageshell: the take and search pages (toolbar, write_pages())
- indexpage: the index table (columns, cells, scripts, histograms, write_index())
- indexnotes: the notes above the index table, with the sections every audit has
- alignfile: the alignment file (the per-pair JSON, the shared model texts, write())
- runner: config argument, worker pool (and the GPU server around it: gpu_server()), page navigation, serving the
  pages
- correction_costs: frozen-support affine correction objectives
- device: explicit argument/environment device selection
- evidence: hard positive-corpus exclusions
- lr_support: per-proposal windows and pairwise comparison cohorts
- newton: held-out force/motion validation
- policy: common defaults, effective settings and justified stage differences

Pairs
-----
A pair is a sensor series against its reference, with original sensor observations and a native reference, each (frames, channels): per foot
the insole IMU against the reference's foot (|acc| and |angular velocity|; methods.foot_channels picks the
channels it is fitted on, sigproc.foot_channels()), and per site of an audit (P.XSENS_SITES) its IMU against
the reference at the site. A reference derived from positions (OMC) is differentiated by a low-pass and a
central difference per differentiation, its frame steps passed through a Hampel filter first
(sigproc.hampel_steps(): a glitch of the fit drops out); with methods.match_omc the sensor side gets the same
smoothing for breakpoints, correction, NCC and residual (sigproc.matched()).
methods.insole_acc_signal selects all raw measured IMU acceleration: vqf_world (default), mahony_world, or body.
The world methods estimate orientation from raw acc and gyro, rotate acc, apply the dataset component filter,
then take its magnitude with gravity retained. Already-world and position-derived vectors retain their frames;
angular-speed magnitudes use body components. Delsys gyro is orientation-only, not an additional fit channel.

Breakpoints
-----------
Per pair, binary segmentation on real sensor/reference pairs, omitting edge_s at the recording ends
but not reserving max_shift_s. Sensor and reference validity are independent; reference queries may cross
the numeric sensor-side boundary and never score endpoint copies. Each candidate side and the whole node
nominate integer shifts by maximum multichannel NCC within +/- max_shift_s of the inherited shift (zero
at the root). The whole nomination and piecewise nomination define a frozen set of common sensor samples,
with at least min_common_s on each side. A candidate cut is eligible only when each side's nominated shift
has local_support_fraction of its min_common_s-long window adjacent to the cut as common samples, so a
cut inside a sampling gap is not nominated. The constant-shift null is refitted by minimum SSE among shifts
covering every common sample. Gain is one minus the split SSE divided by that null SSE, on the same samples;
candidate cuts are the frames of that gain curve. A centre-anchored median filter of breakpoints.median_window_s
is applied first, and the selected cut is the midpoint of the first contiguous plateau of exactly equal
filtered maxima. The unfiltered gain at that cut is tested against min_gain. Both sides must span min_split_s,
their common-sample NCC must reach min_side_ncc and their shift difference must reach min_shift_ms. Recursion
may accumulate shifts beyond the initial search radius. Each final segment is refitted by real-pair integer-lag NCC, and adjacent
segments with less than min_shift_ms shift difference are merged. Different cuts can have different common
samples: this gain is a within-cut model comparison, not a claim of identical support across every cut.

The shifts are constant
per segment, so a long take's steady drift alone can split it: after the correction, a breakpoint whose step
is below merge_max_step_ms and without which the corrected NCC drops by no more than merge_max_ncc_loss is
merged (smallest step first, the merged interval's constant integer lag re-searched by NCC; fitting.merge_drift()).
A boundary next to an inactive segment, a weak-motion segment, or a segment whose active rate plateau reaches
its search-grid end is dropped unconditionally (fitting.identifiability_gate()): corrected NCC cannot make an
unidentified fit evidence of a timing change; its merged interval is anchored by the same constant
integer-lag NCC re-search.
The breakpoints left are kept only if they remove at least min_misfit_removed of the misfit 1 - NCC of the pair
as one segment, its constant integer lag re-searched (fitting.misfit_check()): splitting must explain clearly
more than a drift does. A perfect one-segment fit has no misfit to remove and keeps no breakpoints. Each candidate pair is scored on
the intersection of its original decision masks, with finite sensor/reference values, at least
max(2, ceil(min_common_s * fps)) frames, and channel demeaning on that same sample set.
An insufficient or undefined comparison keeps the current model. Its sample identities, counts,
own-support/common NCCs and decision are recorded in decision_metrics.selection_comparisons
within each pair's namespace. These comparisons do not refit candidates or use reporting guards.
After both members of a complementary pair are selected, a confirmed breakpoint without a partner
within reaccept_window_s on the other member re-accepts that member's rejected candidate with the
largest residual removed in the same window (pipeline.reaccept_groups()). The confirmed cut is the
evidence, so merge_drift(), identifiability_gate() and misfit_check() do not run again; the misfit
verdict is still recorded and cannot remove the re-accepted cut.
Thresholds, including reaccept_window_s, are in the config's breakpoints section.

Correction
----------
Estimation excludes filter edges only, using independent sensor and reference masks. Coarse proposals
use each candidate's real pairs, with at least breakpoints.min_common_s worth of samples. The fine box
includes all near-top coarse proposals, including distinct peaks, and freezes one sensor sample set valid throughout the box. Each query's full range must stay in
one valid reference run, including internal gaps; cubic interpolation is per valid run. Widening the box
reselects samples and recomputes every cell. The fine support also needs breakpoints.min_common_s worth of
samples. Refinement stays inside that box, so parameters, plateaus
and ellipse use the same objective. Disconnected near-optimal basins have no single ellipse;
true multiple peaks are retained, not smoothed away. Coarse/fine display layers have their own maxima and are labelled
accordingly. Decision windows exclude edge_s only, independently of max_shift_s; original observation masks
and actual reference-query validity determine support. Candidate decision windows depend only on the sensor; reference support is queried at each candidate time. Candidate comparisons use the intersection of their actual decision samples.
Per pair: an offset and a clock rate per segment between its breakpoints, each segment fitted on its own (a
breakpoint can hide a small step or come with a change of the rate, so one rate for the take need not fit
its segments), maximizing the segment's zero-lag NCC (multichannel) over the grids of the config's correction
section, the rates and the offsets coarse to fine (every coarse_step of the grids, then every fine_step over
the smallest box around the coarse cells near the segment's best). Each offset holds at its segment's
centre, the mean time weighted by w(t) = sum over channels of (d reference/dt)^2 (where a small shift
changes the residual most): there a change of the rate leaves the best offset in place when sensor and
reference have the same waveform. Derivatives are computed within valid reference runs only; invalid frames
and isolated samples have zero weight. Offsets are searched around the segment's breakpoint-search shift. The
reference is read at sub-frame times by direct evaluation of native-grid cubic polynomials. Offset/rate search
and peak margin use the supplied fitting reference mask to define the not-a-knot spline runs and knots.
Pair reports and candidate decisions query the same native coefficients; construction masks retain
original quality-admitted knots and independent query guards restrict recording edges. CPU uses compiled polynomial
evaluation for repeated scoring queries; local CUDA and shared CUDA use Horner evaluation without a
dense-grid linear approximation. Stored native timestamps resolve interval ownership when q*fps rounds
across a knot; fixed-support NCC normalization is fused into one reduction kernel. Fitting-internal
query-support guards do not remove knots; dataset-provided reference masks, including any recording-edge
exclusions, still define them. The fitted rate is
always used. Sparse rate plateaus trigger local step halvings (correction.rate_refinement): all near-top
rate proposals are retained with a row of padding, existing rows are reused, and new midpoints use the
original frozen fine samples. Refinement stops with the configured minimum plateau-point count or before
the next halving crosses the minimum step; an unresolved grid is flagged and has no ellipse. rate_search records the actual
step, stopping reason and support-defining box. Earlier levels remain available in the search plot.
The step floor limits the next halving and can prevent even the first; enabled=false explicitly disables
adaptation. Resolved describes plateau sampling density, not containment within the global rate range.
Undefined new midpoint NCC retains the last finite grid. Undefined sub-grid NCC uses its best evaluated
joint rate/offset point. Partially undefined initial common cells retain their best finite cell. All these
keep the finite correction active, record rate_search.failures and the
rate refinement undefined flag, and withhold its ellipse. Undefined coarse NCC or an all-undefined initial
common-support grid still leaves no valid fine fit to retain.
Each selected peak is reported by its local connected plateau spans (rates and offsets
within correction.rate_plateau_tolerance of its best NCC; a short segment's rate plateau is wide, its rate
poorly determined). When a single local quadratic describes the peak, its ellipse is reported too
(fitted and checked for connectivity within max(correction.ellipse_fit_drop, correction.rate_plateau_tolerance): the area of its contour at the plateau tolerance and its tilt,
the correlation of offset and rate). No ellipse is reported for fewer than 10 near-top cells,
a quadratic without a valid peak, or an inactive segment without a completed fine search. The rate and the
offset are taken at the peak, refined to sub-grid
precision by a parabola through the best grid point and its neighbours; where grid points tie with the
maximum (correction.peak_tie_tolerance), each end of that top is refined so, and a top still flat after
that is taken at its middle. Activity differences and RMS windows stay within valid reference runs;
invalid frames and isolated samples contribute no activity. Physical motion evidence uses selected
channels in their original units and observation runs, with correction.motion_thresholds and min_active_s.
Weak finite segments remain applied with flags, but their adjacent breakpoints are dropped by the
identifiability gate. Uncomputable normalization, insufficient samples or
undefined NCC retains the local entering coarse shift, composed with the dataset's starting mapping.
The NCC peak margin (the peak over the best NCC at least
correction.margin_exclude_ms away) flags segments a lag a gait cycle off would fit almost as well. Each segment's
margin uses common finite sensor samples whose entire lag-query interval stays in one valid reference run.
No sensor
series is resampled: each sample keeps its value and is placed at its corrected time (drawn there, so a data
loss shows as a gap; nothing is filled in), and the smooth reference is interpolated at those times for NCC,
residual and NCC peak margin. After the correction, the breakpoint search runs once more on the pair as
corrected (fitting.residual_breakpoints()): a breakpoint it still finds is a step the correction did not
take up.

Pages
-----
On a page: drag to zoom (all subplots share the time axis), scroll to zoom, double-click to reset. Each
subplot has its own legend to its right (click an entry to hide the curve). The bar at the top (it stays in
view when scrolling) links to the previous / next take, the index and the take's correction-search page,
toggles the cursor line with the values of every curve at that time (only in the subplot under the cursor),
toggles the sensor curves between as released (off) and as used for alignment (on; display.curves sets the
start), and holds plotly's own mode bar on its right. The correction-search page has a wide row per segment
of each pair: each layer’s NCC minus that layer’s maximum over the rate x offset grid with contours (red: the plateau
tolerance), the correction and its rate.

Paired reports use audit_core.reporting: identical support in both states,
empirical recording-edge guards, original missing observations excluded without
extra internal-gap widening, no search-radius crop. Decision
scores remain separate and govern flags and selection.
"""

import os

# The takes run in parallel processes; multithreaded BLAS inside each would oversubscribe the CPUs.
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
