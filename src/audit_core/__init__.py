"""The machinery the time-alignment audits share; each dataset's audit (src/audit_<dataset>.py, the package
src/audits/<dataset>/) is built on it with its own loading, signals, figure, index and alignment file.

Modules
-------
- params: the tunable settings the shared code reads (P.NAME), set from the audit's config (apply())
- configspec: config types, the sections every audit has, load()
- sigproc: filters, OMC-style derivatives, the feet's channels, NCC and residual, NCC delta
- deleva: de Leva's segment parameters (the centre of mass of the Newton check)
- lr_refine: bounded adaptive refinement of the learned L/R timing candidates
- fitting: the breakpoint search and the per-segment correction of a pair
- ncc_costs: NCC candidate-side lags, SSE split gains and integer-lag NCC refits
- ncc_best_gpu: fused float64 sufficient statistics for those NCC refits on the GPU
- accel: the inner loops of the breakpoint search and the correction on the GPU (PyTorch with CUDA, and Triton)
  where one is available, else NumPy; one process holds the GPU and serves the workers (AUDIT_DEVICE=cpu: NumPy)
- figures: colors, curves, notes and subtitles, render_plotly()
- takefigure: the building blocks of a take's figure (panels, breakpoint-search panels, correction-search rows,
  breakpoint marks, NCC delta curves)
- pageshell: the take and search pages (toolbar, write_pages())
- indexpage: the index table (columns, cells, scripts, histograms, write_index())
- indexnotes: the notes above the index table, with the sections every audit has
- alignfile: the alignment file (the per-pair JSON, the shared model texts, write())
- runner: config argument, worker pool (and the GPU server around it: gpu_server()), page navigation, serving the
  pages

Pairs
-----
A pair is a sensor series against its reference, both on the sensor's frames, each (n, channels): per foot
the insole IMU against the reference's foot (|acc| and |angular velocity|; methods.foot_channels picks the
channels it is fitted on, sigproc.foot_channels()), and per site of an audit (P.XSENS_SITES) its IMU against
the reference at the site. A reference derived from positions (OMC) is differentiated by a low-pass and a
central difference per differentiation, its frame steps passed through a Hampel filter first
(sigproc.hampel_steps(): a glitch of the fit drops out); with methods.match_omc the sensor side gets the same
smoothing for breakpoints, correction, NCC and residual (sigproc.matched()).

Breakpoints
-----------
Per pair, from the per-frame squared residual (sensor minus reference, summed over the channels) by binary
segmentation, without max_shift_s + edge_s at either end: in a segment, the best split k gives each side its
own shift, maximizing each side's multichannel NCC. The split with the largest SSE drop is tested,
using the minimum whole-segment SSE as the denominator. Shifts are searched within +/- max_shift_s of the segment's
center: 0 (as released) for the whole take, then the best shift its side had in the parent's split, so
several breakpoints can add up beyond that range. A split is a breakpoint when it removes at least min_gain
of the segment's minimum residual energy over constant shifts, the shift jumps by at least
min_shift_ms, both sides are at least min_split_s long and both reach an NCC of at least min_side_ncc at
their best shift (a smaller residual can also come from a waveform mismatch the shift does not explain, and
the residual cannot tell); then both sides are searched the same way. After the candidate search, every
segment's integer-frame shift is refitted by maximizing its multichannel NCC in the same search window, and
breakpoints whose neighbouring shifts differ by less than min_shift_ms are dropped. The shifts are constant
per segment, so a long take's steady drift alone can split it: after the correction, a breakpoint whose step
is below merge_max_step_ms and without which the corrected NCC drops by no more than merge_max_ncc_loss is
merged (smallest step first, the merged segment searched around its longer part's line; fitting.merge_drift()).
The breakpoints left are kept only if they remove at least min_misfit_removed of the misfit 1 - NCC of the pair
as one segment (fitting.misfit_check()): splitting must explain clearly more than a drift does. All of these are
in the config's breakpoints section.

Correction
----------
Per pair: an offset and a clock rate per segment between its breakpoints, each segment fitted on its own (a
breakpoint can hide a small step or come with a change of the rate, so one rate for the take need not fit
its segments), maximizing the segment's zero-lag NCC (multichannel) over the grids of the config's correction
section, the rates and the offsets coarse to fine (every coarse_step of the grids, then every fine_step over
the smallest box around the coarse cells near the segment's best). Each offset holds at its segment's
centre, the mean time weighted by w(t) = sum over channels of (d reference/dt)^2 (where a small shift
changes the residual most): there a change of the rate leaves the best offset in place when sensor and
reference have the same waveform. Offsets are searched around the segment's breakpoint-search shift. The
reference is read at sub-frame times by a cubic spline (correction.reference_upsample). The fitted rate is
always used. Each segment's peak is reported as its plateaus (the rates within
correction.rate_plateau_tolerance of its best NCC, the offsets whose best NCC over the rates is within it; a
short segment's rate plateau is wide, its rate poorly determined) and as an ellipse (a quadratic fitted near
the peak, within correction.ellipse_fit_drop: the area of its contour at the plateau tolerance and its tilt,
the correlation of offset and rate). The rate and the offset are taken at the peak, refined to sub-grid
precision by a parabola through the best grid point and its neighbours; where grid points tie with the
maximum (correction.peak_tie_tolerance), each end of that top is refined so, and a top still flat after
that is taken at its middle. A segment with too little motion (correction.min_excitation, min_active_s) has
no rate and keeps its integer-lag NCC shift. The NCC peak margin (the peak over the best NCC at least
correction.margin_exclude_ms away) flags segments a lag a gait cycle off would fit almost as well. No sensor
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
of each pair: the segment's NCC minus its maximum over the rate x offset grid with contours (red: the plateau
tolerance), the correction and its rate.
"""

import os

# The takes run in parallel processes; multithreaded BLAS inside each would oversubscribe the CPUs.
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
