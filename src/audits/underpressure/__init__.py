"""Audit the UnderPressure time alignment of the insoles against the Xsens reference, starting from the
authors' alignment with the official parser's time-axis bug fixed: breakpoints and correction per foot,
validated by the Newton check, one interactive plotly page per take, an index of the per-take results
and an alignment file (the audit note: doc/audit_note/dataset/underpressure.md).

Insole acceleration for alignment is selected by methods.insole_acc_signal: vqf_world (default,
offlineVQF 6D), mahony_world (Mahony IMU, k_P=1, k_I=0.3), or body (component filtering then norm).
World methods rotate raw acceleration before the existing component filter and norm; gravity is
retained. Reference IMUs, other sensor sites and angular-speed processing keep their existing paths.

On a page (see src/audit_core for the controls): the bar's curves toggle switches the insole curves (their
differences and NCC delta too) between as read (off) and as used for alignment (on: methods.match_reference's
low-pass), the Newton check's curves with them (off: unfiltered, on: low-passed as its NCC compares them).

Data
----
Per take, from the raw files: the Moticon text export (moticon.txt/<take>.txt), the Xsens MVNX
(xsens.mvnx/<take>.mvnx) and the authors' sync points (sync.csv/<take>.csv). The official parser
(src/public/UnderPressure/parsing.py, MoticonTXT) takes the data rows as the frames: the time column
only sets the frame rate (nearest of 10, 25, 50, 100 fps), and empty cells are filled by linear
interpolation between the valid neighbours of their column, the ends held. It does not see the rows
missing from the file (the time column jumping by more than one step) and so closes up the time they
miss: every sample after such a gap comes that much early, a bug. Here the time axis is repaired from
the time column: each row is put on the frame grid by its time stamp, and the frames no row lands on
come back, filled like the empty cells to keep the axis continuous but left out of every fit and
metric. The MVNX gives 23 segment origins (m, z up) and orientations (quaternions) at 240 fps; frame 0
is its first "normal" frame (the official parser drops the identity and two T-pose frames before it).

Starting point: the authors' alignment, time axis repaired
----------------------------------------------------------
src/public/UnderPressure/preprocess.py resamples both systems onto n = round((m1 - m0) * fps_insole /
fps_xsens) frames, frame f taking Xsens frame m0 + f / n * (m1 - m0) and insole row i0 + f / n *
(i1 - i0), with (m0, m1) and (i0, i1) the sync.csv start / stop of the mocap and of that insole: per
insole, the straight line through the two sync points,

    Xsens frame = m0 + (frame - i0) * (m1 - m0) / (i1 - i0).

Here i0, i1 are the authors' sync rows taken to the frames of the repaired axis (the same instants), so
the line keeps the time the file misses between them instead of spreading it over the window. The
released window is [start, stop) only; here the same line maps every frame of the raw insole file, so
the parts outside the window (with the double-leg jumps the authors synchronized on) are extrapolated,
and the Xsens side is the whole recording. "Officially aligned" below means this starting point. Time
on the pages is Xsens time, frame / fps_xsens, from its frame 0. No series is resampled for drawing:
each insole sample is drawn at its mapped time, each Xsens sample at its frame.

Pairs
-----
- Feet, per foot: insole |acc| * g  vs  Xsens |a + g z| of a point on the foot segment, at the
  insole IMU (xsens.foot_point of the way from the back of the heel to the toe tip, on the sole; 0.5 =
  the sole's centre). The Xsens acc is the second derivative of the point's position (origin plus the
  rotated body offset); per differentiation a zero-phase low-pass (xsens.lowpass_hz), then a central
  difference. And in rad/s: insole |angular|  vs  the |angular velocity| of the Xsens foot segment's
  orientation (the rotation's central difference, low-passed like one differentiation of the acc).
  methods.foot_channels picks the channels a foot is fitted on (sigproc.foot_channels()); every foot also
  reports each channel's own NCC.
- Newton check, validation only: (F_L + F_R) / body weight in N/kg  vs  g + a_z of two references:
  the whole-body centre of mass (de Leva's 1996 segmental method on the Xsens
  segments, with the female / male parameters per subjects.csv) and the pelvis origin, a proxy, both
  differentiated the same way and low-passed at signals.ncc_lowpass_hz. The force is the insole's
  total force (N); the body weight is subjects.csv's (kg, weighed with the equipment).

Reported foot and Newton NCC use identical valid samples at the official and corrected
placements. Reporting.edge_guard_s protects the native recording ends; original missing
observations are excluded without extending internal gaps; no search-radius margin is reserved. The sync window remains a plot
annotation, not a reporting restriction.

With methods.match_reference, the difference subplot and the NCCs take the insole acc vector low-passed
as the Xsens position was (the xsens filtfilt twice, at the insole frame rate; the central differences'
own smoothing at 240 fps, < 5% below the cut-off, is left out), so the two sides have about the same
bandwidth.

Breakpoints and correction
--------------------------
The shared ones (src/audit_core: the package docstring; settings in the config's breakpoints and correction
sections), per foot, on the insole rows against Xsens at each row's officially mapped time (the rate a
correction of the official map's). Estimation uses independent sensor/reference masks with filter edges
only excluded. Reporting separately requires actual observations and valid reference
support at both placements, without a search-radius crop. Original official parser
fills remain part of the estimation pipeline but are not promoted to report
observations. The breakpoints found by the search are candidates:
after the drift merge, the foot is aligned without and with the candidates left, and they are kept when they
remove at least breakpoints.min_misfit_removed of the misfit 1 - NCC without them. The Newton check moves each
foot's low-passed force by that foot's correction (nothing fitted).

Figure (top to bottom)
----------------------
1. Feet, per foot: |acc| and |angular velocity| (insole, Xsens, corrected insole; the gyro corrected by
   its foot's correction), then | insole - Xsens | of |acc| of both feet as officially aligned (light)
   and corrected (dark)
2. Feet breakpoint search: per foot, the residual removed by a split at each row, one curve per
   split test over its segment (lighter = later); filled dot: candidate, hollow: best split rejected;
   right below, on the same tint, the same search on the feet as corrected (each insole sample against
   Xsens at its corrected time, drawn at the corrected times): a breakpoint it still finds is a step the
   correction did not take up
3. Newton check: force sum, Xsens references and corrected force sum
4. Windowed NCC delta of the pairs, officially aligned (light) and corrected (dark): NCC max within
   +/- ncc_delta.maxlag_s minus NCC at zero lag, ncc_delta.win_s windows every ncc_delta.step_s;
   officially aligned on a common grid at the insole frame rate over the time both systems cover,
   corrected each insole sample against Xsens at its corrected time; 0 where the zero lag is the
   best, the y range follows the curves
5. Correction search (a page of its own, <take>_search.html): a wide row per segment of each foot,
   each layer’s NCC minus its own maximum over the rate x offset grid with contours, the correction and its rate

On every time subplot: the sync.csv start and stop (solid lines) and, shaded, the extrapolated parts
outside them. Above each foot's subplot a line on its correction (per segment the offset at its
centre and the rate, NCC as officially aligned -> corrected, NCC peak margin) and the insole's clock
rate. Each breakpoint is a dashed line in its foot's color (on the foot's subplots, the
breakpoint search, the difference, the Newton check and the NCC delta), its step in its legend entry
and in a label on the foot's subplot, the stretch its step left without data shaded; a candidate not
kept is dotted on the breakpoint search.

Index and alignment file
------------------------
The index (one sortable group of rows per take, one row per segment): per foot the
breakpoints and steps, offsets and rate each with its plateau width, NCC before / after / gain, NCC peak
margin, RMS before / after / drop; per Newton reference the NCC before / after / gain; before = the
starting point. Each column header has a histogram of the column. The alignment file
(underpressure_alignment.json) has all it takes to build the corrected data (ALIGNMENT_MODEL) and per
take and foot the correction with its plateaus and the metrics.

Breakpoint search omits filter edges only. Sensor and reference masks are independent;
NCC nominates whole and side lags on real pairs. Each cut freezes its whole/split common
sensor samples, then compares split SSE with the best constant-lag SSE covering that
entire set. Both sides need breakpoints.min_common_s of real pairs and common samples.
Reference queries may cross the numeric sensor-side boundary. Fine correction freezes one real sample set per box, recomputing the whole box when
widened and rejecting query intervals crossing reference gaps. Candidate fits and quality scores retain their own decision support. Post-fit merge/misfit compares
candidates on common decision samples; see audit_core's method docstring.

Adaptive rate refinement uses audit_core.fitting on the original frozen fine samples: sparse
selected plateaus halve their local rate spacing, retaining all near-top basins and reusing
existing rows. correction.rate_refinement controls the point target and step floor; rate_search
records the actual step and stopping reason; unresolved plateaus are flagged and have no ellipse.
Undefined midpoint/sub-grid evaluations retain a finite grid correction on the same samples,
record rate_search.failures and the rate refinement undefined flag, and withhold the ellipse.
Resolved describes sampling density; global range boundaries are checked separately.
The step floor may prevent the first halving; enabled=false explicitly disables adaptation.

NCC delta uses the shared bounded-gap diagnostic: ncc_delta.max_gap_s (default 0.1 s)
permits internal short-gap interpolation only. Original sensor/reference masks survive
processing fills; larger gaps and missing ends remain unsupported. Low-pass filtering
runs within supported spans. Undefined window values break the existing lines; gray
bands mark the union of unavailable window-centre intervals. Force diagnostics start
from raw sums. This diagnostic does not alter fitting, public reporting, validation or reconstruction.

Reporting: audit_core.reporting, contract version 1. Paired scores use identical
samples, empirical reporting.edge_guard_s at recording ends, no extra internal-gap widening or search-radius crop.
Each channel records support, retaining input-reader joint observation constraints. Quality flags keep their
original per-candidate decision metrics. Merge/misfit compares candidates on intersected decision support
with at least min_common_s of samples; insufficient or undefined comparisons retain the current model.
selection_comparisons within decision_metrics records the samples, scores and decision. Reporting guards
do not enter model selection; signal preprocessing is unchanged.
"""
