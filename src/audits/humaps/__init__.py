"""Audit the HUMAPS-4D time alignment against the Qualisys motion capture (OMC) reference, one
interactive plotly page per take plus an index of the per-take results (the audit note:
doc/audit_note/dataset/humaps.md).

Insole acceleration for alignment is selected by methods.insole_acc_signal: vqf_world (default,
offlineVQF 6D), mahony_world (Mahony IMU, k_P=1, k_I=0.3), or body (component filtering then norm).
World methods rotate raw acceleration before the existing component filter and norm; gravity is
retained. Reference IMUs, other sensor sites and angular-speed processing keep their existing paths.

On a page (see src/audit_core for the controls): the bar's curves toggle switches the sensor curves of the feet and
IMU sites (their differences, always against the filtered OMC reference, and NCC delta too) between as released
(off) and as used for alignment (on: the smoothing of methods.match_omc), the Newton check's curves with them (off:
unfiltered, on: low-passed as its NCC compares them).

Data
----
Per take, from the released CSVs under data.dir: the Moticon insole export
(Pressure/<subj>/<take>/insoles.csv; 100 Hz, a uniform 10 ms Time grid except that some takes drop a
sample, the rows then placed on the grid with the frames no row lands on left out of every fit and
metric), the Delsys IMU export (IMU/<subj>/<take>/imu.csv; 148.148... Hz, its ACC_GYRO TIME column is
TIME[0] + frame * 6.75 ms with TIME[0] up to ~7 ms), the Qualisys skeleton
(Motion_Capture/Skeleton/<subj>/<take>/skeleton.csv; tab-separated, 120 Hz, frame = its Frame column - 1,
positions in mm; QTM writes a joint it lost as (0, 0, 0), and some joints jump off their path for a
frame or two or snap by tens of cm (omc.glitch_*, omc.jump_threshold_m): those positions are
interpolated for the filters' sake and, with omc.dropout_margin_s either side, left out of the fits and
metrics of the pairs whose reference uses the joint) and the subject
measurements (Measures/<subj>/measures.txt: weight kg, height m, gender). Every stream's time is
t = frame / fps from its first sample (the alignment file reports each time column's first value). The
streams' first samples are within a few ms of each other (the insole software triggers the sEMG and
Qualisys systems); whether they are aligned in content is what this audit measures.

Pairs
-----
All signals are in m/s^2 (force in N/kg). No sensor series is resampled: each sample keeps its value
and is placed at its own frame time t = frame / fps; the smooth OMC reference is read at other times
by a cubic spline.

- Feet, per foot: insole |acceleration| * g  vs  OMC |a + g z| of a point fixed to the foot near the
  insole IMU: P = ToeBase + R @ omc.foot_offset_m, default (-0.035, 0, -0.035) m. The shared
  right-handed frame has x along Foot -> ToeBase, y = unit((Leg - Foot) cross x), z = x cross y.
  Standing pitch is diagnostic only. In rad/s insole |angular|  vs  the |angular velocity| of the skeleton's foot
  orientation (the rotation's central difference, low-passed like one differentiation of the OMC acc).
  methods.foot_channels picks the channels a foot is fitted on (sigproc.foot_channels()); every foot also
  reports each channel's own NCC. Every OMC reference (acc, |angular velocity|) is computed from frame steps
  passed through a Hampel filter (sigproc.hampel_steps(): a step that is an outlier among its neighbours is
  replaced by their median; omc.glitch_sigmas, glitch_window_s), so the glitches of the skeleton's fit that
  the joint checks above miss (it jumps within a frame or two, mostly in the swing) drop out; the take's page
  shows the feet's references as released or filtered with the curves toggle.
- IMU sites, per site in methods.imu_sites (Delsys sensors on the limbs): sensor |acceleration| * g
  vs  OMC |a + g z| of the point site_point of the way along the sensor's segment (Arm: Arm-ForeArm,
  Forearm: ForeArm-Hand, Thigh-*: UpLeg-Leg, Leg-*: Leg-Foot). Only the magnitude is compared: the
  Delsys raw acc is in the sensor frame (mounting orientation unknown, each axis clipped at +/-2 g).
  A wired device on the same trigger chain as the insoles: its offset and rate against the OMC show
  whether the OMC side and the trigger are sound, and so whether the insole offsets and rates are the
  insoles'.
- Newton check, validation only: (F_L + F_R) / body weight in N/kg  vs  g + a_z of each OMC reference
  in methods.newton_refs: the whole-body centre of mass (de Leva's 1996 segmental method on the QTM
  joints with approximations, humaps/signals.py) and the Hips joint, a proxy.

With methods.match_omc, for breakpoints, correction, NCC and residual the sensor side (insole acc
magnitude, IMU acc magnitude) first gets the smoothing the OMC acc went through (the omc filtfilt
plus the smoothing of a central difference, once per differentiation), so the two sides have the same
bandwidth and the residual stays small where aligned.

Breakpoints and correction
--------------------------
The shared ones (src/audit_core: the package docstring; settings in the config's breakpoints and correction
sections), per pair: per foot and per IMU site, the residual on the sensor's frames (the OMC reference splined
there); the IMU sites have their own rate grid (correction.site_rate_ppm). The NCC and residual RMS are taken
on common before/after samples with independent empirical reporting guards. The Newton check applies each foot's correction to
its force (each foot's force low-passed on the insole's frames first, then interpolated at the corrected
times), so its NCC gain is an independent check of the foot corrections.

Figure (top to bottom)
----------------------
1. Feet, per foot: |acc| and |angular velocity| (insole, OMC, corrected insole; the gyro corrected by its
   foot's correction), then | insole - OMC | of |acc| of both feet before / after
2. Feet breakpoint search: per foot, the residual removed by a split at each frame, one curve per
   split test over its segment (lighter = later); filled dot: breakpoint, hollow: best split rejected;
   right below, on the same tint, the same search on the feet as corrected: a breakpoint it still
   finds is a step the correction did not take up
3. Newton check: force sum, the OMC references, corrected force sum (unfiltered, or low-passed at
   signals.ncc_lowpass_hz as the NCC compares them)
4. Per IMU site (Delsys): the acc magnitude (sensor, OMC, corrected) and | sensor - OMC |;
   the sites' breakpoint search and its repeat after correction
5. Windowed NCC delta of the pairs as released (light) and corrected (dark; the force sum against the
   first Newton reference): NCC max within +/- ncc_delta.maxlag_s minus NCC at zero lag,
   ncc_delta.win_s windows every ncc_delta.step_s, both sides low-passed at signals.ncc_lowpass_hz
6. Correction search (a page of its own, <take>_search.html): a wide row per segment of each pair,
   each layer’s NCC minus its own maximum over the rate x offset grid with contours
On every time-axis subplot: the OMC time left out for its pairs shaded gray (lost joints with their
margin). On the sensor, OMC and corrected curves of the feet and IMU sites, a dot at each end: the
stream's first and last sample (the paper's single start / stop trigger would put the corrected ends on
the OMC's; the pair's note gives how far they are). A banner on top for withheld results and flags found
after the page was written.

Index
-----
One sortable row per take (and one more per further segment): per foot the number of breakpoints,
the correction (the step at each breakpoint, per segment the offset, positive = the sensor is late,
and the clock rate; their plateaus and the peak ellipse are in the alignment file), the NCC as
released / corrected / gain, the NCC peak margin and the residual RMS as released / corrected / drop;
for the Newton check, per reference, the NCC as released / corrected / gain; per IMU site (Delsys)
the same as per foot without the RMS; then the checks: the left minus right insole offset (the
two insoles are fitted on their own and need not agree), the OMC frames lost and the flags: the
quality flags of the config's quality section and any sensor file byte-identical to another take's.
A take's results on such a file that belongs to another take (it fits that take's skeleton) are
withheld: hatched empty cells, the reason under Flags, left out of the alignment file. Each column
header has a histogram of the column; each take links to its page and its correction-search page; the
notes link the config copy and the alignment file.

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
