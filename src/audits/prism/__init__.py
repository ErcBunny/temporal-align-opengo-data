"""Audit the PRISM time alignment against the optical motion capture (OMC) reference, one interactive
plotly page per take plus an index of the per-take results (the audit note: doc/audit_note/dataset/prism.md).

Insole acceleration for alignment is selected by methods.insole_acc_signal: vqf_world (default,
offlineVQF 6D), mahony_world (Mahony IMU, k_P=1, k_I=0.3), or body (component filtering then norm).
World methods rotate raw acceleration before the existing component filter and norm; gravity is
retained. Reference IMUs, other sensor sites and angular-speed processing keep their existing paths.

On a page (see audit_core for the controls): the bar's curves toggle switches the sensor curves of the feet and
Xsens sites (their differences, always against the filtered OMC reference, and NCC delta too) between as released
(off) and as used for alignment (on: the smoothing of methods.match_omc), the Newton check's curves with them (off:
unfiltered, on: low-passed as its NCC compares them).

Pairs
-----
All signals are in m/s^2 (force in N/kg) on the shared 100 fps frame index. The OMC acc is derived from
imu_gt's positions the way the PRISM authors derived theirs (config section omc; it reproduces imu_gt's acc),
its glitches filtered out (see Feet below); the insole IMU and Xsens
accelerations can get a zero-phase low-pass for display (signals.imu_lowpass_hz).

- Feet, per foot: insole IMU |acc_local_raw| * g  vs  OMC/SMPL |imu_gt acc + g z|, and in rad/s insole
  |gyr_local_raw|  vs  the |angular velocity| of imu_gt ori_world (the rotation's central difference,
  low-passed like one differentiation of the OMC acc). methods.foot_channels picks the channels a foot is
  fitted on; with both, each is standardized on each side and scaled to the OMC |acc|'s standard
  deviation (foot_channels()), and the foot is a multichannel pair like an Xsens site. Every foot also
  reports each channel's own NCC. Every OMC reference (acc, |angular velocity|) is computed from frame
  steps passed through a Hampel filter (hampel_steps(): a step that is an outlier among its
  neighbours, the fit jumping within a frame or two, is replaced by their median; omc.glitch_sigmas,
  glitch_window_s): the glitches of the OMC/SMPL fit drop out. The take's page shows the feet's references
  as released or filtered with the curves toggle.
- Newton check, validation only: (F_L + F_R) in N/kg  vs  g + a_z of each OMC reference: the whole-body
  centre of mass (de Leva's 1996 segmental method on the SMPL joints, prism/smpl.py,
  differentiated like the OMC acc; only when data.smpl_dir has the male and female SMPL model files)
  and the pelvis vertex, a proxy for the centre of mass
- Xsens sites, per site in methods.xsens_sites (pelvis, knees): Xsens acc  vs  OMC/SMPL acc at the
  site, x / y / z (world frame, gravity removed)

With methods.match_omc, for breakpoints, correction, NCC and residual the sensor side (insole acc
vector, Xsens acc) first gets the smoothing the OMC acc went through (the omc filtfilt plus the
smoothing of a central difference, once per differentiation), so the two sides have the same
bandwidth and the residual stays small where aligned.

Breakpoints and correction
--------------------------
The shared ones (src/audit_core: the package docstring; settings in the config's breakpoints and correction
sections), per pair: per foot and per Xsens site, the sites searched over correction.site_rate_ppm. Only the
Newton check's force sum needs common frames: each foot's force is low-passed on its own frames first, then
interpolated; the Newton subplot draws these low-passed sums. The Newton check applies each foot's correction
to its force, so its NCC gain is an independent check of the foot corrections. NCC and residual RMS are taken
on common before/after samples, with independent empirical reporting guards and no search-radius crop.
Breakpoint search and fine correction have separate filter-edge-only estimation masks.

Figure (top to bottom)
----------------------
1. Feet, per foot: |acc| and |angular velocity| (insole, OMC, corrected insole; the gyro corrected by its
   foot's correction), then | insole - OMC | of |acc| of both feet before / after
2. Feet breakpoint search: per foot, the residual removed by a split at each frame, one curve per
   split test over its segment (lighter = later); filled dot: breakpoint, hollow: best split rejected;
   right below, on the same tint, the same search on the feet as corrected (each sensor sample against
   the reference at its corrected time, drawn at the corrected times): a breakpoint it still finds is a
   step the correction did not take up
3. Newton check: force sum, the OMC references, corrected force sum
4. Per Xsens site: x / y / z (Xsens, OMC, corrected Xsens), and | Xsens - OMC | (3-axis)
   before / after
5. Xsens breakpoint search: as 2, for the Xsens sites
6. Windowed NCC delta of the pairs as released (light) and corrected (dark; the force sum against the
   first Newton reference): NCC max within +/- ncc_delta.maxlag_s minus NCC at zero lag,
   ncc_delta.win_s windows every ncc_delta.step_s, both sides low-passed at signals.ncc_lowpass_hz first
7. Correction search (a page of its own, <take>_search.html, linked from the take's page and the
   index): a wide row per segment of each pair, each layer’s NCC minus its own maximum over the rate x
   offset grid with contours (red: the plateau tolerance), the correction and its rate

Above each pair's first subplot a line gives its correction: per segment the offset at its centre and
the rate, the NCC as released and corrected and the NCC peak margin.

Each breakpoint is a dashed line in its pair's color on the subplots of its pair (and on the NCC
delta subplot); its legend entry and a label on the pair's first subplot give the step there, the
jump of the corrected d(t) at the breakpoint, each side's line (offset at its centre, its rate) taken
there. The
stretch of time the step left without data (with doubled data for a positive step) is shaded in the
light pair color.

Index
-----
One sortable row per take (and one more per further segment): per foot the number of breakpoints,
the correction (the step at each breakpoint, per segment the offset, positive = the sensor is late,
and the clock rate; their plateaus and the peak ellipse are in the alignment file), the NCC as
released / corrected / gain (relative to as released), the NCC peak margin and the residual RMS as
released / corrected / drop;
for the Newton check, per reference, the NCC as released / corrected / gain; per Xsens site the number of
breakpoints, the correction, the NCC as released / corrected / gain and the NCC peak margin.
Each column header has a histogram of the column; each take links to its page and its
correction-search page; the notes link the config copy and the alignment file.

The default estimation window for breakpoint and correction searches is edge-only.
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
