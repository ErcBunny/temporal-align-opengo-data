"""Audit the WearGait-PD time alignment of the Moticon insoles against the Xsens IMUs on the feet, with the
Xsens recording as the reference clock: checks of the Xsens itself, breakpoints and correction per foot, the
walkway on the Xsens clock, quality flags per take and foot, validated by
the ProtoKinetics walkway and the Newton check; one interactive plotly page per take, an index of the per-take
results and an alignment file (the audit note: doc/audit_note/dataset/wgpd.md).

Insole acceleration for alignment is selected by methods.insole_acc_signal: vqf_world (default,
offlineVQF 6D), mahony_world (Mahony IMU, k_P=1, k_I=0.3), or body (component filtering then norm).
World methods rotate raw acceleration before the existing component filter and norm; gravity is
retained. Reference IMUs, other sensor sites and angular-speed processing keep their existing paths.

On a page (see src/audit_core for the controls): the bar's curves toggle switches the IMU curves of both sides
(their differences too) between as released (off) and low-passed as used for alignment (on), the checks'
curves with them (off: unfiltered, on: low-passed as their NCC compares them).

Data
----
One CSV per take (subject, task): Version 1 (CONTROL / PD PARTICIPANTS and the real-world context tasks)
and Version 2. Version 2 session 1 files that are byte-identical to the Version 1 file of the same subject
and task (all of them in the release) are not audited again; session 2 takes are <ID>s2. Every stream of a
take is on one 100 Hz grid, the walkway's frames (Time = frame * 10 ms from 0, checked): t = frame / 100.
The Xsens are started by the walkway's TTL. The insole rows are its samples placed on that grid by the
authors: NaN rows before / after the insole recording and for dropped samples, left out of every fit and
metric. A few takes keep the insole acc / gyro in Moticon's g / deg/s instead of m/s^2 / rad/s (median
|acc| ~1): converted and flagged. The body weight comes from the Version 1 demographic tables (a Version 2
subject without one: the force sum scaled by its median over g instead).

The reference clock is the Xsens recording's: it covers every take, while the walkway sees only the steps on
the mat (overground tasks about a third of the frames, FreeWalk 4%, Balance standing still).

This audit only finds the takes that are plainly wrong; it does no further analysis.

Xsens checks (the Xsens alone)
------------------------------
- Range errors: samples beyond the MTw's measuring range (xsens.max_*: data errors) of the DorsalFoot acc /
  gyro and the LowerBack FreeAcc_U are left out with xsens.error_margin_s either side (shaded gray).
- Continuity (xsens_continuity()): per site and frame the rotation between consecutive Roll / Pitch / Yaw
  against its own increment OriInc; a splice (samples lost, the stream joined up) is a frame where several sites
  jump at once. Also the holes (every site NaN inside the recording).
- Shank sync: per leg the two IMUs on its shank (LatShank, Ankle), one rigid segment, the lag of their |w|
  against its dataset baseline. It sees one IMU off, not the whole recording moving together: the common-mode
  check and the walkway do (below).

Pairs
-----
No sensor series is resampled: both streams are on the same grid; the Xsens reference is read at the
corrected times by a cubic spline.

- Feet, per foot (the alignment product): the insole IMU (under the midfoot) against the Xsens DorsalFoot
  IMU (on the dorsum of the midfoot): |acc| (both m/s^2 with gravity) and |angular velocity| (rad/s, the same
  for any point of the rigid foot and any mounting). Both sides' vectors get the same zero-phase low-pass
  (methods.fit_lowpass_hz) before the magnitude. methods.foot_channels picks the channels a foot is fitted
  on (sigproc.foot_channels()); every foot also reports each channel's own NCC. The acc and gyro of an insole are
  one IMU, one clock: the correction is the insole's.
- Walkway check, per foot, validation only: the insole total force (N) against the walkway's foot pressure
  (a.u.), per pass over the mat from the foot's first contact to its last (on_mat(); off the mat the walkway
  reads 0 whatever the foot does), as released and with the foot's correction applied (zero lag).
- The walkway on the Xsens clock (walkway_fit()): one device, so one offset and rate per take, both feet's
  walkway pressures on their passes against the corrected forces (the shift searched within a fraction of the
  take's stride period, stride_period(): under half a stride), its NCC peak margin and its offset pass by pass; also against
  the forces as released. A check, not a correction: the TTL that starts the Xsens keeps the two within 1-2 frames.
- Newton check, validation only: (F_L + F_R) / body weight (N/kg) against g + the LowerBack (L4/L5) Xsens
  FreeAcc_U (earth frame, gravity removed by the Xsens filter), a centre-of-mass proxy, low-passed.

Status and flags (decide_status())
---------------------------------
Every fitted correction is applied. A foot with a quality flag (low NCC, small margin, rate at grid end, offset
at grid end, rate grid unresolved or rate refinement undefined) is flagged: another lag, typically a stride off,
fits almost as well, the fit runs into its grid, or rate refinement lacks sufficient or defined support.
The two insoles are independent clocks, so a step or a large offset both feet share (common_mode()) has a shared
cause, both insoles or the Xsens / walkway clock; the walkway tells which (attribute()), and only an Xsens
that moved is flagged. The other flags: a walkway check whose NCC drops markedly after the correction, an Xsens
splice, a shank pair out of sync. Two takes reviewed by hand (WPD015/FreeWalk, WPD017s2/SelfPace) carry
'Xsens possibly faulty': the insole force follows the walkway while the IMU fit needs a large offset or step, so
the Xsens reference itself is suspect; the fitted correction is still applied.

Breakpoints and correction
--------------------------
The shared ones (src/audit_core, as in the PRISM / HUMAPS audits): per foot a binary segmentation of the per-frame
squared residual (over the channels) into segments, each candidate side choosing its lag by maximum NCC
and each split checked against the minimum feasible constant-lag SSE on common samples; then per segment an offset and a clock rate maximizing
its NCC, coarse to fine; see cfg/audit_wgpd.yaml. The NCC and residual RMS use independent
empirical reporting guards, on identical valid insole/reference samples in both placements. The checks
apply each foot's correction to its force (low-passed first) and fit nothing.

Figure (top to bottom)
----------------------
1. Feet, per foot: |acc| and |angular velocity| (insole, Xsens, corrected insole), then | insole - Xsens |
   of |acc| of both feet as released (light) and corrected (dark)
2. Feet breakpoint search and, right below on the same tint, the same search on the feet as corrected
3. Walkway check: per foot the force, the walkway pressure scaled to it and the corrected force; its note the
   walkway on the Xsens clock
4. Newton check: force sum, g + L4/L5 a_z, corrected force sum (NCC low-passed and in the gait band)
The Xsens holes are shaded gray and its splices dotted on every time axis.
5. Windowed NCC delta of the feet and the force sum as released (light) and corrected (dark)
6. Correction search (a page of its own, <task>_search.html): a wide row per segment of each foot, then one for
   the walkway on the Xsens clock
A dot marks each end of the sensor, Xsens and corrected curves: the Xsens start at the walkway's first
frame, the insole's ends are where its recording starts and stops.

Index and alignment file
------------------------
One sortable group of rows per take, one row per segment: per foot the breakpoints and steps, offsets and
rates, NCC before / after / gain, NCC peak margin, RMS before / after / drop; the walkway on the Xsens clock,
the same columns; the Newton check's NCC before / after / gain; the flags. Quality flags are advisory: every
corrected foot stays in the column histograms. The takes not audited are listed with their reason. The
alignment file (wgpd_alignment.json) has all it takes to build the corrected data (ALIGNMENT_MODEL), per take its
status and per foot the correction with its plateaus and the metrics, and the checks. A take page with quality
flags has a banner explaining that the correction is still applied.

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
