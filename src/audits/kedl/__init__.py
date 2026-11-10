"""The KEDL dataset (Wang, Basu, Durandau & Sartori 2023, Wearable Technologies 4:e11; Zenodo 10.5281/zenodo.6457662):
9 subjects (Subj04-Subj12) x 13 trials on a split-belt treadmill; the audit note: doc/audit_note/dataset/kedl.md.
Each insole on the QTM clock, fitted on its IMU against the OMC foot, starting from the authors' alignment, validated by the
Newton check and the treadmill; the Xsens suit on the QTM clock, one correction fitted on its segments' angular speed
against the OMC segments, each sensor also aligned on its own (the suit's internal timeline); as interactive pages, an
index and an alignment file.

Insole acceleration for alignment is selected by methods.insole_acc_signal: vqf_world (default,
offlineVQF 6D), mahony_world (Mahony IMU, k_P=1, k_I=0.3), or body (component filtering then norm).
World methods rotate raw acceleration before the existing component filter and norm; gravity is
retained. Reference IMUs, other sensor sites and angular-speed processing keep their existing paths.

Data
----
Processed_data/Subj<nn>/ (the .qtm and .mvn in Raw_data are proprietary): Insole/<trial>.txt (the insoles' per-sample
stream, each foot with its own ms time stamps; Subj05's only in Raw_data/Subj05/Insole), Qualisys/<trial>.mat (QTM's
export: the labelled markers, y up, 128 Hz; per belt its force at 2048 Hz), Xsens/<trial>.mvnx (MVN's export: the
sensors' orientations, 240 Hz), Subj<nn>_<trial>.mat (BioMechPro's Datastr: the authors' DeltaT and the subject's
mass, shoe size, height and sex).

Time
----
The QTM clock, frame / 128. Each insole on an even 100 Hz grid of its own clock (data.read_insole()), placed by the
authors: frame i at i / 100 - DeltaT.Force (both feet; "before"); the Xsens frame k at k / 240 - DeltaT.Motion. Each
correction (per segment an offset and a rate) is a correction of that placement. MVC, which the authors did not
synchronize, starts at its subject's median DeltaT and a coarse lag search (main()'s second pass).
That coarse NCC compares only joint-valid sensor frames with trusted OMC frames at each lag;
each lag needs at least 50% of the joint-valid sensor frames. Each channel retains its own
valid-frame standardization; missing sensor samples contribute neither observations nor energy.

Pairs and checks
----------------
- Feet (fitted), per foot: the insole |acc| * g and |angular velocity| vs the OMC foot. Select the observed, conditioned
  LM/1MT/5MT plane, then MM/1MT/5MT; otherwise the pose is unavailable. Project CAL onto it;
  origin M is the 1MT/5MT midpoint,
  x = unit(M-CAL_proj), z dorsal (up in natural stance), y = z cross x. Acceleration uses
  P = M + R @ omc.foot_offset_m (metres), alongside this frame's |angular velocity|,
  with audit_core's breakpoint search, drift merge, misfit check and correction. Implausible one-frame
  rotations and LM/MM switches receive the dropout guard. Foot-only deglitching uses geometric medians;
  rate eligibility additionally requires physical-unit insole activity before reference-based scaling.
- Xsens (fitted): one correction for the suit on every segment's |angular velocity| vs its OMC segment's rigid marker
  set at once (feet, shanks, thighs, pelvis; those covering under xsens.min_coverage of the frames left out); each
  sensor also aligned on its own, its placement minus the suit's being the suit's internal timeline misalignment.
- Newton check (validation): (F_L + F_R) / mass vs g + a_z of the OMC de Leva centre of mass and of the OMC pelvis
  markers' centre.
- Treadmill check (validation): per foot the insole's total force vs its belt's vertical force.
Both checks move each foot's force by its foot's correction; nothing is fitted.

Modules in reading order: settings, data, signals, fit, results, pages, report.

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
