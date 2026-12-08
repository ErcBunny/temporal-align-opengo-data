"""The KEDL dataset (Wang, Basu, Durandau & Sartori 2023, Wearable Technologies 4:e11; Zenodo 10.5281/zenodo.6457662):
Subj04-Subj12 on a split-belt treadmill; the audit note: doc/audit_note/dataset/kedl.md.
Each insole on the QTM clock, fitted on its IMU against the OMC foot, starting from the authors' alignment, validated by the
Newton check and the treadmill; the Xsens suit on the QTM clock, one correction fitted on its segments' angular speed
against the OMC segments, each sensor also aligned on its own (the suit's internal timeline); as interactive pages, an
index and an alignment file.

Raw measured IMU acceleration for alignment is selected by methods.insole_acc_signal: vqf_world (default,
offlineVQF 6D), mahony_world (Mahony IMU, k_P=1, k_I=0.3), or body (component filtering then norm).
World methods rotate raw acceleration before the existing component filter and norm; gravity is
retained. The selection includes measured reference IMUs and Delsys sites. Already-world and
position-derived vectors retain their frames; angular-speed magnitudes use body components.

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
  with audit_core's breakpoint search, drift merge, identifiability gate, misfit check, cross-foot re-acceptance and correction. Implausible one-frame
  rotations and LM/MM switches receive the dropout guard. Vector deglitching uses rotation-invariant geometric medians by default.
  Physical-unit insole activity is diagnostic; finite weak-motion segments remain applied and flagged, but adjacent breakpoints are not retained.
- Xsens (fitted): one correction for the suit on every segment's |angular velocity| vs its OMC segment's rigid marker
  set at once (feet, shanks, thighs, pelvis; those covering under xsens.min_coverage of the frames left out); each
  sensor also aligned on its own, its placement minus the suit's being the suit's internal timeline misalignment.
- Newton check (validation): (F_L + F_R) / mass vs g + a_z of the OMC de Leva centre of mass and of the OMC pelvis
  markers' centre.
- Treadmill check (validation): per foot the insole's total force vs its belt's vertical force.
Both checks move each foot's force by its foot's correction; nothing is fitted.

Modules in reading order: settings, data, signals, fit, results, pages, report.

Breakpoint search, correction, rate refinement, NCC delta and candidate selection follow audit_core's
module docstring and audit_core.pipeline. Reporting and quality contracts follow
audit_core.reporting (doc/audit_note/reporting_metrics.md).
"""
