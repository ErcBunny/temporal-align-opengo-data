"""The KEDL dataset (Wang, Basu, Durandau & Sartori 2023, Wearable Technologies 4:e11; Zenodo 10.5281/zenodo.6457662):
9 subjects (Subj04-Subj12) x 13 trials on a split-belt treadmill; the audit note: doc/audit_note/dataset/kedl.md.
Each insole on the QTM clock, fitted on its IMU against the OMC foot, starting from the authors' alignment, validated by the
Newton check and the treadmill; the Xsens suit on the QTM clock, one correction fitted on its segments' angular speed
against the OMC segments, each sensor also aligned on its own (the suit's internal timeline); as interactive pages, an
index and an alignment file.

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

Pairs and checks
----------------
- Feet (fitted), per foot: the insole |acc| * g and |angular velocity| vs the OMC foot (CAL, 1MT, 5MT: |a + g| of a
  point on the sole at omc.sole_point of the shoe length from the heel marker, the foot frame's |angular velocity|),
  with audit_core's breakpoint search, drift merge, misfit check and correction.
- Xsens (fitted): one correction for the suit on every segment's |angular velocity| vs its OMC segment's rigid marker
  set at once (feet, shanks, thighs, pelvis; those covering under xsens.min_coverage of the frames left out); each
  sensor also aligned on its own, its placement minus the suit's being the suit's internal timeline misalignment.
- Newton check (validation): (F_L + F_R) / mass vs g + a_z of the OMC de Leva centre of mass and of the OMC pelvis
  markers' centre.
- Treadmill check (validation): per foot the insole's total force vs its belt's vertical force.
Both checks move each foot's force by its foot's correction; nothing is fitted.

Modules in reading order: settings, data, signals, fit, pages, report.
"""
