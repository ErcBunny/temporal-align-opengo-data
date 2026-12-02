"""The GaitVibe L/R audit: the shared learned left/right (L/R) sync score applied to GaitVibe's Stage 2 OpenGo
insole text exports (Dong, Rose & Noh 2026).

Method (the model is trained once by src/train_lr.py and is not retrained here)
--------------------------------------------------------------------------------------
An L/R alignment encoder (audit_core.lr_model: MoCo v3): a time-resolved encoder whose score for a left and a right window is the
mean per-timestep cosine of their embeddings, high only when both feet are read at the same instant. Trained
contrastively on audited public datasets (both feet moved onto the reference clock by their audit corrections: in
sync by construction; the right foot shifted by 30-200 ms as the negatives). Two heads give P(desync): Platt on the
zero-lag score and a logistic head on the sweep within +/-200 ms (zero-lag and best score, |best shift|, peak
sharpness), fitted on held-out subjects (see src/lr_train/calibrate.py). They are copied from paths.model into
paths.out/model.

GaitVibe's sessions
-------------------
One session is one Stage 2 condition's text export of one participant (P8 and P9 have no
insoles): both insoles on OpenGo's 10 ms timeline, the feet's timing from their own time stamps. data.read() gives each
session's two feet's six channels on the common 10 ms grid, trimmed to the span both have data; a session's score curve
sweeps the right foot over +/- gaitvibe.sweep_ms, or the configured short sweep when that does not fit (the mean over
its usable windows, where both feet move), P(desync) is
read from the sweep within +/- session.span_ms, and the correction proposed among as exported (0), head (both feet
started together: +start_off) and tail (both ended together: +end_off), using audit_core.lr_refine's
common-support anchor selection (selection_mode: simple, default) or legacy bounded adaptive refinement
(selection_mode: legacy): R'[i] = R[i + correction_rows].

Run as python src/run_audit.py cfg/audit_gaitvibe.yaml [stage ...]. Modules in reading order: settings (the config), data
(the sessions), fit (scores and corrections), report (report.md and the alignment file), pages (index.html, the session
pages). The dataset and the audit's scope and interpretation: the audit note doc/audit_note/dataset/gaitvibe.md.

Shared page construction and diagnostics use audit_core.lr_pages; shared report tables
and release projections use audit_core.lr_report. Dataset modules retain their metadata and adapters.
"""
