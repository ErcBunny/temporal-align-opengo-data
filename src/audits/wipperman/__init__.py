"""Wipperman et al. (eLife 2024) L/R alignment audit.

One session per bilateral raw OpenGo export under data/Moticon_timeseries/raw. Applies the shared trained MoCo v3
encoder and calibrated heads (src/train_lr.py) unchanged, with GaitVibe-style pages and common-support L/R anchor
selection (selection_mode: simple, default) or legacy bounded adaptive refinement (selection_mode: legacy) in
audit_core.lr_refine.
Left is the reference; sampled right columns and stream-bound discrete step-event codes shift together. A correction
is a constant-shift estimate, without independent timing ground truth. Single-foot exports cannot be scored;
processed stance-normalized vGRF, gait summaries and the unrelated GaitREC cohort are not corrected.

Run as python src/run_audit.py cfg/audit_wipperman.yaml [model fit report pages]. Modules in reading order:
settings, data, signals (shared audit_core.lr_score helpers), fit, pages, report.
See doc/audit_note/dataset/wipperman.md for scope and interpretation.

Shared page construction and diagnostics use audit_core.lr_pages; shared report tables
and release projections use audit_core.lr_report. Dataset modules retain their metadata and adapters.
"""
