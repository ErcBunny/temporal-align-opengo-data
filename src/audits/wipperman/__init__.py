"""Wipperman et al. (eLife 2024) L/R alignment audit.

One session per bilateral raw OpenGo export under data/Moticon_timeseries/raw. Applies the trained ImbalanSense
MoCo v3 encoder and calibrated heads unchanged, with GaitVibe-style pages and bounded adaptive candidate refinement (audit_core.lr_refine).
Left is the reference; every sampled right column shifts together, except sparse step-event codes. A correction
is a constant-shift estimate, without independent timing ground truth. Single-foot exports cannot be scored;
processed stance-normalized vGRF, gait summaries and the unrelated GaitREC cohort are not corrected.

Run python src/audit_wipperman.py cfg/audit_wipperman.yaml [model fit report pages]. Modules in reading order:
settings, data, signals (compatibility exports of audit_core.lr_score helpers), fit, pages, report.
See doc/audit_note/dataset/wipperman.md for scope and results.

Shared page construction and diagnostics use audit_core.lr_pages; shared report tables
and release projections use audit_core.lr_report. Dataset modules retain their metadata and adapters.
"""
