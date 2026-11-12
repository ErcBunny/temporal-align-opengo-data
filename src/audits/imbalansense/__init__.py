"""The ImbalanSense L/R audit: a left/right (L/R) sync score for OpenGo insole sessions (does a session's right insole
run at the same time as its left, or is it shifted?), trained on the audited public datasets, applied to ImbalanSense.

Method
------
An L/R alignment encoder (audit_core.lr_model: MoCo v3): a time-resolved encoder whose score for a left and a right window is the
mean per-timestep cosine of their embeddings, high only when both feet are read at the same instant. Trained
contrastively: per left window, the right window in sync (the positive) against the right window shifted by 30-200 ms
(the negatives).

- Positives (corpus): the audited datasets with each foot moved onto its reference clock by its audit correction
  (each dataset's published alignment file), both feet then resampled onto one 10 ms grid: in sync by construction
  (within the corrections' error). Takes with a weak or flagged correction are left out.
- Windows: only where both feet move (activity), so standing or sitting, which carry no timing, are not learned.
- Negatives: the right foot shifted by 30-200 ms, never within negatives.stride_tolerance_ms of a whole or half stride
  of the window (there the right foot would lock onto another step and look in sync).
- Session score: the right foot swept frame by frame (+/-2.2 s; the configured short sweep when the full span
  does not fit), the scores averaged over the session's usable windows. Two heads give P(desync): Platt on the zero-lag score and a logistic head on the sweep within +/-200 ms
  (zero-lag score, best score, |best shift|, peak sharpness), both fitted on held-out subjects' sessions (synced:
  shift <= 10 ms; desynced: >= 30 ms, up to 2 s).
- ImbalanSense: every recording as exported scored, its timing class from the feet's first and last samples, and a
  correction proposed among as exported, head (both feet started together) and tail (both ended together), using
  audit_core.lr_refine's bounded adaptive expansion and window-confirmed weak-peak fallback shared with GaitVibe
  and Wipperman. The initial fixed-radius choice and refinement diagnostics accompany the final correction.

Run as python src/run_audit.py cfg/audit_imbalansense.yaml [stage ...]. Modules in reading order: settings (the
config), corpus (the positive corpus), train, calibrate (the heads), data (the ImbalanSense recordings), fit (their
audit: scores and correction), report, pages. encoder, windows and score re-export the shared implementations; their
implementations live in audit_core.lr_model (the model), audit_core.lr_windows (activity, strides, negatives) and
audit_core.lr_score (a session's sweep and features).

Shared page construction and diagnostics use audit_core.lr_pages; shared report tables
and release projections use audit_core.lr_report. Dataset modules retain their metadata and adapters.
"""
