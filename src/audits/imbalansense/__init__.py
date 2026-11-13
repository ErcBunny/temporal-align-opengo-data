"""The ImbalanSense L/R audit: the shared learned left/right (L/R) sync score applied to ImbalanSense recordings
(does a session's right insole run at the same time as its left, or is it shifted?). The model is trained once by
the standalone trainer (src/train_lr.py, cfg/train_lr.yaml) on the selected audited public datasets; this audit only
applies it.

Method
------
An L/R alignment encoder (audit_core.lr_model: MoCo v3): a time-resolved encoder whose score for a left and a right
window is the mean per-timestep cosine of their embeddings, high only when both feet are read at the same instant.
The trainer fits it contrastively: per left window, the right window in sync (the positive) against the right window
shifted by 30-200 ms (the negatives); two heads then give P(desync): Platt on the zero-lag score and a logistic head
on the sweep within +/-session.span_ms.

- Session score: the right foot swept frame by frame (+/-imbalansense.sweep_ms; the configured short sweep when the
  full span does not fit), the scores averaged over the session's usable windows, where both feet move.
- ImbalanSense: every recording as exported scored, its timing class from the feet's first and last samples, and a
  correction proposed among as exported, head (both feet started together) and tail (both ended together), using
  audit_core.lr_refine's bounded adaptive expansion and window-confirmed weak-peak fallback shared with GaitVibe
  and Wipperman. The initial fixed-radius choice and refinement diagnostics accompany the final correction.

Run as python src/run_audit.py cfg/audit_imbalansense.yaml [stage ...]. Modules in reading order: settings (the
config), data (the ImbalanSense recordings), fit (the model copy, scores and correction), report, pages. encoder,
windows and score re-export the shared implementations; their implementations live in audit_core.lr_model (the
model), audit_core.lr_windows (activity, strides, negatives) and audit_core.lr_score (a session's sweep and features).

Shared page construction and diagnostics use audit_core.lr_pages; shared report tables
and release projections use audit_core.lr_report. Dataset modules retain their metadata and adapters.
"""
