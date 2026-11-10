"""STEP2MOTION native insole timing against BVH motion capture.

Reading order: settings, data, signals, fit, results, pages, report. The run module
(src/audits/step2motion/run.py, dispatched by src/run_audit.py) only runs these dataset
adapters on audit_core's existing algorithms and page components.
Each foot jointly fits acceleration and angular-speed magnitudes; pressure, total
force and CoP follow that foot's map. The acceleration reference is the configured
ToeBase + R @ omc.foot_offset_m (default (-0.035, 0, -0.035) m), using the shared
Leg/Foot/ToeBase frame: x forward, y = unit((Leg - Foot) cross x), z = x cross y.
Reference angular speed still uses Foot world rotations directly from BVH forward
kinematics. Native timestamps, missing observations, the precise JSON/header origin
and BVH frame rate are retained. Before means that nominal placement, not the
authors' duration-matched and resampled training tensors. Dancing is outside scope.

Insole acceleration uses the existing methods.insole_acc_signal (default offlineVQF
world frame, component filtering, then norm, with gravity retained). BVH references
are differentiated on their own frames; sensor matching uses that native frame step.
Two feet are the only fitted pairs. Newton applies their maps to independent force
signals and compares the sum with Hips g+a_y on identical native BVH frames. Hips is
a CoM proxy; force scaling is display-only, with no measured mass or force fitting.

The index uses indexpage.index_columns/index_cells. Take and search pages use
Panels, view_lines, corrected_views, breakpoint_panels, ncc_delta_curves, search_rows
and pageshell.write_pages. As in the other OMC audits, the curve toggle switches
both the sensor processing and the raw/robust reference derivatives. Reference
curves stay on native BVH frames. Shared correction settings and quality rules are unchanged.

NCC delta uses bounded internal interpolation (ncc_delta.max_gap_s), with filtering
inside supported runs. Larger gaps leave NaN windows and gray shading; curve
style remains shared. This plot-only policy does not change fitting or metrics.

Reporting: audit_core.reporting, contract version 1. Paired scores use identical
samples, empirical reporting.edge_guard_s at recording ends, no extra internal-gap widening or search-radius crop.
Each channel records support, retaining input-reader joint observation constraints. Quality flags keep their
original per-candidate decision metrics. Merge/misfit compares candidates on intersected decision support
with at least min_common_s of samples; insufficient or undefined comparisons retain the current model.
selection_comparisons within decision_metrics records the samples, scores and decision. Reporting guards
do not enter model selection; signal preprocessing is unchanged.
"""
