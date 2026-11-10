"""The Grouvel et al. 2023 dataset (human gait and other movements; Yareta DOI
10.26037/yareta:xkxgaw6ewjdhfntdhtj7upepxy) from its raw files: per session its clocks by content (fit.py) as one
interactive plotly page, an index of the sessions and an alignment file (hgom_alignment.json: all it takes to put
every stream on the QTM clock).

Insole acceleration for alignment is selected by methods.insole_acc_signal: vqf_world (default,
offlineVQF 6D), mahony_world (Mahony IMU, k_P=1, k_I=0.3), or body (component filtering then norm).
World methods rotate raw acceleration before the existing component filter and norm; gravity is
retained. Reference IMUs, other sensor sites and angular-speed processing keep their existing paths.

Data
----
Per session PXX_S01, from RAW_DATA only:
- the session's insole recording (*_Sensor_insoles.go, Moticon's HDF5): per foot its start_time (Unix ms) and per
  sample a time stamp (ms from it), which advances ~10.01 ms per sample, unevenly: it is the insole's clock, and
  each sample is placed at its own time stamp;
- the 8 Physilog 6S (*_<site>_Inertial_sensor.BIN, GaitUp's format, decoded in data.py): its header's start
  (local, to the second) plus its 512 Hz tick counter, and in a slave's file the radio sync records with the
  network's master (their Excel's Method[Master]: LT in P01-P04, RT from P05);
- the QTM recordings (*.c3d, 100 Hz): the rod impacts (the rod's markers) and the trials (the body's markers, each
  Physilog on a 4-marker cluster, and the force plates); QTM's start (TIMECAPTURESTART, local, to the ms) is that of
  the recording before it was cropped, and where a cropped trial's frames begin is not recorded.
A stream's clipped samples (an axis at its extreme of the recording) and smoothing.clip_margin_s either side are left
out of every NCC (data.compared()).

Clocks (fit.py)
---------------
- The Physilogs on the master's clock: per slave a line (master time = a + b own time) through its sync records.
- Each insole on the master's clock, against its foot Physilog (LF, RF) over the whole recording, with the shared
  method (audit_core's breakpoint search, drift merge, misfit check and correction): the insole's samples on an even
  100 Hz grid of its .go clock (each frame the sample nearest it, within half a frame), the Physilog placed by the
  absolute times (the master's header start, the insole's start_time), then the NCC maximum of the whole
  recordings, then per segment an offset and a rate.
- The master on the QTM clock (the time base), one line per session (offset and rate): the anchors are the
  recordings whose QTM start is known (uncropped): the rod impacts (the rod's markers vs the master) and the
  uncropped trials (each cluster vs its Physilog), each recording's NCC curve over the lags; the line of the largest
  summed NCC. Sessions in qtm.skip_sessions have none.
- Each cropped trial's crop start: its frames placed by the line at every whole-frame start, its clusters vs their
  Physilogs; found where the peak is clear and every cluster agrees, else the most likely (a periodic movement is
  alike a cycle later).
- The jumps (the Synchronization recordings within a session: vertical jumps, the body's markers without the
  Physilogs' clusters): the plates' vertical force vs the insoles' force sum, placed by the line; an uncropped one
  checks the line (not in the fit), a cropped one gets its crop start.

Both sides of every comparison are low-passed alike (the smoothing section; signals.smoothing_text()).
The trials' displayed OMC foot frame is HEE/AJC/TOE: origin TOE, x = unit(TOE-AJC),
y = unit(x cross (HEE-AJC)), z = x cross y dorsal (up in natural stance).
Its acceleration point is TOE + R @ omc.foot_offset_m (metres); |angular velocity|
uses the same frame. Normal polarity is continuous in time; a median normalized FMH vote per observed block
resolves its absolute sign only (missing/ambiguous guides abstain). Conditioned triangles and bounded
frame steps protect the derivatives. Foot deglitching uses rotation-equivariant geometric
medians. Plate assignment retains HEE/TOE/FMH. Insole clocks use Physilog.

Session pages
-------------
<subject>/<session>.html (P02/S01.html), on the QTM clock (on the master clock without a QTM line; see
src/audit_core for the controls; the curves toggle: as recorded or as the alignment uses them), the QTM recordings
as bands: the slaves' sync records against their lines; the QTM line and its anchors; the rod impacts; per foot the
foot Physilog, the insole by the absolute times and as corrected, and the OMC foot of each trial (|acc| and
|angular velocity|, min / max per display.bin_s); the insoles' total force with the plates; the Newton check (the
insoles' force sum, each foot by its correction, against the |acc| of newton.site's Physilog); the breakpoint search
and its check; <session>_search.html: the correction search.

Index
-----
One sortable row per session (its page linked; a row per trial): the Physilog sync (master, slaves, fewest records,
largest residual RMS, the slaves' rates), the QTM line (offset, rate, anchors, residual, crop starts found), per
trial its clusters vs their Physilogs (NCC before / after, margin, RMS before / after), per foot the columns of the
other audits (breakpoints, steps, offset and rate per segment, NCC before / after, margin, RMS before / after) and
the Newton check's NCC.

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

Reporting: audit_core.reporting, contract version 1. Paired scores use identical
samples, empirical reporting.edge_guard_s at recording ends, no extra internal-gap widening or search-radius crop.
Each channel records support, retaining input-reader joint observation constraints. Quality flags keep their
original per-candidate decision metrics. Merge/misfit compares candidates on intersected decision support
with at least min_common_s of samples; insufficient or undefined comparisons retain the current model.
selection_comparisons within decision_metrics records the samples, scores and decision. Reporting guards
do not enter model selection; signal preprocessing is unchanged.
"""
