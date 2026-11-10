"""The outputs over all KEDL takes: the index (notes and table), the alignment file and the summary printed at the
end."""

import html

import numpy as np

from audit_core import reporting, alignfile, figures, indexnotes, indexpage
from audit_core.fitting import breakpoint_steps

from . import settings as S
from .settings import FEET, NEWTON_DESCRIPTIONS, NEWTON_REFS, XSENS_SEGMENTS

ALIGNMENT_FILE = 'kedl_alignment.json'
TITLE = 'KEDL (Wang 2023) alignment audit'
FOOT_COLUMNS = (indexpage.CORRECTION_COLUMNS + indexpage.NCC_COLUMNS + indexpage.MARGIN_COLUMNS
                + indexpage.RMS_COLUMNS)
TREADMILL_COLUMNS = [f'{s} {c}' for s in ('L', 'R') for c in indexpage.NCC_COLUMNS]
SEGMENT_NAMES = [label[0].upper() + label[1:] for label, *_ in XSENS_SEGMENTS]
XSENS_HEADING = f'Xsens Ang Vel ({len(XSENS_SEGMENTS)} segments)'
XSENS_NCC_HEADING = 'Xsens sensors: NCC after (suit’s correction)'
XSENS_TIMELINE_HEADING = 'Xsens timeline: own fit vs suit (ms)'
TIMELINE_COLUMNS = SEGMENT_NAMES + ['Spread', 'Start']


def columns():
    """The index's column groups: the shared take, feet and Newton groups, the treadmill check, then the Xsens suit
    (one correction), each sensor's NCC under it, and the suit's internal timeline (each sensor aligned on its own)."""
    return indexpage.index_columns() + [('Treadmill (validation)', TREADMILL_COLUMNS), (XSENS_HEADING, FOOT_COLUMNS),
                                        (XSENS_NCC_HEADING, SEGMENT_NAMES), (XSENS_TIMELINE_HEADING, TIMELINE_COLUMNS)]


def segment_text(label, s, x):
    """An Xsens sensor's own correction (aligned on its own) for its cells' note."""
    rates = ', '.join(f'{r:.0f}' if np.isfinite(r) else '–' for r in s['rates'])
    offsets = ', '.join(f'{d:.1f}' for d in s['offsets'])
    return (f'Xsens {label} aligned on its own (|ω| vs its OMC segment): offset {offsets} ms at the fitted '
            f'excitation centre, rate {rates} ppm, '
            f'{len(s["breakpoints"])} breakpoints; NCC {s["ncc"][0]:.3f} → {s["ncc"][1]:.3f}, margin {s["margin"]:.2f}'
            + (f'; {100 * x["lost"][label]:.1f}% frames dropped' if x['lost'].get(label) else ''))


def tip(content, text):
    """A cell's ``content`` with a note shown while the cursor is on it (the index's data-tip tooltip), marked by a
    dotted underline."""
    return (f'<span data-tip="{html.escape(text, quote=True)}" style="cursor:help;border-bottom:1px dotted">'
            f'{content}</span>')


def inactive_text(what='the OMC foot moves', unit='m/s²'):
    physical = (f' For insoles, the physical motion must also exceed {S.MIN_ACC_MOTION:g} m/s² in acc or '
                f'{S.MIN_GYRO_MOTION:g} rad/s in gyro for the required common duration.'
                if what == 'the OMC foot moves' else '')
    return (f'Inactive segment: too few common samples, undefined NCC (fit_status), or {what} on common samples '
            f'for less than {S.MIN_ACTIVE_S:g} s (moving: shifting its reference by '
            f'{S.CP_MIN_SHIFT_MS:g} ms changes it by more than {S.MIN_EXCITATION:g} {unit}, RMS over '
            f'{S.ACTIVITY_WINDOW_S:g} s), too little to fit a clock rate (e.g. squats: the feet stay put). No rate; '
            'the offset (*) keeps the breakpoint search’s constant shift.' + physical)


def correction_cells(s, inactive):
    """A fitted pair's alignment cells (FOOT_COLUMNS): breakpoints, steps, per segment offset and rate (an inactive
    segment's with the note ``inactive``), NCC, margin, RMS."""
    ncc = indexpage.ncc_cells
    (n0, n1), (r0, r1) = s['ncc'], s['rms']
    return [str(len(s['breakpoints'])), [''] + [f'{x:.1f}' for x in breakpoint_steps(s)],
            indexpage.offset_cells(s, inactive),
            [f'{r:.0f}' if np.isfinite(r) else tip('—', inactive) for r in s['rates']],
            *ncc(n0, n1, metric=s.get('reporting', {}).get('pair')), f'{s["margin"]:.2f}', *indexpage.rms_cells(r0, r1)]


NOT_FITTED = ('Not fitted: CAL, 1MT, 5MT and at least one usable ankle marker (LM, otherwise MM) are required. '
              'Insufficient reliable OMC support also leaves the foot without a correction; '
              'the treadmill check needs the foot’s correction too.')


def take_cells(name, trial, summary):
    """A take's index cells, in the order of columns() (a list: one value per segment), and which are hatched (a foot
    not fitted, its treadmill check too). Special cells carry a note (tip())."""
    ncc = indexpage.ncc_cells
    if summary['start']:
        shifts = ', '.join(f'{k[0]} {1000 * v["shift_s"]:.0f} ms' for k, v in summary['start'].items() if k in FEET)
        xs = summary['start'].get(S.XSENS)
        trial = tip(f'{trial} (start: {shifts})',
                    'Not synchronized by the authors (no DeltaT): each foot started at the subject’s median '
                    'DeltaT.Force over its 13 synchronized trials, then moved by the NCC maximum of the whole '
                    f'recording (insole IMU vs OMC foot, within ±{S.COARSE_SEARCH_S:g} s): {shifts} (positive: the '
                    'insole later). '
                    + (f'The Xsens suit likewise from the median DeltaT.Motion: {1000 * xs["shift_s"]:.0f} ms (NCC '
                       f'{xs["ncc"]:.2f}). ' if xs else '') + 'That is its “before”.')
    cells, na = [None, trial], [False, False]
    for foot in FEET:
        s = summary[foot]
        if s is None:
            cells += [tip('—', NOT_FITTED)] * len(FOOT_COLUMNS)
            na += [True] * len(FOOT_COLUMNS)
            continue
        cells += correction_cells(s, inactive_text())
        na += [False] * len(FOOT_COLUMNS)
    for ref in NEWTON_REFS:
        v = summary['Newton'].get(ref)
        cells += ncc(*v, metric=reporting.find(summary['reporting'], name=ref, path='newton')) if v else [tip('—', f'No {figures.NEWTON_LABELS[ref]} reference: its OMC markers are not '
                                                 'all in this take.')] * 3
        na += [not v] * 3
    for foot in FEET:
        cells += (ncc(*summary['Treadmill'][foot], metric=reporting.find(summary['reporting'], name=foot, path='treadmill')) if summary[foot] is not None else [tip('—', NOT_FITTED)] * 3)
        na += [summary[foot] is None] * 3
    x = summary['Xsens']
    suit, tl = x and x['suit'], x and x['timeline']
    missing = ('Not fitted: its OMC markers are missing in this take, its sensor drops most frames, or too little is '
               'left with both its data and its markers.')
    if not suit:
        cells += [tip('—', 'No Xsens suit fitted in this take.')] * len(FOOT_COLUMNS)
        na += [True] * len(FOOT_COLUMNS)
    else:
        cells += correction_cells(suit, inactive_text('its OMC segments move', 'rad/s'))
        na += [False] * len(FOOT_COLUMNS)
    seg = x['segments'] if x else {}
    own = lambda label: segment_text(label, seg[label], x) if label in seg else missing
    for label, *_ in XSENS_SEGMENTS:
        if suit and label in suit['channel_ncc']:
            cells.append(tip(f'{suit["channel_ncc"][label][1]:.3f}',
                             f'Xsens {label} |ω| under the suit’s correction: NCC '
                             '{:.3f} → {:.3f}. '.format(*suit['channel_ncc'][label]) + own(label)))
        elif suit and label in suit['excluded']:
            cells.append(tip('†', f'Not in the suit’s fit: its sensor data and OMC markers cover only '
                                  f'{100 * suit["excluded"][label]:.0f}% of the Xsens frames (below '
                                  f'{100 * S.XSENS_MIN_COVERAGE:.0f}%). ' + own(label)))
        else:
            cells.append(tip('—', missing))
        na.append(not (suit and label in suit['channel_ncc']))
    reach = float(np.abs(S.CORR_OFFSETS_MS.values).max())
    for label, *_ in XSENS_SEGMENTS:
        d = tl['deviation_ms'].get(label) if tl else None
        if d is None:
            cells.append(tip('—', missing))
        elif label in tl['slipped']:
            cells.append(tip(f'{d:.1f}‡', f'A cycle slip: aligned on its own, this sensor lies beyond the correction’s '
                                          f'offset range (±{reach:g} ms) from the suit; its own NCC is as good a step '
                                          'away (its |ω| repeats every step). Not in Spread. ' + own(label)))
        else:
            cells.append(tip(f'{d:.1f}', own(label)))
        na.append(d is None)
    cells += [f'{tl["spread_ms"]:.1f}' if tl and tl['spread_ms'] is not None else '—',
              f'{tl["start_ms"]:.1f}' if tl and tl['start_ms'] is not None else '—']
    na += [not (tl and tl['spread_ms'] is not None), not (tl and tl['start_ms'] is not None)]
    n = max(len(c) for c in cells if isinstance(c, list))
    cells[0] = ([f'<a href="{name}.html">{name}</a> <a class="aux" href="{name}_search.html">search</a>']
                + [f'<span class="seg">↳ segment {k + 1}</span>' for k in range(1, n)])
    return cells, na


def index_notes(n_takes, skipped, out_dir, alignment):
    m = indexnotes.m
    feet = ' / '.join(indexpage.group_heading(f) for f in FEET)
    newton = ' / '.join(indexpage.newton_heading(r) for r in NEWTON_REFS)
    sections = [
        indexnotes.section('Column groups', f'{feet} · {newton} (validation) · Treadmill (validation)', [
            '<b>Time base</b>: the QTM clock, frame / 128 from its first frame. The markers and the split-belt '
            'treadmill (2048 Hz, the same analog board) are on it by hardware. Each insole is placed by the authors '
            '(BioMechPro S12_Sychronize, DeltaT.Force: one shift for both feet, fitted on the vertical force vs the '
            'belts): a sample at its own time stamp t (ms from that foot’s first sample) at QTM time t / 1000 − '
            'DeltaT.Force. That is “before”; each foot is then corrected on its own.',
            '<b>MVC</b> (not synchronized by the authors: no DeltaT): each foot starts at its subject’s median '
            'DeltaT.Force over the 13 synchronized trials, then moves to the NCC maximum of the whole recording '
            f'(insole IMU vs OMC foot) within ±{S.COARSE_SEARCH_S:g} s (the shift in the Trial cell, per foot; '
            'positive: the insole later). That is its “before”; the correction follows as for the others. Its mass, '
            'shoe size, height and sex are the subject’s (its other trials’ Datastr).',
            'MVC coarse NCC uses only frames valid in every participating sensor channel and trusted OMC '
            'observations at each shift. Each shift needs at least half of the joint-valid sensor frames; '
            'each channel retains its own valid-frame standardization. Cubic references use native valid runs; '
            'released and corrected queries require continuous native support, never nearest-frame filling.',
            f'<b>{feet}</b>: insole IMU {m("|<i>a</i>|·<i>g</i>")} vs the OMC foot '
            f'{m("|<i>a</i> + <i>g</i>|")} at M + R @ {S.FOOT_OFFSET_M} m. Use the LM/1MT/5MT '
            'plane where observed and well conditioned, then MM/1MT/5MT; otherwise the pose is unavailable. '
            'Project CAL onto the selected plane. M is the 1MT/5MT '
            'midpoint; x points CAL_proj → M, z is the dorsal normal (up in natural stance), y = z × x. '
            'The offset is fixed in this right-handed frame, as in WHIP, STEP2MOTION and HUMAPS.'
            f' Triangle sine and absolute dorsal-guide cosine must be ≥ {S.FOOT_MIN_TRIANGLE_SINE:g}; one-frame steps above '
            f'{S.FOOT_MAX_ANGULAR_SPEED:g} rad/s and LM/MM switches are guarded. '
            'Foot deglitching uses rotation-equivariant geometric medians. '
            f'Rate fitting also requires insole motion in physical units (acc change ≥ {S.MIN_ACC_MOTION:g} m/s² '
            f'or gyro change ≥ {S.MIN_GYRO_MOTION:g} rad/s over the configured shift), before reference scaling.'
            + indexpage.foot_channels_html('OMC')
            + f' The insole side {figures.smoothed_like_omc()}; its clipped acc (±16 g) and '
            f'{S.CLIP_MARGIN_S:g} s either side left out. A foot without its OMC markers is not fitted (hatched).',
            f'<b>{newton}</b>: Newton’s second law at the centre of mass, '
            f'{m("(<i>F</i><sub>L</sub> + <i>F</i><sub>R</sub>) / <i>m</i>")} (N/kg) vs '
            f'{m("<i>g</i> + <i>a<sub>z</sub></i>")} of each reference ('
            + '; '.join(f'<i>{figures.NEWTON_LABELS[r]}</i>: {NEWTON_DESCRIPTIONS[r]}' for r in NEWTON_REFS)
            + f'); both {S.NCC_LP_HZ:g} Hz low-passed. Each foot’s force moved '
            'by its foot’s correction, nothing fitted: an independent check of the corrections.',
            f'<b>Treadmill</b>: per foot, the insole’s total force vs its belt’s vertical force (QTM’s '
            f"Force-plate Left / Right), both {S.NCC_LP_HZ:g} Hz low-passed, on the QTM frames; the force moved by its "
            'foot’s IMU correction, nothing fitted. The belts are on the QTM clock by hardware; the insole force and '
            'IMU come from one device but need not share its timing (doc/audit_note/dataset/kedl.md).',
            'Both checks: NCC over the QTM frames where the force is defined both before and after and the reference '
            f'is trusted (none of its markers or belt samples missing nearby), with empirical {S.REPORT_EDGE_S:g} s recording-edge protection at either '
            'end.']),
        indexnotes.section(f'{XSENS_HEADING} · {XSENS_NCC_HEADING} · {XSENS_TIMELINE_HEADING}', 'the Xsens suit '
                           'on the QTM clock, one correction for every sensor; each sensor also aligned on its own', [
            '<b>Start</b>: the authors’ placement, Xsens frame k at QTM time k / 240 − DeltaT.Motion (BioMechPro '
            'S12_Sychronize: MVN joint angles vs OpenSim IK, one shift); MVC: the subject’s median DeltaT.Motion, then '
            f'the suit’s NCC maximum over the whole recording within ±{S.COARSE_SEARCH_S:g} s.',
            f'<b>{XSENS_HEADING}</b>: the suit (one clock: the sensors are wired to one MVN Link body pack, and '
            'aligned on their own they agree; see the timeline) fitted on every segment’s |ω| (from its sensor’s '
            'orientation) against its OMC segment’s at once, each standardized: its rigid marker set (feet CAL, 1MT, '
            '5MT; shanks and thighs their 3-marker clusters; pelvis RASI, LASI, SACR; T8 has none). |ω| does not '
            'depend on where the sensor sits on its segment. As for an insole: breakpoint search, then per segment an '
            'offset and a '
            f'rate. A segment enters the fit if its sensor’s data and its OMC markers cover at least '
            f'{100 * S.XSENS_MIN_COVERAGE:.0f}% of the frames (the fit compares the frames where every segment’s do; '
            'running takes lose a cluster for most of the take); the others are only aligned on their own (†). '
            f'Dropped frames (all-zero orientation) are bridged and, ±{S.XSENS_DROPOUT_MARGIN_S:g} s, not compared.',
            f'<b>{XSENS_NCC_HEADING}</b>: each sensor’s |ω| NCC with its OMC segment under the suit’s correction '
            '(hover: before → after, and its own fit).',
            f'<b>{XSENS_TIMELINE_HEADING}</b>: each sensor aligned on its own (as the suit, on its |ω| alone); its '
            'placement on the QTM clock minus the suit’s, at the middle of the Xsens recording (positive: that '
            'sensor’s data come later than the suit’s): the suit’s internal timeline misalignment (‡ a cycle slip: '
            'beyond the correction’s offset range from the suit, its own NCC as good a step away; e.g. the pelvis in '
            'running); <i>Spread</i> max − min over the sensors without the slips; <i>Start</i>: how long before '
            'QTM’s first frame the Xsens recording starts (the suit’s placement at the Xsens frame 0; Xsens triggers '
            'QTM by BNC). Feet and shanks have the best OMC references; the thigh clusters move with soft tissue and '
            'the pelvis barely rotates, so their deviations need not be the sensors’.']),
        indexnotes.breaks_section('insole'),
        indexnotes.offset_rate_section('QTM', 'insole', 'an insole sample at <i>t</i> (its time as placed by the '
                                       'authors)', 'Offset and rate are corrections of the authors’ placement: '
                                       'the rate is the insole clock’s against QTM (the authors take its time stamps '
                                       'as exact).'),
        indexnotes.ncc_section(indexnotes.reporting_window(), before='at the authors’ placement, or the subject-median coarse start for MVC'),
        indexnotes.ncc_delta_section(S.NCC_MAX_GAP_S),
        indexnotes.margin_section(),
        indexnotes.rms_section(f'RMS of {indexpage.fitted_difference_html("OMC")} in m/s², over the same frames as the '
                               'NCC.'),
        indexnotes.section('Not audited', 'static_pose; takes without the files they need', skipped),
    ]
    return indexnotes.notes_html(TITLE, n_takes, out_dir, alignment, sections)


def write_index(out_dir, results, skipped, alignment):
    table = [take_cells(name, trial, s) for name, trial, s in results]
    indexpage.write_index(out_dir, TITLE, index_notes(len(results), skipped, out_dir, alignment), columns(), table)


ALIGNMENT_MODEL = {
    'coarse_search': 'MVC only: each foot and the Xsens suit start from the subject median DeltaT. Coarse NCC '
                    'uses frames jointly valid across the participating sensor channels and trusted OMC samples '
                    'at each lag. A lag needs at least 50% of the joint-valid sensor frames. Each channel is '
                    'standardized on its own valid frames; missing sensor samples are excluded. The whole-frame '
                    'lag maximizing NCC within +/-methods.coarse_search_s is used; the peak margin excludes '
                    'lags nearer than correction.margin_exclude_ms.',
    'time': "the time base is the QTM clock: q = frame / 128 from the QTM export's first frame (markers and the "
            "treadmill's belts).",
    'insole_grid': "per foot, the insole's samples (the text file's rows of that side, its time column in ms from its "
                   'own first sample) on an even 100 Hz grid of its own clock: frame i at i * 10 ms holds the sample '
                   'nearest it within half a frame (none: no data; about 3% of the frames, the time stamps stepping '
                   '7-13 ms). insole_t0_ms: each foot\'s first time stamp; insole_mean_step_ms: the mean step of its '
                   'time stamps, a diagnostic (not used to build the grid).',
    'released': "the authors' placement (before): insole frame i at q_released = i / 100 - delta_s, delta_s their "
                'DeltaT.Force (BioMechPro S12_Sychronize; one for both feet). MVC (start not null: the authors did not '
                "synchronize it): delta_s = the subject's median DeltaT.Force minus start.<foot>.shift_s, the foot's "
                'coarse shift (the NCC maximum of the whole recording, insole IMU vs OMC foot).',
    **alignfile.model("QTM (the authors' placement)", 'insole', 'the insole recording'),
    'flags': alignfile.FLAGS + ' Per foot and for the Xsens suit.',
    'corrected': "q = t' - delta_s: t' by the correction (correction) of t = i / fps, on the authors' placement.",
    'omc_point': 'per foot origin=M, the 1MT/5MT midpoint. Use the observed, conditioned LM/1MT/5MT plane, '
                 'then MM/1MT/5MT; both unavailable means no pose. Project CAL onto the selected plane; x=unit(M-CAL_proj), '
                 'z=dorsal plane normal (up in natural stance), y=z cross x. '
                 'P=M+R@offset_m, offset_m in metres from omc.foot_offset_m; R columns are x/y/z. '
                 'Triangle sine and absolute dorsal-guide cosine must reach omc.foot_min_triangle_sine; steps above omc.foot_max_angular_speed_rad_s '
                 'and LM/MM switches are unreliable. Their omc.dropout_margin_s neighborhood is excluded. '
                 'Geometric-median foot deglitching is rotation equivariant. KEDL rate eligibility additionally '
                 'requires unscaled insole activity (methods.min_acc_motion_m_s2 / min_gyro_motion_rad_s).',
    'xsens': "the Xsens suit, one correction for every sensor (suit; null: not fitted): frame k of the MVNX (240 Hz) "
             "at q_released = k / 240 - delta_s (the authors' DeltaT.Motion, or for MVC the subject's median moved by "
             'start.Xsens.shift_s), corrected by its segments (correction) as an insole frame; fitted on every '
             "segment's |angular velocity| vs its OMC segment at once, except segments_not_in_fit (label: coverage); "
             'channel_ncc per segment (released / corrected). sensors: each sensor aligned on its own (null: not '
             "fitted). timeline: deviation_ms per sensor, its own placement minus the suit's at the middle of the "
             "recording (the internal misalignment); slipped: the sensors whose own fit lies beyond the correction's "
             'offset range from the suit (a cycle slip); spread_ms over the others; start_ms: the Xsens frame 0 '
             "before QTM's frame 0.",
    'metrics': 'per foot ncc / rms (insole IMU vs the OMC foot, released / corrected), ncc_peak_margin, ncc_channels; '
               'newton_ncc: per reference (newton_references) the force sum / mass vs its g + a_z (released / '
               "corrected); treadmill_ncc: per foot the insole's force vs its belt's vertical force (released / "
               'corrected). Nothing fitted in either check.',
}


def xsens_json(x):
    """A take's Xsens entry of the alignment file (ALIGNMENT_MODEL['xsens']); None without the MVNX."""
    if x is None:
        return None
    suit = x['suit'] and dict(fps=x['suit']['fps'], delta_s=x['suit']['delta'],
                              segments_not_in_fit=x['suit']['excluded'],
                              channel_ncc={k: alignfile.ncc(v) for k, v in x['suit']['channel_ncc'].items()},
                              **alignfile.pair_json(x['suit'], x['suit']['fps']), flags=alignfile.pair_flags(x['suit']))
    sensors = {k: (dict(fps=v['fps'], delta_s=v['delta'], **alignfile.pair_json(v, v['fps'])) if v else None)
               for k, v in ((k, x['segments'].get(k)) for k in x['present'])}
    return dict(n_frames=x['n_frames'], dropped_frame_fraction=x['lost'], suit=suit or None, sensors=sensors,
                timeline=x['timeline'])


def sources():
    """The original KEDL data and the authors' code (alignfile.source())."""
    return alignfile.source(
        'KEDL: Wang, Basu, Durandau and Sartori 2023, A wearable real-time kinetic measurement sensor setup for human '
        'locomotion, Wearable Technologies 4:e11, DOI 10.1017/wtc.2023.7; data Zenodo DOI 10.5281/zenodo.6457662 '
        '("Comprehensive Kinetic and EMG Dataset of Daily Locomotion with 6 types of Sensors").',
        'Zenodo, no registration: Processed_data.rar (18 GB) and Raw_data.rar (13 GB; only for Subj05\'s insole '
        'files, which Processed_data lacks). The videos are a separate record (DOI 10.5281/zenodo.6644593), not covered.',
        'Processed_data/ (SubjNN/Insole/<trial>.txt, SubjNN/Xsens/<trial>.mvnx, SubjNN/Qualisys/<trial>.mat, '
        'SubjNN_<trial>.mat) with Raw_data/ extracted next to it: pass Processed_data as DATA_DIR.',
        'BioMechPro (MATLAB, github.com/ET-BE/BioMechPro): the processing behind Processed_data/*.mat, including '
        "the synchronization (S12_Sychronize) whose DeltaT this file starts from; those values are copied here "
        '(delta_s, authors), so it is not needed. The setup: github.com/HuaweiWang/WearableMeasurementSystem.')


def coverage():
    """Every stream of a KEDL take and what the audit did with it (alignfile.stream())."""
    s = alignfile.stream
    return [s('Qualisys/<trial>.mat: markers, treadmill belts (Force-plate Left / Right)', 'reference',
              "the motion capture and the split-belt treadmill, on one device (the belts on QTM's analog board, 16 "
              'samples a frame): the time base, q = frame / 128.'),
            s('Insole/<trial>.txt: the left foot (side 0)', 'corrected',
              "the Moticon insole and its built-in IMU, one device and one clock: fitted on the IMU against the OMC "
              "foot, a correction of the authors' placement (their DeltaT.Force)."),
            s('Insole/<trial>.txt: the right foot (side 1)', 'corrected',
              'as the left: a separate clock (its own time stamps), its own correction.'),
            s('Xsens/<trial>.mvnx (8 sensors)', 'corrected',
              "one correction for the whole suit (one wired body pack, one clock), fitted on every segment's "
              "angular speed against its OMC segment, a correction of the authors' placement (their DeltaT.Motion); "
              'each sensor is also aligned on its own as a check (xsens.timeline).'),
            s("Qualisys/<trial>.mat: EMG1-EMG9 (Delsys Trigno)", 'not corrected',
              "on QTM's analog board, so on the reference clock as recorded; but the Trigno is wireless, and the "
              "wireless delay (the authors' processing assumes a fixed 0.1 s, DeltaT.EMG) was not checked."),
            s("Processed_data/<subj>_<trial>.mat (the authors' Datastr) and OS/", 'not corrected',
              "the authors' resampled streams and OpenSim results on their own placement: rebuild them from the "
              'original streams with this file instead.')]


def caveats(takes, skipped):
    """The caveats of the alignment file (alignfile.caveat()) from its ``takes`` and the takes not audited
    (``skipped``: 'take: why')."""
    feet = [(f'{name} {f}', v) for name, t in takes.items() for f, v in t['feet'].items() if v]
    suits = [(f'{name} Xsens suit', t['xsens']['suit']) for name, t in takes.items() if t['xsens'] and t['xsens']['suit']]
    timeline = {name: t['xsens']['timeline'] for name, t in takes.items() if t['xsens'] and t['xsens']['timeline']}
    return ([alignfile.caveat('not audited', skipped, 'these takes are missing a file, or (static_pose) have no '
                              "placement from the authors and no foot motion to fit.",
                              'no correction: leave them out or use them as released.'),
             alignfile.caveat('no insole correction', [f'{name} {f}' for name, t in takes.items()
                                                       for f, v in t['feet'].items() if v is None],
                              'the foot has no insole data or no OMC foot to fit against in this take.',
                              'leave that insole out of the take.'),
             alignfile.caveat('MVC: own starting placement', [name for name, t in takes.items() if t['start']],
                              'the authors did not synchronize the MVC trials; their placement here is the '
                              "subject's median DeltaT moved by a coarse shift (start: the NCC maximum of the whole "
                              'recording), then corrected as any take.', 'check the coarse shift\'s NCC and margin '
                              '(start) before relying on it.'),
             alignfile.caveat('Xsens segments not in the suit fit', [name for name, s in suits if s['segments_not_in_fit']],
                              "segments whose sensor or OMC markers cover too little of the take (xsens.min_coverage; "
                              'running loses a cluster for most of the take) are left out of the suit\'s fit; the '
                              "suit's one correction still applies to them.", 'nothing: the suit is one clock.'),
             alignfile.caveat('Xsens sensor cycle slips', [f'{name} {k}' for name, tl in timeline.items()
                                                           for k in tl['slipped']],
                              "a sensor aligned on its own lands a gait cycle away from the suit (its angular speed "
                              'repeats every step, e.g. the pelvis in running): a slip of that check, not of the data.',
                              "use the suit's correction for it.")]
            + alignfile.flag_caveats([(label, v['flags']) for label, v in feet + suits])
            + alignfile.segment_caveats(feet + suits))


def write_alignment(path, results, skipped, config):
    takes = {}
    for name, _, s in results:
        feet = {f: None if s[f] is None else dict(fps=s[f]['fps'], delta_s=s[f]['delta'], n_frames=s[f]['n_frames'],
                                                  omc_point=s[f]['point'], **alignfile.pair_json(s[f], s[f]['fps']),
                                                  flags=alignfile.pair_flags(s[f]))
                for f in FEET}
        takes[name] = dict(authors=s['authors'], start=s['start'], shoe_length_m=s['shoe_m'], n_qtm_frames=s['n_qtm'],
                           insole_t0_ms=s['insole_t0_ms'], insole_mean_step_ms=s['insole_step_ms'], feet=feet,
                           newton_ncc={r: alignfile.ncc(v) for r, v in s['Newton'].items()},
                           treadmill_ncc={f: alignfile.ncc(v) for f, v in s['Treadmill'].items()},
                           xsens=xsens_json(s['Xsens']))
    alignfile.add_reporting(takes, results)
    alignfile.write(path, config, sources(), coverage(), caveats(takes, skipped), description='KEDL (Wang et al. 2023): each insole on the QTM clock, fitted on its '
                    "IMU against the OMC foot, a correction of the authors' placement; validated by the Newton check "
                    "and the treadmill; the Xsens suit fitted on its segments' angular speed against the OMC (see "
                    'model).',
                    model=ALIGNMENT_MODEL, newton_references=NEWTON_DESCRIPTIONS, takes=takes)


def print_summary(results):
    q = lambda v: np.round(np.nanpercentile(v, [5, 50, 95]), 3) if len(v) else '–'
    med = lambda v, f='.3f': format(np.nanmedian(v), f) if len(v) else '–'
    nccs = lambda v: reporting.cohort_text(x['ncc'] for x in v)
    broken = lambda v: sum(len(x['breakpoints']) > 0 for x in v)

    def fits_line(name, v):
        print(f'{name}: {len(v)} takes, breakpoints in {broken(v)}; offset 5/50/95% {q([x["offsets"][0] for x in v])} '
              f"ms; rate median {med([x['rates'][0] for x in v], '.0f')} ppm; {nccs(v)}")

    def check_line(name, v):
        v = np.array(v).reshape(-1, 2)
        print(name + ': ' + reporting.cohort_text(v))

    print('\n' + '=' * 100)
    for foot in FEET:
        fits_line(figures.PAIR_LABELS[foot], [s[foot] for *_, s in results if s[foot] is not None])
    xs = [s['Xsens'] for *_, s in results if s['Xsens']]
    suits, tls = [x['suit'] for x in xs if x['suit']], [x['timeline'] for x in xs if x['timeline']]
    fits_line('Xsens suit', suits)
    print(f'  segments left out in {sum(bool(x["excluded"]) for x in suits)} takes; spread 5/50/95% '
          f'{q([t["spread_ms"] for t in tls if t["spread_ms"] is not None])} ms, start before QTM '
          f'{q([t["start_ms"] for t in tls if t["start_ms"] is not None])} ms')
    for k, *_ in XSENS_SEGMENTS:
        segs = [x['segments'][k] for x in xs if k in x['segments']]
        dev = [t['deviation_ms'][k] for t in tls if k in t['deviation_ms'] and k not in t['slipped']]
        print(f'  {k:8s} fitted {len(segs):3d}, breakpoints in {broken(segs)}, {nccs(segs)}, deviation from the suit '
              f'5/50/95% {q(dev)} ms, cycle slips {sum(k in t["slipped"] for t in tls)}')
    for ref in NEWTON_REFS:
        check_line(f'Newton ({figures.NEWTON_LABELS[ref]})',
                   [s['Newton'][ref] for *_, s in results if ref in s['Newton']])
    for foot in FEET:
        check_line(f'Treadmill {figures.PAIR_LABELS[foot]}',
                   [s['Treadmill'][foot] for *_, s in results if s[foot] is not None])
    print('=' * 100)
