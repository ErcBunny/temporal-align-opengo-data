"""The outputs over all Grouvel sessions: the index (notes and a table of the sessions), the alignment file and the
summary printed at the end."""

import numpy as np

from audit_core import alignfile, figures, indexnotes, indexpage, sigproc

from . import settings as S
from .pages import page_of
from .settings import FEET, SIDE
from .signals import smoothing_text


def index_notes(n_sessions, tz, out_dir, alignment):
    """The notes above the index table (indexnotes), from the settings of this run. ``alignment``: the alignment
    file."""
    m = indexnotes.m
    feet = ' / '.join(indexpage.group_heading(f) for f in sigproc.FEET)
    newton = indexpage.newton_heading(S.NEWTON_REF)
    label = figures.NEWTON_LABELS[S.NEWTON_REF]
    placed = (f'as placed by the coarse lag (the absolute times, then the NCC maximum of the whole recordings within '
              f'±{S.CLOCK_INSOLE_SEARCH_S + S.CLOCK_PHYSILOG_SEARCH_S:g} s)')
    sections = [
        indexnotes.section('Column groups', f'Physilog sync · Master + insoles on QTM · {feet} · {newton} '
                                            '(validation)', [
            '<b>Physilog sync</b>: the slaves on the master’s clock (Master: the Physilog their Excel names, '
            'Method[Master]) by their radio sync records: a slave’s file holds one about every minute, its own '
            'tick and the master’s; a line (master time = a + b own time) through them per slave. Slaves: how '
            'many; Min records: the fewest records of a slave; Max RMS: the largest residual RMS of the lines (ms); '
            'Min / Max rate: the slaves’ rates against the master (ppm). Each Physilog’s own time: its '
            '512 Hz tick counter / 512; the master’s clock starts at its header’s start, local time to '
            f'the second ({tz}).',
            '<b>Master + insoles on QTM</b>: the master’s clock on QTM’s (the time base), so every '
            'Physilog and, by their correction below, both insoles: the master’s local time minus QTM’s '
            f"{m('<i>d</i>(<i>m</i>) = <i>d</i><sub>0</sub> + 10<sup>−6</sup> <i>ρ</i>·(<i>m</i> − <i>m</i><sub>0</sub>)')} "
            '(s; m in s, ρ in ppm), '
            'one line for all the anchors, the recordings whose start on the QTM clock is known (QTM’s '
            'TIMECAPTURESTART, local to the ms, in an uncropped c3d): each rod impact (the rod markers’ '
            f"{m('|<i>a</i> + <i>g</i>|')} vs the master’s {m('|<i>a</i>|')}) and each Physilog’s "
            'marker cluster in an uncropped trial (its centre’s |a + g| and its |ω| vs that '
            'Physilog’s). Each placed by the local times (the master’s header start, QTM’s), then '
            f'its NCC over the lags within ±{S.QTM_SEARCH_S:g} s; used where its maximum is ≥ {S.QTM_MIN_NCC:g} '
            f'with margin ≥ {S.QTM_MIN_MARGIN:g}, or accepted by review (qtm.accepted_anchors). A recording counts '
            'once (the mean of its clusters’ NCC curves: they share its start’s error on the QTM clock), at its '
            f"middle. The line: the {m('<i>d</i><sub>0</sub>')}, {m('<i>ρ</i>')} of the largest sum of the "
            'recordings’ NCC curves, each read at the line (cubic spline), all recordings in one search (from the '
            'line through their own peaks). Offset: '
            f"{m('<i>d</i><sub>0</sub>')} (s) at the recordings’ mean master time; Rate: "
            f"{m('<i>ρ</i>')} (ppm; positive: the master gains on QTM); Rods, Trials: the recordings used / with "
            'an anchor; RMS: their own peaks’ residual to the line (ms; none to check with two). With the anchors '
            'on one side (fewer than two recordings: no rate to fit), Rate (prior): the median rate of the '
            'sessions with the same master, the offset fitted with it. Sessions in '
            'qtm.skip_sessions are not done. Crops: the cropped trials whose crop start (where their frames begin '
            'in the uncropped recording, which QTM does not record) is found / all cropped trials: their frames '
            'placed on the master clock by the line (its rate included) at every whole-frame start, the clusters’ '
            '|a + g| and |ω| against their Physilogs’, the clusters’ NCC curves averaged; found where its maximum '
            f'is clear (NCC ≥ {S.QTM_MIN_NCC:g}, margin ≥ {S.QTM_MIN_MARGIN:g}), within the possible starts '
            f'(searched {S.QTM_CROP_BEYOND_S:g} s beyond them either side; within {S.QTM_CROP_AGREE_FRAMES} '
            'frame(s) of them taken at their end: QTM’s start stamps are a frame off at times) and every cluster’s '
            f'own maximum within {S.QTM_CROP_AGREE_FRAMES} frame(s) of it; cropped trials without a cluster are not '
            'counted. Jumps: the Synchronization recordings within a session (one or two vertical jumps; the body’s '
            'markers without the Physilogs’ clusters): the plates’ vertical force against the insoles’ force sum '
            '(on the master clock by their corrections), placed by the line; an uncropped jump checks the line, not '
            'in the fit: the median residual (ms; range, count), negative where the insoles’ force comes earlier '
            'than the plates’. The insoles’ force is some ms early or late against their IMU (to which they are '
            'fitted), so the spread and the trend over the session check the line, not the level; a cropped jump '
            'gets its crop start (as a trial’s, from its single peak). A periodic movement (gait, running) is '
            'alike a cycle later, '
            'so its maximum is seldom clear; such a trial is shown at its most likely start.',
            '<b>Clusters vs Physilogs (search diagnostic)</b>, a row per trial: the Physilogs against their 4-marker clusters, each '
            'cluster’s |a + g| and |ω| against its Physilog’s, one multichannel NCC over the trial’s clusters '
            '(each channel of each cluster standardized); a cropped trial at its crop start, found or (most '
            'likely) not unique. Before: placed by the local times (the master’s header '
            'start, QTM’s start; a cropped trial at crop 0, its start not being recorded); after: by the QTM line '
            'and the crop starts (found or the most likely). NCC margin: the trial shifted (the NCC margin below; '
            'its clusters’ NCC curves averaged, weighted by their frames): small for a periodic movement. RMS: of '
            'the standardized channels’ difference scaled to the cluster’s |a + g| standard deviation (the OMC side: '
            'the same scale before and after), m/s², the clusters weighted alike (their frames compared differ '
            'between the placements: a foot Physilog’s clipped samples are left out). The line '
            'and the crop starts were searched on these same clusters (and the rod impacts), so it shows their '
            'joint fit, not an independent check.',
            f"<b>{feet}</b>: the insole IMU vs its foot Physilog (LF, RF) on the master’s clock, "
            f"{m('|<i>a</i>|')} and {m('|<i>ω</i>|')} of both, each standardized, one multichannel NCC; both "
            f"{smoothing_text()}. The insole’s samples on an even 100 Hz grid of its .go clock (start_time plus "
            "its time column; each frame the sample nearest it, within half a frame).",
            f'The trial OMC foot curves use P = TOE + R @ {S.FOOT_OFFSET_M} m: origin TOE, '
            'x AJC → TOE, y normal to HEE/AJC/TOE, z = x × y dorsal (up in natural stance). '
            'Normal polarity is continuous; a median normalized FMH vote chooses the block sign. Conditioned triangles and bounded one-frame rotation steps are required; '
            'foot vector deglitching uses rotation-equivariant geometric medians. '
            'This right-handed frame also supplies |ω|. Plate assignment uses the HEE/TOE/FMH centre.',
            f"<b>{newton}</b>: Newton’s second law at the centre of mass, "
            f"{m('<i>F</i><sub>L</sub> + <i>F</i><sub>R</sub>')} (the insoles’ total forces) vs the {label} "
            f"({m('|<i>a</i> + <i>g</i>|')} ~ {m('<i>g</i> + <i>a<sub>z</sub></i>')} near the centre of mass), both "
            f'{S.NCC_LP_HZ:g} Hz low-passed, on the master clock. Each foot placed by its coarse lag (before) and by '
            'its correction (after); nothing is fitted, and that Physilog takes no part in the insoles’ fit: '
            'an independent check.']),
        indexnotes.breaks_section('insole'),
        indexnotes.offset_rate_section(
            'master', 'insole', rate_note='Offset: the insole’s time minus the master’s (both from the '
            'master’s header start), so it holds the two wall clocks’ disagreement (seconds).'),
        indexnotes.ncc_section(indexnotes.reporting_window(), [
                                   f'Both sides {smoothing_text()}.'], before=placed),
        indexnotes.margin_section(),
        indexnotes.rms_section('RMS of the fitted channels’ difference (insole minus foot Physilog, each '
                               'standardized and scaled to the Physilog acc’s standard deviation), m/s², '
                               'over the same frames as the NCC.'),
    ]
    return indexnotes.notes_html(TITLE, n_sessions, out_dir, alignment, sections)


SYNC_COLUMNS = ['Master', 'Slaves', 'Min records', 'Max RMS', 'Min rate', 'Max rate']
QTM_COLUMNS = ['Offset', 'Rate', 'Rods', 'Trials', 'RMS', 'Crops', 'Jumps']


def qtm_cells(s):
    """A session's master clock on the QTM clock (QTM_COLUMNS) and whether there is a line."""
    q = s['qtm'] or {}
    if 'offset_ms' not in q:
        return [''] * len(QTM_COLUMNS), False
    found = lambda kind: len({a['recording'] for a in q['anchors'] if a['kind'] == kind})
    crops = [c for c in q.get('crops', []) if c['kind'] == 'trial']
    used = lambda kind: sum(r['kind'] == kind for r in q['recordings'])
    return [f'{q["offset_ms"] / 1000:.3f}', f'{q["rate_ppm"]:.1f}' + (' (prior)' if 'prior' in q else ''),
            f'{used("rod")} / {found("rod")}',
            f'{used("trial")} / {found("trial")}', f'{q["rms_ms"]:.1f}',
            f'{sum(c["crop"] is not None for c in crops)} / {len(crops)}',
            jump_cell(q)], True


def jump_cell(q):
    """The uncropped jumps' residuals to the QTM line (fit.jump_check()): median and range (ms), and how many."""
    r = sorted(j['residual_ms'] for j in q.get('jumps', []) if j['residual_ms'] is not None)
    if not r:
        return ''
    return f'{float(np.median(r)):.1f} ({r[0]:.1f} … {r[-1]:.1f}, {len(r)})'


CLUSTER_COLUMNS = ['Trial', 'Search NCC initial', 'Search NCC fit', 'Search NCC change (%)',
                   'Search NCC margin', 'Search RMS initial', 'Search RMS fit', 'Search RMS drop (%)']


def cluster_cells(s):
    """A session's clusters vs Physilogs (CLUSTER_COLUMNS; fit.cluster_ncc()), per column a list: one value per trial,
    a row each; blank without."""
    trials = (s['qtm'] or {}).get('cluster_ncc') or []
    if not trials:
        return [''] * len(CLUSTER_COLUMNS)
    crop = lambda t: '' if not t['cropped'] else ' (crop found)' if t['crop_found'] else ' (crop most likely)'
    rows = [[t['recording'] + crop(t), f'{t["ncc"][0]:.3f}', f'{t["ncc"][1]:.3f}',
             f'{(t["ncc"][1] - t["ncc"][0]) / abs(t["ncc"][0]):.1%}', f'{t["margin"]:.2f}', f'{t["rms"][0]:.2f}',
             f'{t["rms"][1]:.2f}', f'{1 - t["rms"][1] / t["rms"][0]:.1%}'] for t in trials]
    return [list(column) for column in zip(*rows)]


def sync_cells(s):
    """A session's Physilog sync cells (SYNC_COLUMNS)."""
    slaves = [v for v in s['sync'].values() if not v['master']]
    if not slaves:
        return [s['master'] or ''] + [''] * (len(SYNC_COLUMNS) - 1)
    rates = [v['rate_ppm'] for v in slaves]
    return [s['master'], str(len(slaves)), str(min(v['n'] for v in slaves)),
            f'{max(v["rms_ms"] for v in slaves):.2f}', f'{min(rates):.1f}', f'{max(rates):.1f}']


def session_cells(session, s):
    """A session's index cells: the session, its Physilog sync (sync_cells()), then indexpage.index_cells() without
    its Take and Trial columns; and which are hatched (None: none; a session without insoles has only its sync)."""
    name = '/'.join(page_of(session))
    head = [f'<a href="{name}.html">{session}</a>']
    n = sum(len(cols) for _, cols in indexpage.index_columns()) - 2
    qtm, has_line = qtm_cells(s)
    clusters = cluster_cells(s)
    first = sync_cells(s) + qtm + clusters
    na_first = ([False] * len(SYNC_COLUMNS) + [not has_line] * len(QTM_COLUMNS)
                + [not any(clusters)] * len(CLUSTER_COLUMNS))
    note = [s['qtm'].get('reason', '') if s['qtm'] else (s['reason'] or '')]
    if all(s['insoles'][foot] for foot in FEET) and s['newton']:
        cells = indexpage.index_cells(name, '', dict(s['insoles'], Newton={S.NEWTON_REF: s['newton']}, reporting=s.get('reporting', {})))
        head[0] += f' <a class="aux" href="{name}_search.html">search</a>'
        return ([head + cells[0][len(head):]] + first + cells[2:] + note,
                [False] + na_first + [False] * n + [False])
    return ([head] + first + [''] * n + [s['reason'] or note[0]],
            [False] + na_first + [True] * n + [False])


TITLE = 'Grouvel 2023 alignment audit'


def write_index(out_dir, results, alignment, tz):
    """<out_dir>/index.html: the notes and per session a group of rows, one per trial (cluster_cells()) or segment
    (indexpage.index_cells()). ``alignment``: the alignment file."""
    columns = indexpage.index_columns()
    columns[0:1] = [('', ['Session']), ('Physilog sync', SYNC_COLUMNS), ('Master + insoles on QTM', QTM_COLUMNS),
                    ('Clusters (search diagnostic)', CLUSTER_COLUMNS)]
    columns += [('', ['Note'])]
    table = [session_cells(session, s) for session, s in results]
    indexpage.write_index(out_dir, TITLE, index_notes(len(results), tz, out_dir, alignment), columns, table)


ALIGNMENT_FILE = 'hgom_alignment.json'
ALIGNMENT_MODEL = {
    'omc_point': 'Trial display reference P=TOE+R@omc.foot_offset_m (metres). '
                 'The HEE/AJC/TOE right-handed frame has x=unit(TOE-AJC), '
                 'y=unit(x cross (HEE-AJC)), z=x cross y, dorsal (up in natural stance). '
                 'Normal polarity is unwrapped continuously, then a median normalized FMH vote fixes each block sign; missing/ambiguous guides abstain. Gaps longer than omc.dropout_margin_s start new blocks. Triangle sine and absolute guide-vote cosine must reach omc.foot_min_triangle_sine; '
                 'steps above omc.foot_max_angular_speed_rad_s are unreliable. Missing/degenerate poses '
                 'and their omc.dropout_margin_s neighborhood are excluded. Foot deglitching uses '
                 'rotation-equivariant geometric medians. '
                 'Insole clock fitting uses the foot Physilog; force-plate assignment uses HEE/TOE/FMH.',
    'time': "the time base is the QTM clock: q, s since the epoch as QTM's TIMECAPTURESTART gives it (local time in "
            "the settings' data.timezone). Every stream gets there through the master Physilog's clock: m, s from "
            "the master's own time 0 (master.start_s, epoch s by its header, which is seconds off QTM's clock). "
            'A Physilog sample at own time s (physilog_time) is at m = a + b * s (physilogs); an insole frame i '
            "(insole_grid) at m = insole_origin_s + t', t' by its segments' correction (correction) of t = i / fps; "
            'm is at q = master.start_s + m - d(m) / 1000 (qtm_line); frame k of a QTM recording is at q = start_s + '
            '(crop_frame + k) / 100 (recordings).',
    'physilog_time': "a Physilog's own time s = (tick - its first acc sample's tick) / 512: its samples on the grid "
                     'of its 512 Hz tick counter, acc and gyro every 2 ticks (fps 256; the .BIN format is GaitUp\'s, '
                     'not published: read_physilog() in reconstruct.py decodes it); start_s: the epoch of own time 0 '
                     'by its header (to the second, plus the first tick).',
    'physilogs': "per site the line through its radio sync records (the master's tick carried by a slave's record "
                 'against its own): m = a + b * s (a in s); rate_ppm = (b - 1) * 1e6; sync_records and rms_ms (the '
                 "records' residual to the line); the master has a = 0, b = 1.",
    'insole_grid': "an insole's samples on an even 100 Hz grid of its .go clock: frame i at T0_s + i / 100 (.go epoch "
                   's: start_time plus the time column, which advances ~10.01 ms per sample, unevenly) holds the '
                   'sample nearest it within half a frame; a frame none is within has no data (the clock skips a frame '
                   'where it is slower than the grid). insole_origin_s = T0_s - master.start_s: frame 0 on the '
                   "master clock's origin; offset_ms is insole time minus master time (positive: the insole is late).",
    'qtm_line': "the master's local time minus QTM's, d(m) = offset_ms + rate_ppm * 1e-3 * (m - centre_s) (ms): the "
                'line of the largest summed NCC over its anchors, the recordings whose QTM start is known (uncropped): '
                "each rod impact (the rod's markers' |a + g z| vs the master's |acc|) and each uncropped trial (its "
                "Physilogs' 4-marker clusters, |a + g z| and |angular velocity| vs their Physilog's, their NCC curves "
                "averaged), each held at its middle (anchors: d_ms, its own NCC peak; residual_ms to the line); "
                "rms_ms: the anchors' residual RMS (null with two: nothing to check). With the anchors on one side "
                "(fewer than two recordings) the rate is not fitted: prior, the median rate of the sessions with the "
                'same master (sessions), and the offset fitted with it. null (qtm_line_reason) where there is no line: '
                'the session is not on the QTM clock (its Physilogs and insoles are on the master clock).',
    'recordings': 'the QTM recordings (100 Hz; the Static trials left out): kind rod (a rod impact), trial or jump (a '
                  "Synchronization recording within the session, one or two vertical jumps, without the Physilogs' "
                  "clusters; jump: the plates' vertical force vs the insoles' force sum, its crop start for a cropped "
                  'one, residual_ms to qtm_line for an uncropped one: a check, not in the fit); start_s: '
                  "QTM's start (TIMECAPTURESTART, to the ms), that of the recording before it was cropped; frames, "
                  'uncropped_frames; crop_frame: where its frames begin in the uncropped recording, crop: '
                  "'uncropped' (crop_frame 0), 'found' (crop_search: the clusters' mean NCC peak clear, every "
                  "cluster within qtm.crop_agree_frames of it, in the possible range), 'most likely' (the highest "
                  'NCC within the possible range where none is found: a periodic movement is alike a cycle later; '
                  "its clusters' ncc_peak_margin tells how clear it is) or null (no cluster: crop_frame null, its "
                  'frames not placed).',
    **alignfile.model('master Physilog', sensor='insole', covered='the insole recording'),
    'flags': alignfile.FLAGS + ' The offsets checked against the search range are those against the coarse placement.',
    'metrics': "per foot: ncc, the zero-lag NCC of the insole vs its foot Physilog as placed by the coarse lag "
               "(released: the absolute times, then the whole recording's NCC maximum) / corrected; "
               'ncc_peak_margin; rms (m/s^2, the standardized channels scaled to the Physilog acc). Per trial '
               "(clusters): its clusters vs their Physilogs, ncc and rms (m/s^2, the standardized channels scaled to "
               "the cluster's |a + g z|) placed by the local times (released: QTM's "
               "start, the master's header start, a cropped trial at crop 0) / by the QTM line and crop start "
               '(corrected), ncc_peak_margin (the trial shifted). newton_ncc: the insoles\' force sum vs '
               "newton.site's Physilog |acc|, as placed by the coarse lags / corrected.",
}


def sources():
    """The original Grouvel data and the authors' code (alignfile.source())."""
    return alignfile.source(
        'Grouvel et al. 2023, A dataset of asymptomatic human gait and movements obtained from markers, IMUs, insoles '
        'and force plates, Scientific Data 10:180, DOI 10.1038/s41597-023-02077-3; data Yareta DOI '
        '10.26037/yareta:xkxgaw6ewjdhfntdhtj7upepxy.',
        'Yareta, no registration; CC BY 4.0.',
        'researchdata/, holding PNN_S01/RAW_DATA (the c3d, .BIN and .go files) and the three Supplementary Excel '
        'files: pass it as DATA_DIR. SYNC_DATA is not used.',
        "the authors' MATLAB preprocessing (gitlab.unige.ch/KLab); their synchronization script is not published, "
        "and its output, SYNC_DATA, is not usable (coverage). Not needed: reconstruct.py decodes the Physilogs' "
        '.BIN and reads the .go with h5py.')


def coverage():
    """Every stream of a Grouvel session and what the audit did with it (alignfile.stream())."""
    s = alignfile.stream
    return [s('RAW_DATA/*.c3d: markers and force plates (Qualisys, AMTI)', 'reference',
              "the motion capture and its plates, on one device: the time base is QTM's clock (q, epoch s from the "
              'c3d\'s TIMECAPTURESTART, local time in the settings\' data.timezone).'),
            s('RAW_DATA/*.c3d: where a cropped recording begins', 'corrected',
              'the authors cropped most trials and the c3d does not record where the kept frames begin in the '
              'recording QTM made: the audit finds that start by content (recordings: crop_frame, crop).'),
            s('RAW_DATA/*_<site>_Inertial_sensor.BIN (8 Physilogs: acc, gyro)', 'corrected',
              "each Physilog on the master Physilog's clock by its radio sync records (one line per Physilog), and "
              "the master on QTM's clock by the QTM line. The .BIN format is GaitUp's and not published: "
              "reconstruct.py decodes the acc and gyro (the nominal scales; the header's per-sensor calibration is "
              'not decoded, which affects amplitudes, not timing). Its magnetometer and barometer records share the '
              'tick counter but are not decoded.'),
            s('RAW_DATA/*_Sensor_insoles.go (left, right)', 'corrected',
              'the Moticon insole and its built-in IMU, one device and one clock per foot: fitted on the IMU against '
              "the foot's Physilog, so on the master's clock, then on QTM's by the QTM line."),
            s('SYNC_DATA/*.csv', 'not corrected',
              "the authors' synchronization, not usable: for a cropped trial it squeezes the whole uncropped "
              "recording's wearable data into the cropped frames (its time step is the uncropped over the cropped "
              'duration, up to several times 10 ms), and both insoles share one mapping. Use this file instead.')]


def caveats(takes):
    """The caveats of the alignment file (alignfile.caveat()) from its ``takes`` (sessions)."""
    recs = [(f'{name} {r["name"]}', r) for name, t in takes.items() for r in t['recordings']]
    pairs = [(f'{name} {f}', v) for name, t in takes.items() for f, v in t['pairs'].items()]
    lines = {name: t['qtm_line'] for name, t in takes.items()}
    return ([alignfile.caveat('crop start most likely', [k for k, r in recs if r['crop'] == 'most likely'],
                              'where a cropped recording begins was not found clearly: the best start within the '
                              'possible range is taken. Periodic movement (walking, running) matches about as well '
                              'a cycle later, so it may be a cycle off (crop_search, clusters.ncc_peak_margin).',
                              'fine for whole-trial averages; for event timing use the found ones, or the clusters\' '
                              'margin to judge.'),
             alignfile.caveat('crop start not placed', [k for k, r in recs if r['crop'] is None],
                              'a cropped recording without the Physilogs\' marker clusters or insole force to place '
                              'it by (crop_frame null).', 'leave it out.'),
             alignfile.caveat('QTM line rate not checked', [n for n, q in lines.items()
                                                            if q and q['anchors_used'] == 2],
                              'the line through just two anchor recordings (usually the rod impacts at the start and '
                              'end): its rate fits them exactly, nothing checks it.', 'use it; the uncropped jumps '
                              '(recordings: jump.residual_ms) are its only check.'),
             alignfile.caveat('QTM line rate from other sessions', [n for n, q in lines.items() if q and q['prior']],
                              'anchors on one side only: the rate is the median of the other sessions with the same '
                              'master (prior), only the offset is fitted; the error grows away from the anchor.',
                              'treat timing far from the anchor as uncertain by several ms.'),
             alignfile.caveat('no insoles', [n for n, t in takes.items() if not t['pairs']],
                              'the session has no insole recording (reason).', 'nothing to correct there.')]
            + alignfile.flag_caveats([(label, v['flags']) for label, v in pairs])
            + alignfile.segment_caveats(pairs))


def write_alignment(path, results, config):
    """``path``: one JSON file with all it takes to put every stream of every session on the QTM clock
    (ALIGNMENT_MODEL): the settings of the run (``config``, the YAML file) and per session the master, the
    Physilogs' lines, the QTM line, the QTM recordings with their crop starts and clusters' metrics, per foot the
    insole's grid and correction (alignfile.pair_json()) and the Newton NCC."""
    num, ncc = alignfile.num, alignfile.ncc
    takes = {}
    for session, s in sorted(results):
        q = s['qtm'] or {}
        crops = {c['recording']: c for c in q.get('crops', [])}
        clusters = {t['recording']: t for t in q.get('cluster_ncc') or []}
        jumps = {j['recording']: j for j in q.get('jumps', [])}

        def recording(r):
            out = {k: r[k] for k in ('name', 'file', 'kind', 'start_s', 'frames', 'uncropped_frames', 'crop_frame',
                                     'crop')}
            c = crops.get(r['name'])
            if c is not None:
                out['crop_search'] = dict(kind='diagnostic', best_frame=c['best'], ncc=num(c['ncc']), margin=num(c['margin']),
                                          clusters=c['clusters'], clusters_agreeing=c['agree'],
                                          max_frame=c['top'], not_found=c['reason'])
            j = jumps.get(r['name'])
            if j is not None:
                out['jump'] = dict(kind='diagnostic', ncc=num(j['ncc']), margin=num(j['margin']), best_frame=j['best'],
                                   residual_ms=None if j['residual_ms'] is None else num(j['residual_ms']),
                                   max_frame=j['top'], not_found=j['reason'])
            t = clusters.get(r['name'])
            if t is not None:
                out['clusters'] = dict(kind='diagnostic', n=t['clusters'], ncc=ncc(t['ncc']), ncc_peak_margin=num(t['margin']),
                                       rms=ncc(t['rms']))
            return out

        def foot(v):
            return dict(file=v['file'], fps=float(S.INSOLE_FPS), n_frames=v['n_frames'], T0_s=v['T0'],
                        insole_origin_s=v['T0'] - v['master_start'], coarse_lag_s=v['lag_s'],
                        coarse_ncc=num(v['coarse_ncc']), coarse_margin=num(v['coarse_margin']),
                        **alignfile.pair_json(v, S.INSOLE_FPS),
                        flags=alignfile.pair_flags(dict(v, offsets=[d + 1000 * v['lag_s'] for d in v['offsets']])))

        line = None
        if 'offset_ms' in q:
            line = dict(offset_ms=q['offset_ms'], rate_ppm=q['rate_ppm'], centre_s=q['centre_s'],
                        anchors_used=q['n_used'], rms_ms=num(q['rms_ms']) if q['n_used'] > 2 else None,
                        ncc_sum=q['ncc_sum'], prior=q.get('prior'),
                        anchors=[dict(recording=r['recording'], kind=r['kind'], m_s=r['m'], d_ms=r['d_ms'],
                                      ncc=r['ncc'], clusters=r['n'] if r['kind'] == 'trial' else None,
                                      residual_ms=r['residual_ms']) for r in q['recordings']])
        master = s['sync'].get(s['master'], {})
        takes['/'.join(page_of(session))] = dict(
            session=session,
            master=dict(site=s['master'], file=master.get('file'), start_s=master.get('start_s')),
            physilogs={site: dict(file=v['file'], fps=v['fps'], n_samples=v['n_samples'], start_s=v['start_s'],
                                  a=v['a'], b=v['b'], rate_ppm=v['rate_ppm'], sync_records=v['n'],
                                  rms_ms=num(v['rms_ms']), master=v['master'])
                       for site, v in s['sync'].items()},
            qtm_line=line, qtm_line_reason=None if line else q.get('reason') or s['reason'],
            recordings=[recording(r) for r in s['recordings']],
            pairs={f: foot(v) for f, v in s['insoles'].items() if v},
            newton_ncc={S.NEWTON_REF: ncc(s['newton'])} if s['newton'] else {},
            reason=s['reason'])
    for session, summary in results:
        for key in ('reporting', 'decision_metrics'):
            takes['/'.join(page_of(session))][key] = summary.get(key, {})
    alignfile.write(path, config, sources(), coverage(), caveats(takes),
                    description='Grouvel 2023 (hgom): every stream of a session on the QTM clock by '
                    'content, through the master Physilog: the Physilogs by their radio sync records, the insoles '
                    'against their foot Physilogs, the master against the QTM recordings (rod impacts, marker '
                    'clusters); see model.', model=ALIGNMENT_MODEL, takes=takes)


def print_summary(results):
    """Per session its master, its slaves' worst sync RMS and each insole's rate on the master clock."""
    print('\n' + '=' * 100)
    for session, s in results:
        slaves = [v['rms_ms'] for v in s['sync'].values() if not v['master']]
        feet = ', '.join(f'{SIDE[f]} ' + ' / '.join(f'{g["rate_ppm"]:.1f}' for g in v['segments']) + ' ppm'
                         for f, v in s['insoles'].items() if v)
        newton = f'; Newton NCC {s["newton"][0]:.3f} -> {s["newton"][1]:.3f}' if s['newton'] else ''
        q = s['qtm'] or {}
        newton += (f'; QTM {q["offset_ms"] / 1000:.3f} s, {q["rate_ppm"]:.1f} ppm, {q["n_used"]} recordings RMS '
                   f'{q["rms_ms"]:.1f} ms' if 'offset_ms' in q else f'; QTM: {q.get("reason", "")}')
        print(f'{session}: master {s["master"]}, {len(slaves)} slaves (max RMS '
              f'{max(slaves, default=float("nan")):.2f} ms)' + (f'; insoles {feet}' if feet else '') + newton
              + (f'; {s["reason"]}' if s['reason'] else ''))
    print('=' * 100)
