"""The outputs over all UnderPressure takes: the index (notes and table), the alignment file and the summary printed at
the end."""

import re

import numpy as np

from audit_core import reporting, alignfile, figures, indexnotes, indexpage

from . import settings as S
from .settings import FEET, NEWTON_DESCRIPTIONS, NEWTON_REFS


ALIGNMENT_FILE = 'underpressure_alignment.json'


def index_notes(n_takes, skipped, out_dir, alignment):
    """The notes above the index table (indexnotes), from the settings of this run. ``alignment``: the
    alignment file."""
    m = indexnotes.m
    feet = ' / '.join(indexpage.group_heading(f) for f in FEET)
    newton = ' / '.join(indexpage.newton_heading(r) for r in NEWTON_REFS)
    refs = '; '.join(f'<i>{figures.NEWTON_LABELS[r]}</i>: {NEWTON_DESCRIPTIONS[r]}' for r in NEWTON_REFS)
    acc = f"insole IMU {m('|<i>a</i>|·<i>g</i>')} vs Xsens foot {m('|<i>a</i> + <i>g</i><i>ẑ</i>|')}"
    removed = m('1 − (1 − NCC<sub>with</sub>) / (1 − NCC<sub>without</sub>)')
    sensor = 'low-passed like the Xsens position, with the shared native-step empirical matching kernel' if S.MATCH_REFERENCE else 'as read'
    sections = [
        indexnotes.section('Column groups', f'{feet} · {newton} (validation)', [
            f'<b>{feet}</b>: {acc}, per foot.{indexpage.foot_channels_html("Xsens")} Before: the authors’ sync '
            'points, time axis repaired: the insole file put on its time axis by its time column (the rows missing '
            'from the file, which the official parser '
            'closes up, a bug, back in their place and linearly interpolated, as it fills empty cells), mapped by the '
            'straight line through the sync.csv start and stop (taken to the same instants) as the official '
            'preprocess.py maps them, extrapolated outside the released window. After: corrected.',
            f"<b>{newton}</b>: Newton’s second law at the centre of mass, "
            f"{m('<i>F</i><sub>L</sub> + <i>F</i><sub>R</sub>')} (N/kg) vs {m('<i>g</i> + <i>a<sub>z</sub></i>')} "
            f'of each reference ({refs}), on common released/corrected support with native recording '
            'guards from reporting.edge_guard_s and original observations. Each foot’s correction is '
            'applied to its force and nothing is fitted, so the change is an independent check of the foot '
            'corrections. In flights (both insoles unloaded, free fall: g + a_z = 0) the de Leva centre of mass is '
            'the closer to 0.']),
        indexnotes.breaks_section('insole', 'row', [
            'Candidates: ' + indexnotes.split_tests_text()[0].lower() + indexnotes.split_tests_text()[1:],
            indexnotes.merge_text('A candidate'),
            'The foot is aligned without and with the candidates left; they are breakpoints when they remove at least '
            f'{S.MIN_MISFIT_REMOVED:.0%} of the misfit without them, {removed}. A drift is taken up by the rates in '
            'either, a step only by the segments.']),
        indexnotes.offset_rate_section(
            'Xsens', 'insole', 'an insole sample at <i>t</i> (its time as aligned by the authors)',
            'The rate is a correction of the clock rate the authors’ alignment implies. '
            'The index midpoint uses the insole file’s segment bounds, excluding virtual fitting padding.',
            inactive='retains its own entering integer-lag shift, composed with the official affine map'),
        indexnotes.ncc_section(
            indexnotes.reporting_window(), [f'The insole side {sensor}.'],
            before='as aligned by the authors'),
        indexnotes.ncc_delta_section(S.NCC_MAX_GAP_S),
        indexnotes.margin_section(),
        indexnotes.rms_section(f'RMS of {indexpage.fitted_difference_html("Xsens")} in m/s², insole {sensor}, '
                               'over the same rows as the NCC.'),
        indexnotes.section('Not audited', f'{len(skipped)} takes without all three files', skipped),
    ]
    return indexnotes.notes_html('UnderPressure alignment audit', n_takes, out_dir, alignment, sections)


def write_index(out_dir, results, skipped, alignment):
    """<out-dir>/index.html: the notes and per take a group of rows, one per segment (indexpage.index_cells())."""
    order = lambda r: (int(re.sub(r'\D', '', r[0].split('/')[0]) or 0), r[0])            # S1, S2, ..., S10
    table = [(indexpage.index_cells(name, trial, summary), None) for name, trial, summary in sorted(results, key=order)]
    indexpage.write_index(out_dir, 'UnderPressure alignment audit',
                          index_notes(len(results), skipped, out_dir, alignment), indexpage.index_columns(), table)


ALIGNMENT_FILE_DESCRIPTION = ('UnderPressure time alignment of the Moticon insoles to the Xsens recording, per take '
                              'and foot: all it takes to build the corrected data (see model), and the numbers of '
                              'the audit for analysis.')
# How to build the corrected data from the raw files, as written to the alignment file.
ALIGNMENT_MODEL = {
    'time_axis': 'the insole frames: row r of moticon.txt/<take>.txt is at frame round((time[r] - time[0]) * '
                 'fps_insole). The official parser takes the rows as the frames instead, which closes up the rows '
                 'missing from the file (a bug). The frames no row lands on have no data (frames_put_back, per gap: '
                 'row, the first row of the file after it; frame, that row\'s frame; frames, how many frames before '
                 'it no row lands on): leave them empty or interpolate them (the audit fills them linearly for '
                 'continuity and leaves them out of every fit and metric). n_frames_insole frames per side, both '
                 'insoles in one file (n_rows rows).',
    'official_map': 'the starting point, the authors\' alignment with the parser\'s bug fixed: Xsens frame = m0 + '
                    '(frame - i0) * (m1 - m0) / (i1 - i0), (m0, m1) the sync.csv start and stop of the mocap '
                    '(sync.mocap_frames), (i0, i1) those of the insole taken to its frames (sync_frames; sync_rows: '
                    'the rows of the file in sync.csv); official Xsens time t_off = Xsens frame / fps_xsens, from '
                    'the MVNX\'s first normal frame (the official parser drops the identity and two T-pose frames '
                    'before it). Extrapolated beyond the sync window.',
    **alignfile.model('Xsens', 'insole', 'the insole file'),
    'flags': alignfile.FLAGS,
    'correction': 'a sample at insole frame f of segment j (start_frame <= f < end_frame) belongs at Xsens time '
                  't = xsens_time_s.intercept + xsens_time_s.per_frame * f (s, exact). The same line from the fitted '
                  'parameters: t = t_off - official_scale * offset_ms / 1000 - rate_ppm * 1e-6 * (t_off - centre_s), '
                  'official_scale = 1 + official_rate_ppm * 1e-6; offset_ms, centre_s and rate_ppm are those of '
                  'the segment (rate_ppm 0 where it is null: an inactive segment). Positive offset_ms: the insole is '
                  'late.',
    'resampling': 'to put an insole stream on the Xsens frames, interpolate each segment\'s samples at their '
                  'corrected times, within that segment only (never across a breakpoint), the frames put back '
                  'left out; Xsens frames no segment reaches have no data.',
    'rate_ppm': 'per segment, the rate of maximum NCC of the segment (a correction of the official map\'s), always '
                'used: each segment is fitted on its own; rate_plateau_width_ppm: the width of its plateau, its '
                'uncertainty (a short segment\'s is wide); clock_rate_ppm: the insole clock against Xsens in the '
                'segment, official_rate_ppm - rate_ppm; null: an inactive segment.',
    'active': 'false: uncomputable normalization, insufficient samples or undefined NCC (fit_status); no fitted '
              'local rate. Retains its own entering coarse shift and the official affine mapping. Weak but finite '
              'segments stay active with uncertainty flags; adjacent breakpoints are not retained.',
    'metrics': 'ncc: zero-lag NCC of the fitted insole acc/angvel channels vs their Xsens references at the insole IMU, '
               'officially aligned / corrected, on the common support recorded in reporting;  ncc_officially_aligned_by_part: officially aligned, over the rows inside / '
               'outside the sync window; rms: the residual RMS (m/s^2), officially aligned / corrected; '
               'ncc_peak_margin: the NCC peak over the best NCC at least correction.margin_exclude_ms away (small: '
               'another lag fits almost as well); candidates: the breakpoints the search proposed, whether each was '
               'merged (a drift: breakpoints.merge_max_step_ms, merge_max_ncc_loss), dropped by the '
               'identifiability gate (selection_comparisons stage identifiability), re-accepted beside the '
               'other foot\'s unpaired confirmed breakpoint (stage reaccept), the misfit 1 - NCC the '
               'others remove (null: none left) and whether they were kept; '
               'empty_cell_fraction: the fraction of frames the '
               'official parser fills (empty cells); newton_ncc: per Newton reference (newton_references), the NCC of '
               'the insole force sum vs g + a_z, officially aligned / corrected (each foot\'s correction applied to '
               'its force).',
}


def sources():
    """The original UnderPressure data and the authors' code (alignfile.source())."""
    return alignfile.source(
        'UnderPressure: Mourot et al. 2022, UnderPressure: Deep Learning for Foot Contact Detection, Ground Reaction '
        'Force Estimation and Footskate Cleanup, Computer Graphics Forum 41(8) (SCA 2022), DOI 10.1111/cgf.14635.',
        'direct download, no registration: https://files.inria.fr/UnderPressure/<subject>-insoles.rar and '
        '<subject>-mocap-mvnx.rar for S1 to S10 (the mocap-mvn and mocap-fbx archives are not needed); '
        'CC BY-NC-SA 4.0 (license.txt in each archive).',
        'one folder with each archive extracted into a folder of its own name: S1-insoles/S1/moticon.txt/<take>.txt, '
        'S1-insoles/S1/sync.csv/<take>.csv, S1-mocap-mvnx/S1/xsens.mvnx/<take>.mvnx, ...: pass it as DATA_DIR.',
        'github.com/InterDigitalInc/UnderPressure (parsing.py, preprocess.py). Not needed, and do not read the '
        'insole files with its parser where timing matters: it takes the rows as the frames and closes up the rows '
        'the file misses, which shifts everything after them (src/reconstruct.py places each row by its time stamp). '
        "Its sync.csv points are this file's starting point (model: official_map).")


def coverage():
    """Every stream of an UnderPressure take and what the audit did with it (alignfile.stream())."""
    s = alignfile.stream
    return [s('xsens.mvnx (Xsens MVN Link)', 'reference', 'the motion capture: the time base, t = frame / fps_xsens '
              "from the MVNX's first normal frame."),
            s('moticon.txt: the left insole columns', 'corrected',
              'the Moticon insole and its built-in IMU, one device and one clock: fitted on the IMU against the Xsens '
              'foot, starting from the authors\' sync points (sync.csv) with the parser\'s missing-rows bug fixed.'),
            s('moticon.txt: the right insole columns', 'corrected',
              'as the left: the two insoles are separate clocks (their sync.csv start frames differ), each foot its '
              'own correction.'),
            s('sync.csv', 'not corrected', "the authors' sync points: the audit's starting point (official_map), "
              'superseded by the correction.')]


def caveats(takes, skipped):
    """The caveats of the alignment file (alignfile.caveat()) from its ``takes`` and the takes not audited
    (``skipped``: 'take: why')."""
    pairs = [(f'{name} {f}', v) for name, t in takes.items() for f, v in t['feet'].items()]
    return ([alignfile.caveat('not audited', skipped, 'the dataset lacks one of its files (insole text, sync or '
                              'MVNX) for these takes.', 'no correction: leave them out or use them as released.'),
             alignfile.caveat('frames put back', [name for name, t in takes.items() if t['frames_put_back']],
                              "rows missing from the insole file (frames_put_back): the official parser closes them "
                              "up, which shifts everything after; here they come back as frames with no data.",
                              'leave those frames empty or interpolate them; they were left out of every fit.')]
            + alignfile.flag_caveats([(label, v['flags']) for label, v in pairs])
            + alignfile.segment_caveats(pairs))


def write_alignment(path, results, skipped, config):
    """``path``: one JSON file with all it takes to build the corrected data (ALIGNMENT_MODEL), the Newton
    references, the settings of the run (``config``, the YAML file) and per take its frames, sync points and
    frames put back, per foot the segments (frames, centre, offset and rate with their plateaus, the
    clock's rate, exact map to Xsens time), the official map's rate, the breakpoints and candidates and the
    metrics, and the Newton NCC per reference."""
    num, span = alignfile.num, alignfile.span

    def foot(s):
        segments = []
        for (a, b), k, (intercept, slope) in zip(s['insole_segs'], s['seg_index'], s['maps']):
            segments.append(dict(start_frame=int(a), end_frame=int(b), centre_s=num(s['centres_x'][k]),
                                 applied=True, entering_offset_ms=num(s.get('entering_offsets', s['offsets'])[k]),
                                 fallback=None if s['active'][k] else (
                                     'retain entering coarse shift and no fitted local rate; official affine map retained'),
                                 active=bool(s['active'][k]), fit_status=s['fit_status'][k],
                                 fine_samples=s['fine_samples'][k], rate_search=s['rate_search'][k], offset_ms=num(s['offsets'][k]),
                                 motion_evidence=(s.get('motion_evidence', [])[k]
                                                  if k < len(s.get('motion_evidence', [])) else {}),
                                 offset_plateau_ms=span(s['offset_spans'][k]), rate_ppm=num(s['rates'][k]),
                                 rate_plateau_ppm=span(s['rate_spans'][k]),
                                 rate_plateau_width_ppm=num(s['rate_widths'][k]),
                                 clock_rate_ppm=num(s['clock_rates'][k]),
                                 peak_ellipse=None if s['ellipses'][k] is None else dict(
                                     area_ms_ppm=num(s['ellipses'][k]['area']), tilt=num(s['ellipses'][k]['tilt'])),
                                 xsens_time_s=dict(intercept=num(intercept), per_frame=num(slope))))
        breakpoints = [dict(frame=int(a), xsens_time_s=num(ts), step_ms=num(step),
                           location=s.get('breakpoint_locations', [])[k] if k < len(s.get('breakpoint_locations', [])) else None)
                       for k, ((a, _), (ts, step)) in enumerate(zip(s['insole_segs'][1:], s['breakpoints']))]
        return dict(segments=segments, official_rate_ppm=num(s['official_rate']),
                    normalization=s.get('normalization'), motion_evidence=s.get('motion_evidence', []),
                    sync_frames=list(s['sync_frames']), breakpoints=breakpoints,
                    candidates=dict(xsens_time_s=[num(t) for t, _ in s['candidates']],
                                    step_ms=[num(d) for _, d in s['candidates']],
                                    merged=[t in s['merged'] for t, _ in s['candidates']],
                                    misfit_removed=num(s['misfit_removed']), kept=bool(s['keep'])),
                    ncc=dict(officially_aligned=num(s['ncc'][0]), corrected=num(s['ncc'][1])),
                    ncc_officially_aligned_by_part=dict(sync_window=num(s['ncc_window']),
                                                        extrapolated=num(s['ncc_extrapolated'])),
                    rms=dict(officially_aligned=num(s['rms'][0]), corrected=num(s['rms'][1])),
                    ncc_peak_margin=num(s['margin']), flags=alignfile.pair_flags(s),
                    empty_cell_fraction=num(s['empty_frac']),
                    **alignfile.channel_nccs_json(s))

    takes = {}
    for name, _, s in sorted(results, key=lambda r: (int(re.sub(r'\D', '', r[0].split('/')[0]) or 0), r[0])):
        takes[name] = dict(
            weight_kg=s['weight_kg'], sex=s['sex'], fps_insole=num(s['fps_insole']), fps_xsens=num(s['fps_xsens']),
            n_rows=int(s['n_rows']), n_frames_insole=int(s['n_frames_insole']), n_frames_xsens=int(s['n_frames_xsens']),
            sync=dict(mocap_frames=list(s['sync_rows']['mocap']),
                      **{f'{key}_rows': list(s['sync_rows'][key]) for key in ('left_insole', 'right_insole')}),
            sync_window_s=[num(x) for x in s['window_s']],
            frames_put_back=[dict(row=r, frame=f, frames=g) for r, f, g in s['gaps']],
            feet={f: foot(s[f]) for f in FEET},
            newton_ncc={ref: dict(officially_aligned=num(s['Newton'][ref][0]), corrected=num(s['Newton'][ref][1]))
                        for ref in NEWTON_REFS})
    alignfile.add_reporting(takes, results)
    alignfile.write(path, config, sources(), coverage(), caveats(takes, skipped), description=ALIGNMENT_FILE_DESCRIPTION,
                    model=ALIGNMENT_MODEL,
                    newton_references=NEWTON_DESCRIPTIONS, takes=takes)


def misfit_text(summary):
    """Explain an undefined comparison without presenting it as measured improvement."""
    removed = summary['misfit_removed']
    if removed is None:
        return ''
    if np.isfinite(removed):
        return f' misfit removed {removed:.1%}'
    comparisons = summary.get('decision_metrics', {}).get('selection_comparisons', [])
    check = next((c for c in reversed(comparisons) if c['stage'] == 'misfit'), {})
    reason = check.get('status', 'undefined common NCC')
    return f' misfit not comparable ({reason}); current segments retained'


def print_summary(results):
    """The takes with candidate breakpoints and with breakpoints, per foot; the medians of the NCC as
    officially aligned and corrected, the Newton check's, and over the takes without breakpoints, the clock
    rates and the rate plateau widths."""
    print('\n' + '=' * 100)
    flagged = sorted((r for r in results if any(r[2][f]['candidates'] for f in FEET)), key=lambda r: r[0])
    print(f'Breakpoints in {sum(any(r[2][f]["keep"] for f in FEET) for r in results)}/{len(results)} takes '
          + ', '.join(f'({figures.PAIR_LABELS[f]}: {sum(r[2][f]["keep"] for r in results)})' for f in FEET)
          + f'; candidates in {len(flagged)}:')
    for name, _, s in flagged:
        parts = [f'{figures.PAIR_LABELS[f]} ' + ', '.join(f'{ts:.2f} s' + (' merged' if ts in s[f]['merged'] else '')
                                                          for ts, _ in s[f]['candidates'])
                 + misfit_text(s[f])
                 + (' KEPT' if s[f]['keep'] else '')
                 for f in FEET if s[f]['candidates']]
        print(f'  {name:36s} ' + '; '.join(parts))
    print('NCC as officially aligned -> corrected (medians): ' + ', '.join(
        figures.PAIR_LABELS[f] + ": " + reporting.cohort_text(s[f]["ncc"] for *_, s in results)
        for f in FEET))
    for ref in NEWTON_REFS:
        ncc = np.array([s['Newton'][ref] for *_, s in results])
        print(f'Newton ({figures.NEWTON_LABELS[ref]}): ' + reporting.cohort_text(ncc))
    one = {f: [s[f] for *_, s in results if len(s[f]['rates']) == 1] for f in FEET}
    clock = {f: [s['clock_rates'][0] for s in one[f]] for f in FEET}
    widths = {f: [s['rate_widths'][0] for s in one[f]] for f in FEET}
    print('Takes without breakpoints, clock rate (medians): '
          + ', '.join(f'{figures.PAIR_LABELS[f]} {np.nanmedian(clock[f]):.0f} ppm ({len(one[f])} takes)' for f in FEET)
          + '; rate plateau width (median, 90%): '
          + ', '.join(f'{figures.PAIR_LABELS[f]} {np.nanpercentile(widths[f], 50):.0f}, '
                      f'{np.nanpercentile(widths[f], 90):.0f} ppm' for f in FEET))
    print('=' * 100)
