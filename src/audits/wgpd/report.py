"""The outputs over all WearGait-PD takes: the index (notes and table), the alignment file and the summary printed at
the end."""

import numpy as np

from audit_core.evidence import positive_exclusion

from audit_core import reporting, alignfile, figures, fitting, indexnotes, indexpage

from . import settings as S
from .settings import FEET, FPS, NEWTON_DESCRIPTIONS, SIDE, WALKWAY, WALKWAY_LABELS
from .fit import INSOLES_MOVED, XSENS_MOVED
from .pages import aligned_how


ALIGNMENT_FILE = 'wgpd_alignment.json'
WALKWAY_COLUMNS = [f'{s} {c}' for s in ('L', 'R') for c in indexpage.NCC_COLUMNS]
SHARED_FLAGS = ', '.join(fitting.QUALITY_FLAG_NAMES)
SHARED_FLAGS_HTML = ', '.join(f'<i>{name}</i>' for name in fitting.QUALITY_FLAG_NAMES)


def all_flags(summary):
    """The take's flags and its feet's, as one line."""
    feet = [f'{figures.PAIR_LABELS[f]}: {", ".join(summary[f]["flags"])}' for f in FEET if summary[f]['flags']]
    return '; '.join(summary['take_flags'] + feet)


def index_notes(n_takes, skipped, out_dir, alignment):
    """The notes above the index table (indexnotes), from the settings of this run. ``alignment``: the
    alignment file."""
    m = indexnotes.m
    feet = ' / '.join(indexpage.group_heading(f) for f in FEET)
    newton = indexpage.newton_heading('lowerback')
    channels = ' and '.join({'acc': m('|<i>a</i>|') + ' (m/s², both with gravity)',
                             'angvel': m('|<i>ω</i>|') + ' (rad/s)'}[c] for c in S.FOOT_CHANNELS)
    scaled = (' Each channel is standardized on each side and scaled to the Xsens |a|’s standard deviation, '
              'so they weigh alike in the multichannel NCC and residual; each channel’s own NCC is on the '
              'take’s page and in the alignment file (ncc_channels).' if len(S.FOOT_CHANNELS) > 1 else '')
    by_reason = {}
    for name, reason in skipped:
        by_reason.setdefault(reason, []).append(name)
    sections = [
        indexnotes.section('Quality flags', 'advisory; shown under Checks and in the take page banner; a flag never '
                           'withholds a correction', [
            'The reference clock is the Xsens recording’s: it covers every take, while the walkway sees only '
            'the steps on the mat (the overground tasks, FreeWalk and Balance standing '
            'still).',
            f'Per-foot quality flags are {SHARED_FLAGS} (see Checks): another lag, typically a stride '
            'off, fits almost as well, the fit runs into its grid, the motion is weak or brief, or it does not fit. '
            'A flag is advisory: the fitted correction is still shown, '
            'exported and applied, and a quality-flagged foot stays in the column histograms. The manual negative '
            'controls are the separate exception, below. Check the page before timing-sensitive use.',
            'Xsens moved (under Flags): the two insoles are independent clocks, so a step at the same time and of '
            f'the same size in both feet (within {S.COMMON_MAX_DT_S:g} s and {S.COMMON_MAX_STEP_DIFF_MS:g} ms), or the '
            f'same offset (their mean beyond ±{S.COMMON_OFFSET_MS:g} ms, the feet within {S.COMMON_MAX_LR_MS:g} ms), has a '
            'shared cause: both insoles placed off together (the correction takes it up), or the Xsens clock off '
            'against them and the walkway (the reference itself is wrong: flagged). The walkway tells which: near 0 on '
            'the Xsens clock when the insoles moved, near 0 on the insoles’ clock as released when the Xsens did '
            f'(within {S.WX_MAX_OFFSET_MS:g} ms; a step by the walkway’s pass-by-pass offsets either side). The '
            'other verdicts are in the alignment file.']),
        indexnotes.section('Column groups', f'{feet} · walkway on the Xsens clock · {newton} (validation) · '
                                            'walkway (validation)', [
            f'<b>{feet}</b>: the insole IMU (under the midfoot) vs the Xsens DorsalFoot IMU (on the dorsum of the '
            f'midfoot), per foot, fitted on {channels}, {aligned_how()}.{scaled} The corrected insole is on the '
            'Xsens clock.',
            '<b>Walkway on the Xsens clock</b>, the alignment of the walkway to the insoles (as corrected: on the '
            'Xsens clock), the same columns as a foot (no breakpoints): the walkway is one device, one clock, so '
            'one Offset (ms, positive: the walkway is late) and Rate (ppm) per take, fitted by both feet’s '
            'walkway pressures against their corrected forces (a multichannel NCC, each side standardized; RMS in '
            'those units). Normalization and all scores retain original walkway and insole observation masks; '
            'force masks follow each foot’s correction, and reference queries exclude its own filter edges. '
            'Pass/window NCC requires the configured minimum actual paired samples at each lag. '
            'The fit uses frames where both feet are on their passes over the mat (from the foot’s '
            f'first contact to its last; contacts more than {S.WALKWAY_PASS_GAP_S:g} s apart start a new pass; off the '
            f'mat it reads 0 whatever the foot does); the shift searched within ±{S.WX_MAX_SHIFT_STRIDE:g} of '
            'the take’s stride period (under half a stride, so a stride alias lies beyond it; the period from '
            'the autocorrelation of the Xsens DorsalFoot |ω|, within '
            f'{S.STRIDE_RANGE_S[0]:g}-{S.STRIDE_RANGE_S[1]:g} s), or ±{S.WX_MAX_SHIFT_S:g} s without a periodic '
            'gait. NCC before: at the released time (offset 0). A small NCC margin: a stride alias fits '
            'almost as well. It includes the force-vs-pressure waveform’s phase difference. By the '
            'TTL that starts the Xsens the two stay close: this is a check, not a correction (the '
            'alignment file gives the walkway none). On the take’s page and in the alignment file: the '
            'pass-by-pass offsets, the rate plateau and the time on the mat; the walkway validation columns '
            'give each foot’s zero-lag walkway NCC as released / corrected.',
            f'<b>{newton}</b>: Newton’s second law at the centre of mass, '
            f"{m('<i>F</i><sub>L</sub> + <i>F</i><sub>R</sub>')} (N/kg) vs {m('<i>g</i> + <i>a<sub>z</sub></i>')} of "
            f'{NEWTON_DESCRIPTIONS["lowerback"]}, low-passed at {S.NCC_LP_HZ:g} Hz. Each foot’s correction is '
            'applied to its force and nothing is fitted, so the change is an independent check of the foot '
            'corrections; validation only, not flagged.',
            '<b>Walkway</b>: per foot, the insole’s total force vs the walkway’s foot pressure (a.u.), both '
            f'{S.NCC_LP_HZ:g} Hz low-passed, per pass over the mat from the foot’s first contact to its last '
            '(off the mat the walkway reads 0 whatever the foot does); the force moved by its foot’s correction, '
            'nothing fitted. Validation only, not flagged: the walkway is independent of the insole IMU fit.']),
        indexnotes.section('Takes', f'{n_takes} audited; {len(skipped)} not', [
            'Version 1 and Version 2 (session after the ID); the Version 2 files byte-identical to the Version 1 '
            'file of the same participant and task (all session 1 files) are not repeated.']
            + [f'Not audited, {reason}: {", ".join(sorted(names))}' for reason, names in sorted(by_reason.items())]),
        indexnotes.section('Time base', f'{m("<i>t</i> = frame / 100")} from the first row, every stream', [
            'All streams are on one 100 Hz grid (the Time column, checked): the walkway’s frames, the Xsens '
            'started by its TTL, the insole rows placed there by the authors: NaN rows before / after the recording '
            'and for dropped samples (insole gaps), left out of every fit and metric.',
            f'Xsens samples beyond the sensor’s range (|a| > {S.XSENS_MAX_ACC:g} m/s² or |ω| > '
            f'{S.XSENS_MAX_GYR:g} rad/s: data errors) are left out with {S.XSENS_ERROR_MARGIN_S:g} s either side '
            '(shaded gray on the page; counted in the alignment file).']),
        indexnotes.breaks_section('insole'),
        indexnotes.offset_rate_section('Xsens', 'insole', rate_note='The released data have a per-site constant '
                                       'removed and no rate.'),
        indexnotes.ncc_section(indexnotes.reporting_window()),
        indexnotes.ncc_delta_section(S.NCC_MAX_GAP_S),
        indexnotes.margin_section(),
        indexnotes.rms_section(
            'RMS of the fitted channels’ difference (insole minus Xsens'
            + (', each standardized and scaled to the Xsens |a|’s standard deviation' if len(S.FOOT_CHANNELS) > 1
               else '') + ') in m/s², over the same frames as the NCC.'),
        indexnotes.section('Flags', 'only what is plainly wrong; an empty cell is a take with nothing to look at', [
            'Per foot, shared quality flags are advisory; the correction is still applied: '
            f'{SHARED_FLAGS_HTML} (see Quality flags); <i>shank IMUs out of sync</i>: the two Xsens IMUs on its shank '
            f'(LatShank, Ankle), one rigid segment, whose |ω| lag is more than {S.SYNC_MAX_DEV_MS:g} ms from its '
            f'dataset baseline ({S.SYNC_BASELINE_MS:g} ms) with an NCC of at least {S.SYNC_MIN_NCC:g}.',
            f'Per take: <i>walkway disagrees</i> (its NCC drops by more than {S.QUALITY_WALKWAY_DROP:g} after the '
            f'correction, from at least {S.QUALITY_WALKWAY_MIN_NCC:g}); <i>Xsens spliced</i> (at least '
            f'{S.SPLICE_MIN_SENSORS} of the 13 sites’ orientation jumps by more than {S.SPLICE_MIN_DEG:g}° '
            'against their own increment over the sample, OriInc, in one frame: samples lost and the stream joined up; '
            'dotted lines on the page); <i>the Xsens moved</i> (see Quality flags); <i>known wrong correction</i> '
            '(manually identified negative controls; device attribution is undetermined).',
            'What was left out of the fits (insole gaps, Xsens range errors, Xsens holes) is in the alignment file '
            'and shaded on the take’s page.']),
    ]
    return indexnotes.notes_html('WearGait-PD alignment audit', n_takes, out_dir, alignment, sections)


def write_index(out_dir, results, skipped, alignment):
    """<out-dir>/index.html: the notes, then the sortable table in a box that scrolls on its own: per take a
    group of rows, one per segment, the cells of the whole take merged over them. The columns of
    indexpage.index_columns() (its Trial column the take's site and group), the walkway on the Xsens clock, the
    Newton check, the walkway validation, then the take's flags."""
    columns = indexpage.index_columns()
    columns[0] = ('', ['Take', 'Site'])
    newton = columns.pop(3)
    foot_columns = columns[1][1]
    # the walkway on the Xsens clock is a correction like a foot's: the same columns, right after the feet
    columns.append(('Walkway on the Xsens clock', foot_columns))
    columns.append(newton)
    columns.append(('Walkway (validation)', WALKWAY_COLUMNS))
    columns.append(('Checks', ['Flags']))

    def cells_of(name, info, summary):
        """Known-wrong controls stay in the table but outside column histograms."""
        ncc = indexpage.ncc_cells
        cells = indexpage.index_cells(name, f'{info["site"]}, {info["group"]}', summary)
        cells = [c if isinstance(c, list) or c not in ('nan', 'nan%') else '' for c in cells]
        newton = cells[2 + 2 * len(foot_columns):]
        cells = cells[:2 + 2 * len(foot_columns)]
        wx = summary['walkway_xsens']
        fit = wx and wx['xsens']
        if fit:
            (r0, r1) = fit['rms']
            offset = indexpage.offset_cell(fit['offset'], fit['rate'], fit['centre'], fit['midpoint'])
            cells += (['0', [''], [offset], [f'{fit["rate"]:.0f}']] + ncc(*fit['ncc'], metric=fit.get('reporting', {}).get('pair'))
                      + [f'{fit["margin"]:.2f}', *indexpage.rms_cells(r0, r1)])
        else:
            cells += [''] * len(foot_columns)
        cells += newton
        reporting = summary.get('reporting', {})
        for foot in FEET:
            key = WALKWAY[foot]
            cells += ncc(*summary['walkway'][key], metric=reporting.get(f'checks.{key}.pair'))
        cells += [all_flags(summary)]
        return cells, [bool(positive_exclusion(summary))] * len(cells)

    excluded = [name for name, _, summary in results if positive_exclusion(summary)]
    excluded_pairs = sum(1 for name, _, summary in results if positive_exclusion(summary)
                         for key, metric in reporting.collect(summary.get('reporting', {})).items()
                         if key.endswith(('L_Foot.pair', 'R_Foot.pair')) and metric.get('kind') == 'paired')
    cohort_note = ('<p>Quality statistics and column histograms exclude the known-wrong controls: '
                   + ', '.join(excluded) + f' ({len(excluded)} takes; {excluded_pairs} foot pairs). '
                   'Their individual results remain in the table.</p>') if excluded else ''
    cohort_note += '<p>' + reporting.foot_summary_text({name: s for name, _, s in results}) + '</p>'
    table = [cells_of(name, info, summary) for name, info, summary in sorted(results, key=lambda r: r[0])]
    indexpage.write_index(out_dir, 'WearGait-PD alignment audit',
                          index_notes(len(results), skipped, out_dir, alignment) + cohort_note, columns, table)


ALIGNMENT_MODEL = {
    'time': "t = frame / 100 in s, frame 0 = the first row of the take's CSV: every stream of a take is on one "
            "100 Hz grid (the Time column). The reference clock is the Xsens recording's: the corrected insole is "
            "on it; the walkway's own offset and rate on it are under checks.walkway_xsens.",
    **alignfile.model('Xsens', 'insole'),
    'channels': "a foot's acc and gyro come from one insole IMU, one clock: the correction applies to every column "
                'of that insole (acc, gyro, pressures, total force, CoP), fitted on the channels in '
                "settings.methods.foot_channels; ncc_channels: each channel's own NCC, released / corrected.",
    'resampling': "to put an insole on the walkway frames, interpolate each segment's samples at their corrected "
                  'times, within that segment only (never across a breakpoint), the gap frames left out; frames no '
                  'segment reaches have no data (a negative step loses that time; do not fill it in); where two '
                  'segments reach the same frames (a positive step) the later one is used.',
    'insole_gaps': 'per foot, the runs of NaN rows inside the insole recording (frame, n_frames): dropped samples, '
                   'left out of the fits.',
    'native_units': "the feet whose insole acc / gyro are in Moticon's g / deg/s instead of m/s^2 / rad/s in this "
                    'take (converted for the fit).',
    'xsens_error_counts': "the number of Xsens frames beyond the sensor's range (data errors: |acc| above "
                          'xsens.max_acc or |gyro| above xsens.max_gyro), each left out with xsens.error_margin_s '
                          'either side: per foot (L, R) its DorsalFoot, and the LowerBack FreeAcc_U.',
    'xsens_continuity': "the Xsens recording's holes (frame, n_frames: every site NaN inside the recording), "
                        'splices (frames where at least xsens.splice_min_sensors sites\' orientation jumps against '
                        'their own increment OriInc: samples lost and the stream joined up) and its last frame.',
    'stream_ends': "per foot, the insole's first and last sample as released (t) and corrected (t').",
    'metrics': 'ncc: zero-lag NCC of the fitted channels, released / corrected; ncc_peak_margin: the NCC peak over '
               'the best NCC at least correction.margin_exclude_ms away (small: another lag fits almost as well); '
               'rms: the residual RMS, released / corrected; checks: per take the NCC released / corrected of the '
               'Newton check (lowerback: the force sum vs g + LowerBack FreeAcc_U, 10 Hz low-pass) and of the '
               'walkway checks (walkway_L / walkway_R: the insole force vs the walkway foot pressure per pass over the '
               'mat, first to last contact, zero lag); shank_sync: per foot the two Xsens IMUs on its shank, the lag '
               'of the LatShank vs the Ankle |w| (the LatShank late), its deviation from its baseline '
               '(settings.shank_sync) and its NCC; null where unavailable.',
    'walkway_xsens': 'the walkway on the Xsens clock (a check, not a correction), one device: one offset '
                     '(positive: the walkway is late) at centre_s and one rate per take, fitted by both feet\'s '
                     'walkway foot pressures (on the frames where both are on their passes over the mat, cover_s) '
                     'against the corrected insole forces, with the NCC and its peak margin (small: a stride alias); '
                     "released: the same against the forces as released (the walkway on the insoles' clock), only "
                     'with a common offset of both feet (it attributes that; null otherwise); passes: '
                     'per pass over the mat (5 s windows) its centre, offset and NCC, with original observation '
                     'support and minimum paired coverage checked at the evaluated lag; stride_s: the take\'s stride '
                     'period (null: no periodic gait) and max_shift_s the shift search range from it '
                     '(settings.walkway_xsens). It includes the force-vs-pressure waveform\'s phase difference.',
    'flags': alignfile.FLAGS + ' Per foot and take. '
             "Known wrong correction: manually identified negative control; device attribution undetermined.",
    'status': 'per take, decided by the audit: every fitted correction is applied. Quality flags are advisory '
              f'({SHARED_FLAGS}); they never withhold a correction. '
              'common_mode: what both feet share (steps at the same time and of the same size, or the same large '
              'offset), with the verdict of the walkway on which side moved (attribution).',
}


def sources():
    """The original WearGait-PD data and the authors' code (alignfile.source())."""
    return alignfile.source(
        "WearGait-PD: Anderson et al. 2026, WearGait-PD: An Open-Access Wearables Dataset for Gait in Parkinson's "
        'Disease and Age-Matched Controls, Scientific Data 13:440; data Synapse syn52540892, DOI 10.7303/syn52540892.',
        'a Synapse account, then download; CC BY 4.0.',
        "the dataset's root, holding 'Version 1 (Cross-sectional)/' (and 'Version 2 (Longitudinal)/'): each take's "
        'file in this alignment file is relative to it. Pass it as DATA_DIR.',
        "Code/Quality Control/ in the release (MATLAB, QcAllData.m); the authors' import and alignment scripts are not "
        'published. Not needed.')


def coverage():
    """Every stream of a WearGait-PD take and what the audit did with it (alignfile.stream())."""
    s = alignfile.stream
    return [s('the Xsens MTw columns (13 sites)', 'reference',
              "the time base: the take CSV's rows, t = row / 100. The sensors stream through two base stations, "
              'whose mutual sync the vendor does not test: the audit checks each leg\'s two shank sensors against '
              'each other and the orientations for splices (lost samples joined up), and flags what it finds.'),
            *[s(f'{SIDE[f]}insole:Acc/Gyr_X/Y/Z, {SIDE[f]}Pressure1..16, {SIDE[f]}TotalForce, {SIDE[f]}CoP_X/Y',
                'corrected', 'the Moticon insole and its built-in IMU, one device and one clock per foot: fitted on '
                "the IMU against the Xsens DorsalFoot sensor of that foot (the authors' release already removed each "
                'site\'s constant delay; a per-take variable residual and some large offsets remain).') for f in FEET],
            s('the walkway columns (Walkway_X/Y, WalkwayPressureLevel, WalkwayFoot, L/R Foot Contact, L/R Foot '
              'Pressure)', 'checked',
              'the ProtoKinetics walkway starts the Xsens by a TTL pulse, so the two are close; the audit '
              'fits its one offset and rate per take on the Xsens clock (checks.walkway_xsens), reporting grid '
              'boundary flags and support diagnostics, to check which side moved in a common-mode event, and '
              'does not correct it.'),
            s('GeneralEvent, ClinicalEvent, Location', 'not corrected',
              "the authors' manual annotations from the videos, resampled to the take's rows; not audited.")]


def caveats(takes, skipped):
    """The caveats of the alignment file (alignfile.caveat()) from its ``takes`` and the takes not audited
    (``skipped``: (take, why))."""
    used = [(f'{name} {f}', v) for name, t in takes.items() for f, v in t['feet'].items() if 'segments' in v]
    verdicts = [(name, a['verdict']) for name, t in takes.items() for a in t['status']['attribution']]
    return [alignfile.caveat('not audited', [f'{name}: {why}' for name, why in skipped],
                             'the take lacks the insole columns or the DorsalFoot Xsens, or has too little data.',
                             'no correction: leave it out or use it as released.'),
            alignfile.caveat('the Xsens moved', [name for name, v in verdicts if v == XSENS_MOVED],
                             'an offset or step both insoles share, which the walkway attributes to the Xsens: the '
                             'reference clock itself moved against the insoles and the walkway. The corrected insoles '
                             'follow the Xsens.', 'when the walkway matters, check its offset on the Xsens clock '
                             '(checks.walkway_xsens) before combining it with the corrected insoles.'),
            alignfile.caveat('common mode not attributed', [name for name, v in verdicts
                                                            if v not in (XSENS_MOVED, INSOLES_MOVED)],
                             'an offset or step both insoles share that the walkway could not attribute (too little of '
                             'the take on the mat, or unclear).', 'the corrections still hold against the Xsens; the '
                             'walkway is the uncertain side.'),
            alignfile.caveat('Xsens splices', [name for name, t in takes.items() if t['xsens_continuity']['splices']],
                             'samples lost from the Xsens stream and the stream joined up (xsens_continuity.splices): '
                             'the reference clock jumps there.', 'treat the take\'s timing as broken at the splice.'),
            alignfile.caveat('shank IMUs out of sync', [label for label, v in used
                                                        if any(x.startswith('shank IMUs') for x in v['flags'])],
                             "the leg's two Xsens shank sensors are out of step with each other: one sensor's samples "
                             'slipped (the base stations\' sync).', "check that leg's Xsens before using it."),
            alignfile.caveat('insole gaps over 50 ms', [name for name, t in takes.items()
                                                        if any(g['n_frames'] > 5 for side in t['insole_gaps'].values()
                                                               for g in side)],
                             'runs of more than 5 rows inside the insole recording without insole data (dropped '
                             'samples; insole_gaps). Single dropped rows are not listed.',
                             'leave the gap rows empty or interpolate them; they were left out of every fit.'),
            alignfile.caveat('known wrong correction',
                             [name for name, t in takes.items()
                              if any('known wrong correction' in f for f in t['flags'])],
                             'manually identified wrong correction, retained as a negative control; '
                             'which device caused the discrepancy is undetermined.',
                             'inspect the data and independent checks; do not use this correction as timing truth.'),
            ] + alignfile.flag_caveats([(label, v['flags']) for label, v in used]) + alignfile.segment_caveats(used)


def write_alignment(path, results, skipped, config):
    """``path``: one JSON file with all it takes to build the aligned data (ALIGNMENT_MODEL), the settings of
    the run (``config``, the YAML file) and per take its frames, source file, gaps, Xsens error frames and
    flags, per foot the segments (frames, centre, offset and rate with their plateaus), the breakpoints and
    the metrics, and the checks' NCC; the takes not audited with their reason."""
    num, span, ncc = alignfile.num, alignfile.span, alignfile.ncc

    def foot(s):
        e = s['ends']
        return dict(**alignfile.pair_json(s, FPS), flags=list(s['flags']),
                    stream_ends=dict(first_sample_released_s=e['first_released_s'], first_sample_s=e['first_s'],
                                     last_sample_released_s=e['last_released_s'], last_sample_s=e['last_s']))

    def walkway_xsens(w):
        if w is None:
            return None
        fit = lambda f: None if f is None else dict(
            offset_ms=num(f['offset']), centre_s=num(f['centre']), rate_ppm=num(f['rate']),
            rate_plateau_ppm=span(f['rate_span']), offset_plateau_ms=span(f['offset_span']),
            flags=f['flags'], fit_status=f['fit_status'], fine_samples=f['fine_samples'], rate_search=f['rate_search'],
            ncc=ncc(f['ncc']), ncc_peak_margin=num(f['margin']))
        return dict(cover_s=num(w['cover_s']), stride_s=None if w['stride_s'] is None else num(w['stride_s']),
                    max_shift_s=num(w['max_shift_s']), xsens=fit(w['xsens']), released=fit(w['released']),
                    passes=[dict(centre_s=num(t), offset_ms=num(lag), ncc=num(r)) for t, lag, r in w['passes']])

    sync = lambda x: None if x is None else dict(lag_ms=num(x['lag']), deviation_ms=num(x['deviation']),
                                                 ncc=num(x['ncc']))
    takes = {}
    for name, info, s in sorted(results, key=lambda r: r[0]):
        st, cont = s['status'], s['continuity']
        takes[name] = dict(info, n_frames=int(s['n_frames']), weight_kg=s['weight_kg'],
                           native_units=s['native_units'],
                           insole_gaps={side: [dict(frame=int(a), n_frames=int(k)) for a, k in g]
                                        for side, g in s['insole_gaps'].items()},
                           xsens_error_counts=s['xsens_errors'],
                           xsens_continuity=dict(holes=[dict(frame=int(a), n_frames=int(k)) for a, k in cont['holes']],
                                                 splices=[int(i) for i in cont['splices']], last_frame=cont['end_frame']),
                           flags=s['take_flags'],
                           **({'review_verdict': s['review_verdict']} if 'review_verdict' in s else {}),
                           status=dict(label=st['label'],
                                       common_mode=dict(offset_ms=num(st['common']['offset']),
                                                        steps=[dict(time_s=num(ts), step_ms=num(d))
                                                               for ts, d in st['common']['steps']]),
                                       attribution=[dict(event=e, verdict=v) for e, v in st['attribution']]),
                           feet={f: foot(s[f]) for f in FEET},
                           checks={'lowerback': ncc(s['Newton']['lowerback'])}
                           | {key: ncc(v) for key, v in s['walkway'].items()}
                           | {'walkway_xsens': walkway_xsens(s['walkway_xsens']),
                              'shank_sync': {f: sync(s['shank_sync'][f]) for f in FEET}})
    alignfile.add_reporting(takes, results)
    alignfile.write(path, config, sources(), coverage(), caveats(takes, skipped),
                    description='WearGait-PD time alignment of the Moticon insoles to the Xsens DorsalFoot IMUs (on '
                                "the Xsens recording's clock), per take and foot: all it takes to build the aligned "
                                'insole data (see model), with the walkway on the same clock.',
                    model=ALIGNMENT_MODEL,
                    streams={f: f'{SIDE[f]}insole:Acc/Gyr_X/Y/Z, {SIDE[f]}Pressure1..16, {SIDE[f]}TotalForce, '
                                f'{SIDE[f]}CoP_X/Y' for f in FEET},
                    newton_references=NEWTON_DESCRIPTIONS, not_audited=dict(skipped), takes=takes)


def print_summary(results, skipped):
    """The takes audited and not (by reason); the status counts and flagged takes; per foot (its applied
    corrections) the offsets, the rates of the takes without breakpoints and the NCC; the checks'
    NCC; the walkway on the Xsens clock; the takes with breakpoints and the flagged takes."""
    q = lambda v: ' / '.join(f'{x:.1f}' for x in np.nanpercentile(v, (5, 50, 95))) if len(v) else '-'
    print('\n' + '=' * 100)
    reasons = {}
    for _, reason in skipped:
        reasons[reason] = reasons.get(reason, 0) + 1
    print(f'Audited {len(results)} takes; not audited {len(skipped)}'
          + ''.join(f'; {k} {reason}' for reason, k in sorted(reasons.items())))
    labels = {}
    for *_, s in results:
        labels[s['status']['label']] = labels.get(s['status']['label'], 0) + 1
    print('Status: ' + ', '.join(f'{k} {v}' for k, v in sorted(labels.items())))
    quality = [row for row in results if not positive_exclusion(row[-1])]
    print(f'Quality statistics: {len(quality)} takes; excluded {len(results)-len(quality)} known-wrong controls')
    for f in FEET if quality else ():
        used = [s for *_, s in quality]
        if not used:
            continue
        main = [s[f]['offsets'][int(np.argmax([b - a for a, b in s[f]['segs']]))] for s in used]
        one = [s[f]['rates'][0] for s in used if len(s[f]['rates']) == 1 and np.isfinite(s[f]['rates'][0])]
        ncc = np.array([s[f]['ncc'] for s in used])
        print(f'{figures.PAIR_LABELS[f]} ({len(used)} corrected): offset (longest segment) 5/50/95% {q(main)} ms, '
              f'|offset| > 50 ms in {int((np.abs(main) > 50).sum())}; rate (no breakpoint) 5/50/95% {q(one)} ppm; '
              f'{reporting.cohort_text(ncc)}; breakpoints in '
              f'{sum(bool(s[f]["breakpoints"]) for s in used)} takes')
    for label, get in [('Newton (L4/L5 IMU)', lambda s: s['Newton']['lowerback'])] + [
            (WALKWAY_LABELS[k], lambda s, k=k: s['walkway'][k]) for k in WALKWAY_LABELS]:
        v = np.array([get(s) for *_, s in quality], float).reshape(-1, 2)
        print(label + ': ' + reporting.cohort_text(v))
    fits = [s['walkway_xsens']['xsens'] for *_, s in quality
            if s['status']['label'] == 'corrected' and s['walkway_xsens'] and s['walkway_xsens']['xsens']]
    if fits:
        print(f'Walkway on the Xsens clock ({len(fits)} corrected takes): offset 5/50/95% '
              f'{q([f["offset"] for f in fits])} ms, rate {q([f["rate"] for f in fits])} ppm')
    for name, _, s in sorted(results, key=lambda r: r[0]):
        parts = [f'{figures.PAIR_LABELS[f]} '
                 + ', '.join(f'{ts:.2f} s {step:.0f} ms'
                             for ts, step in zip(s[f]['cut_times'], fitting.breakpoint_steps(s[f])))
                 for f in FEET if s[f]['breakpoints']]
        if parts:
            print(f'  breakpoints {name:28s} ' + '; '.join(parts))
    flagged = [(name, s) for name, _, s in sorted(results, key=lambda r: r[0]) if all_flags(s)]
    print(f'Flagged: {len(flagged)} takes')
    for name, s in flagged:
        print(f'  {name:28s} {all_flags(s)}')
    print('=' * 100)
