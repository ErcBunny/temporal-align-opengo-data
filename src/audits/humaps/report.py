"""The outputs over all HUMAPS-4D takes: the index (notes and table), the alignment file and the summary printed at the
end."""

import numpy as np

from audit_core import alignfile, figures, fitting, indexnotes, indexpage

from . import settings as S
from .settings import FEET, FOOT_COLUMNS, NEWTON_DESCRIPTIONS, NEWTON_LABELS
from .data import SENSOR_FILES, file_results
from .signals import sensor_fps
from .pages import withheld_text


def index_notes(n_takes, out_dir, alignment):
    """The notes above the index table (indexnotes), from the settings of this run. ``alignment``: the
    alignment file."""
    m = indexnotes.m
    sensor = 'smoothed like OMC' if S.MATCH_OMC else 'as released'
    newton = ' / '.join(indexpage.newton_heading(r) for r in S.NEWTON_REFS)
    refs = '; '.join(f'<i>{NEWTON_LABELS[r]}</i>: {NEWTON_DESCRIPTIONS[r]}' for r in S.NEWTON_REFS)
    feet = ' / '.join(indexpage.group_heading(f) for f in FEET)
    sites = ' / '.join(indexpage.group_heading(s) for s in S.IMU_SITES)
    acc = f"insole IMU {m('|<i>a</i>|·<i>g</i>')} vs OMC foot {m('|<i>a</i> + <i>g</i><i>ẑ</i>|')}"
    site_acc = f"sensor {m('|<i>a</i>|·<i>g</i>')} vs OMC {m('|<i>a</i> + <i>g</i><i>ẑ</i>|')}"
    sections = [
        indexnotes.section('Column groups', f'{feet} · {newton} (validation) · {sites}', [
            f'<b>{feet}</b>: {acc}, per foot, the OMC point {S.FOOT_SOLE_M * 100:g} cm along the sole from the ball '
            'of the foot (ToeBase), at its height and fixed to the foot (the sole direction from the frames where '
            'the foot stands flat and still); near the insole IMU, which the paper draws under the forefoot.'
            + indexpage.foot_channels_html('OMC'),
            f"<b>{newton}</b>: Newton’s second law at the centre of mass, "
            f"{m('<i>F</i><sub>L</sub> + <i>F</i><sub>R</sub>')} (N/kg) vs {m('<i>g</i> + <i>a<sub>z</sub></i>')} "
            f'of each OMC reference ({refs}). Each foot’s correction is applied to its force and nothing is '
            'fitted, so the change is an independent check of the foot corrections.',
            f'<b>{sites}</b>: {site_acc}, per Delsys IMU site (magnitude only: the raw Delsys acc is in the sensor '
            'frame and clipped at ±2 g per axis), the point partway along the sensor’s limb segment. A wired '
            'device on the same trigger chain as the insoles, fitted the same way; its offset and rate against the '
            'OMC show whether the OMC side and the trigger are sound, and so whether the insole offsets and rates '
            'are the insoles’.']),
        indexnotes.section('Time bases', f'insole {m("<i>t</i> = frame / 100")} · '
                           f'Delsys {m("<i>t</i> = frame / 148.148")} · OMC {m("<i>t</i> = frame / 120")}, each '
                           'from its stream’s first sample', [
            'Every stream is on its own released frame grid (checked: the insole Time column is a uniform 10 ms '
            'grid — some takes drop a sample, those frames are put back and left out of every fit and metric — the '
            'Delsys ACC_GYRO TIME column TIME[0] + frame * 6.75 ms (TIME[0] up to ~7 ms, in the alignment file), the '
            'skeleton Frame consecutive from 1 with Time = (Frame - 1) / 120). Whole-frame shifts are frames of the '
            'sensor stream; the OMC reference is read at the needed times by a cubic spline (the OMC acc is filtered '
            f'and differentiated here, not released: per differentiation a {S.OMC_LP_HZ:g} Hz zero-phase low-pass, '
            'then a central difference).',
            'Joints QTM lost (written as exactly 0, or off their path for at most '
            f'{S.OMC_GLITCH_FRAMES} frames by more than {S.OMC_GLITCH_M * 100:g} cm, or jumping more than '
            f'{S.OMC_JUMP_M * 100:g} cm in one frame) are '
            f'interpolated for the filters and, {S.OMC_DROPOUT_MARGIN_S:g} s either side, left out of the pairs whose '
            'reference uses them (shaded gray on the take’s page).',
            'Both insole feet share the file’s Time column, but each insole is fitted on its own: their offsets '
            'differ by tens of ms in some takes (two clocks), so apply each foot’s own correction.']),
        indexnotes.breaks_section(),
        indexnotes.offset_rate_section('OMC', steps=(figures.coarse_steps_text(sites='IMU sites'),
                                                     figures.fine_steps_text('IMU sites'))),
        indexnotes.ncc_section(f'over the take without {S.CP_MAX_SHIFT_S + S.EDGE_S:g} s at either end',
                               [f'The sensor side {sensor}.']),
        indexnotes.margin_section(),
        indexnotes.rms_section(f'RMS of {indexpage.fitted_difference_html("OMC")} in m/s², sensor {sensor}, '
                               'over the same frames as the NCC (feet only).'),
        indexnotes.section('Checks', 'OMC lost, Flags', [
            'OMC lost: frames where QTM lost a joint, written as 0 or off its path for at most '
            f'{S.OMC_GLITCH_FRAMES} frames by more than {S.OMC_GLITCH_M * 100:g} cm or jumping more than '
            f'{S.OMC_JUMP_M * 100:g} cm in one frame (left out with their margin from '
            'the pairs whose reference uses the joint).',
            f'Flags, per pair: <i>low NCC</i> (corrected NCC below {S.QUALITY_MIN_NCC:g}), <i>small margin</i> (NCC '
            f'margin below {S.QUALITY_MIN_MARGIN:g}), <i>rate at grid end</i> (a segment’s rate plateau reaches '
            f'an end of its grid), <i>offset near search edge</i> (an offset within {S.QUALITY_SHIFT_EDGE_S:g} s of '
            f'the breakpoint search’s ±{S.CP_MAX_SHIFT_S:g} s), <i>foot pose off</i> (the '
            f'skeleton’s foot stands more than {S.QUALITY_MAX_PITCH_DEV_DEG:g}° off its subject’s '
            'other takes: solved in another pose for much of the take, so the acc reference point, fixed to the '
            'skeleton’s foot, is misplaced and its NCC low; the take’s page compares it with the ball '
            'joint and |ω|, which do not depend on that tilt), <i>no flat stance</i> (the foot never stood flat '
            'and still for 1 s: its sole direction, and so its reference point, is less certain). A flagged correction '
            'needs a look before it is used; the flags are in the alignment file.',
            'Duplicate files: a sensor file byte-identical to another take’s belongs to the take whose '
            f'skeleton it fits (the higher corrected NCC, at least {S.QUALITY_MIN_NCC:g}); the other takes compare '
            'another recording with their own, so their results on that file are withheld: hatched cells, the '
            'reason under Flags, left out of the alignment file and of the column histograms.']),
    ]
    return indexnotes.notes_html('HUMAPS-4D alignment audit', n_takes, out_dir, alignment, sections)


def write_index(out_dir, results, alignment):
    """<out-dir>/index.html: the notes, then the sortable table in a box that scrolls on its own: per
    take a group of rows, one per segment, the cells of the whole take merged over them. The columns of
    indexpage.index_columns() without its Trial column (HUMAPS takes have none), then the checks. The cells of
    withheld results (withhold_duplicates()) are left empty and hatched, the reason under Flags."""
    columns = indexpage.index_columns()
    columns[0] = ('', [c for c in columns[0][1] if c != 'Trial'])
    columns.append(('Checks', ['OMC lost', 'Flags']))
    # The result each column shows (None: the take's own), in the order of the columns.
    owner = [name for name, (_, cols) in zip([None] + FEET + ['Newton'] * len(S.NEWTON_REFS) + S.IMU_SITES + [None],
                                             columns, strict=True) for _ in cols]

    def cells_of(name, summary):
        """The take's cells, and per cell whether it is withheld."""
        withheld = summary['withheld']
        cells = indexpage.index_cells(name, '', summary)
        del cells[1]
        own = '; '.join(f"{SENSOR_FILES[kind]} also released as {', '.join(others)}'s (a copy)"
                        for kind, others in summary['duplicates']
                        if not any(p in withheld for p in file_results(kind)))
        flags = '; '.join(withheld_text(withheld) + ([own] if own else [])
                          + [f'{figures.PAIR_LABELS[p]}: {", ".join(summary[p]["flags"])}'
                             for p in fitting.pairs() if summary[p]['flags'] and p not in withheld])
        cells += [str(sum(k for _, k, *_ in summary['omc_gaps'])), flags]
        na = [o in withheld for o in owner]
        cells = ['' if x else c for c, x in zip(cells, na)]
        rows = max([len(c) for c in cells[1:] if isinstance(c, list)], default=1)
        cells[0] = cells[0][:rows]
        return cells, na

    table = [cells_of(name, summary) for _, name, summary in sorted(results, key=lambda r: r[1])]
    indexpage.write_index(out_dir, 'HUMAPS-4D alignment audit', index_notes(len(results), out_dir, alignment),
                          columns, table)


ALIGNMENT_FILE = 'humaps_alignment.json'

ALIGNMENT_MODEL = {
    'time': "t = frame / fps in s, frame 0 = the first sample of the stream as released, not the released time "
            "column: that column is time_column_start_s + t (per take and stream). Each pair has its own grid: "
            "fps_insole = 100 (both feet, Pressure/.../insoles.csv; see insole_grid), fps_imu = 148.148... "
            "(IMU/.../imu.csv; its ACC_GYRO TIME column is TIME[0] + frame * 6.75 ms, TIME[0] up to ~7 ms), "
            "fps_omc = 120 (Motion_Capture/Skeleton/.../skeleton.csv; frame = its Frame column - 1, 0-based). The "
            "first samples of the streams are within a few ms of each other (the insole software triggers the sEMG "
            "and Qualisys systems); a constant difference there is absorbed by the fitted offset. The OMC reference "
            "is read at the corrected times by a cubic spline.",
    'insole_grid': "insoles.csv's Time column is a uniform 10 ms grid (frame = round((Time - Time[0]) * 100)) except "
                   'that some takes drop a sample (the Time column skips 10-80 ms): the rows are placed on the grid '
                   'and the frames no row lands on have no data (frames_without_data: the first frame and how many; '
                   'they are interpolated for continuity and left out of every fit and metric).',
    'omc_frames_without_data': 'the runs of skeleton frames where QTM lost a joint: the first frame, how many, the '
                               "joints, and the kind: 'zero' (written as exactly 0, 0, 0) or 'glitch' (off its path "
                               'for at most omc.glitch_max_frames frames by more than omc.glitch_threshold_m, or '
                               'moving more than omc.jump_threshold_m from one frame to the next). The '
                               'positions are interpolated for the filters; they and omc.dropout_margin_s either side '
                               'are left out of the pairs (and Newton references) whose reference uses the joint.',
    'feet_offset_difference_ms': "the left insole's d(t) minus the right's, median over the take: both feet share "
                                 "insoles.csv's Time column, but their content offsets differ by tens of ms in some "
                                 "takes, so each foot's own correction applies to it.",
    'flags': 'per pair, what to look at before using its correction (the settings\' quality section): low NCC (the '
             'corrected NCC below quality.min_ncc), small margin (ncc_peak_margin below quality.min_margin or none), '
             'rate at grid end (an active segment\'s rate plateau reaches an end of its grid), offset near search '
             'edge (an offset within quality.shift_edge_s of breakpoints.max_shift_s), foot pose off (the foot\'s '
             'foot_sole_pitch_deg more than quality.max_foot_pitch_dev_deg off its subject\'s median: the skeleton\'s '
             'foot is solved in another pose for much of the take), no flat stance (the foot never stood flat and '
             'still for 1 s: foot_sole_pitch_deg is taken over the frames with the ball low however it moves, or '
             'the whole take).',
    'foot_sole_pitch_deg': "per take and foot, the ankle (Foot) -> ball (ToeBase) axis's pitch below horizontal "
                           'while the foot stands flat (methods.still_*): the feet\'s OMC point is '
                           'methods.foot_sole_offset_m '
                           'from the ball along that axis tilted up by it (the sole), in the plane of knee, ankle '
                           'and ball, fixed to the foot.',
    'stream_ends': "per pair, its sensor's first and last sample on the OMC clock (corrected: t' of frame 0 and "
                   "of the last frame) and its last sample as released (t of the last frame); with omc_last_frame_s "
                   '(the OMC starts at 0). The paper has one trigger start and one stop every system: these are '
                   'where each stream says the triggers were.',
    'duplicate_files': "per take, its sensor files byte-identical to other takes' (file, same_as). Such a file "
                       "belongs to the take whose skeleton it fits (the highest corrected NCC, at least "
                       'quality.min_ncc); see withheld.',
    'withheld': "per take, the results left out of this file ({pair or 'Newton': reason}): a duplicate file that "
                "belongs to another take compares that recording with this take's; those pairs are missing "
                'from pairs, and newton_ncc (and feet_offset_difference_ms, for the insoles) is null. The '
                "stream has no data for this take.",
    **alignfile.model('OMC', covered='the sensor stream'),
    'metrics': 'ncc: zero-lag NCC of the pair as released / corrected; ncc_peak_margin: the NCC peak over the best '
               'NCC at least correction.margin_exclude_ms away (small: another lag fits almost as well); rms: the '
               'residual RMS as released / corrected (m/s^2); newton_ncc: per Newton reference '
               '(newton_references), the NCC of the insole force sum vs g + a_z, as released / corrected (each '
               "foot's correction applied to its force).",
}


def alignment_streams():
    """The streams each pair's correction applies to, as the released files' columns."""
    streams = {}
    for foot in FEET:
        column = FOOT_COLUMNS[foot]
        streams[foot] = dict(
            applies_to=[f'insoles.csv: {column} acceleration X/Y/Z', f'{column} angular X/Y/Z',
                        f'{column} pressure 1..16', f'{column} total force', f'{column} center of pressure X/Y'],
            note=f'the {column} insole of the Moticon pair. Both feet share insoles.csv\'s Time column, but each '
                 'insole is fitted on its own and their offsets can differ by tens of ms '
                 '(feet_offset_difference_ms): apply this correction to this foot\'s columns only.')
    for site in S.IMU_SITES:
        streams[site] = dict(applies_to=[f'imu.csv: {site} ACC X/Y/Z', f'{site} GYRO X/Y/Z'],
                             note=f'the Delsys {site} sensor; the other Delsys sensors and the EMG share its system '
                                  'but were not checked.')
    return streams


def sources():
    """The original HUMAPS-4D data and the authors' code (alignfile.source())."""
    return alignfile.source(
        'HUMAPS-4D: Dabrowski et al. 2026, HUMAPS-4D: A Multimodal Dataset for HUman Motion Analysis with Physiological '
        'and Semantic information, CVPR 2026; https://humaps4d.wp.imt.fr/.',
        'by a data use agreement and review, then Google Drive (no DOI); non-commercial research and teaching only '
        '(its README).',
        'the HUMAPS-4D folder: Pressure/<subj>/<seq>/insoles.csv, IMU/<subj>/<seq>/imu.csv, EMG/<subj>/<seq>/emg.csv, '
        'Motion_Capture/Skeleton/<subj>/<seq>/skeleton.csv: pass it as DATA_DIR.',
        "no processing code is published (nor the paper's benchmark code). Not needed.")


def coverage():
    """Every stream of a HUMAPS-4D take and what the audit did with it (alignfile.stream())."""
    s = alignfile.stream
    others = [site for site in S.ALL_IMU_SITES if site not in S.IMU_SITES]
    return ([s('Motion_Capture/Skeleton, Landmarks (Qualisys)', 'reference',
               'the motion capture: the time base, t = (Frame - 1) / 120.')]
            + [s(f'{foot}: insoles.csv, its {"left" if foot == FEET[0] else "right"} columns', 'corrected',
                 'the Moticon insole and its built-in IMU, one device and one clock per foot: fitted on the IMU '
                 'against the OMC foot. Each foot has its own correction: the two feet share the Time column but '
                 'their content is tens of ms apart in some takes.') for foot in FEET]
            + [s(f'imu.csv: {site} ACC, GYRO', 'corrected',
                 'a Delsys Trigno sensor: fitted on its acc against the OMC at its segment; it checks the shared '
                 'trigger chain and the OMC side.') for site in S.IMU_SITES]
            + [s('imu.csv: ' + ', '.join(others) + '; emg.csv (all channels)', 'not corrected',
                 'the same Delsys Trigno system, one clock, as ' + ', '.join(S.IMU_SITES) + ': a trial on '
                 'Thigh-Back_Right agreed with Arm_Left to about 2 ms in the same takes, and the EMG comes from the '
                 'same electrodes as the IMUs. So the correction of ' + ', '.join(S.IMU_SITES) + ' is the best '
                 'estimate for them (applied on each stream\'s own frames: IMU 148.148 Hz, EMG 1259.287 Hz), but '
                 'it is not verified sensor by sensor.'),
               s('Events/classif.csv, Semantic_Description', 'not corrected',
                 "the authors' action annotations, in the recording's frames and time stamps; not audited.")])


def caveats(takes):
    """The caveats of the alignment file (alignfile.caveat()) from its ``takes``."""
    pairs = [(f'{name} {p}', v) for name, t in takes.items() for p, v in t['pairs'].items()]
    withheld = [f'{name} {p}' for name, t in takes.items() for p in t['withheld']]
    own = {'foot pose off': ("the skeleton's foot stands at an unusual pitch for much of the take (more than "
                             'quality.max_foot_pitch_dev_deg off the subject\'s other takes): the OMC foot was solved '
                             'in another pose, so the reference point on the sole is off.',
                             'the correction is usually still fine (the NCC says how well it fits); check the page.'),
           'no flat stance': ('the foot never stood flat and still for 1 s, so its sole pitch is taken over the frames '
                              'with the ball low.', 'nothing, unless that foot\'s NCC is low too.')}
    return ([alignfile.caveat(
                'withheld', withheld,
                "the take's sensor file is a byte-identical copy of another take's (duplicate_files): it belongs to "
                "the take whose skeleton it fits, so this take has no data of its own for that stream (withheld: "
                'the reason).', 'leave that stream out for this take.'),
             alignfile.caveat(
                'insole frames without data', [name for name, t in takes.items() if t['frames_without_data']],
                "the insole's Time column skips 10-80 ms in places (dropped samples): those frames have no data.",
                'leave them empty or interpolate them; they were left out of every fit.')]
            + alignfile.flag_caveats([(label, v['flags']) for label, v in pairs], own)
            + alignfile.segment_caveats(pairs))


def write_alignment(path, results, config):
    """``path``: one JSON file with all it takes to build the aligned data: the correction model
    (ALIGNMENT_MODEL), the data each pair's correction applies to, the Newton references, the settings of
    the run (``config``, the YAML file) and per take and pair the segments (frames, centre, offset and rate
    with their plateaus), the breakpoints, the NCC / RMS before and after and the quality flags, and per
    take the time columns' first values, the frames without data, the feet's offset difference, the
    duplicate files and the Newton NCC per reference; withheld results (withhold_duplicates()) are left
    out, with their reason."""
    num = alignfile.num

    def pair(s, fps):
        e = s['ends']
        return dict(fps=float(fps), **alignfile.pair_json(s, fps), flags=list(s['flags']),
                    stream_ends=dict(first_sample_s=num(e['first_s']), last_sample_s=num(e['last_s']),
                                     last_sample_released_s=num(e['last_released_s'])))

    takes = {}
    for _, name, summary in sorted(results, key=lambda r: r[1]):
        withheld = summary['withheld']
        takes[name] = dict(fps=dict(insole=summary['fps_check']['insole'], imu=summary['fps_check']['imu'],
                                    omc=summary['fps_check']['omc']),
                           time_column_start_s=summary['time0'],
                           omc_last_frame_s=summary['omc_last_s'],
                           foot_sole_pitch_deg=summary['foot_pitch_deg'],
                           n_frames_omc=int(summary['n_frames']), n_frames_insole=int(summary['n_frames_insole']),
                           frames_without_data=[dict(frame=int(f), n_frames=int(n))
                                                for f, n in summary['insole_gaps']],
                           omc_frames_without_data=[dict(frame=int(f), n_frames=int(n), joints=joints, kind=kind)
                                                    for f, n, joints, kind in summary['omc_gaps']],
                           feet_offset_difference_ms=None if any(f in withheld for f in FEET)
                           else num(summary['feet_difference_ms']),
                           duplicate_files=[dict(file=SENSOR_FILES[kind], same_as=others)
                                            for kind, others in summary['duplicates']],
                           withheld=dict(withheld),
                           pairs={p: pair(summary[p], sensor_fps(dict(fps=summary['fps_check']), p))
                                  for p in fitting.pairs() if p not in withheld},
                           newton_ncc=None if 'Newton' in withheld else
                           {ref: alignfile.ncc(summary['Newton'][ref]) for ref in S.NEWTON_REFS})
    alignfile.write(path, config, sources(), coverage(), caveats(takes),
                    description='HUMAPS-4D time alignment of the Moticon insoles and Delsys IMU sites to the Qualisys '
                                'motion capture, per take: all it takes to build the aligned data (see model).',
                    model=ALIGNMENT_MODEL, streams=alignment_streams(),
                    newton_references={ref: NEWTON_DESCRIPTIONS[ref] for ref in S.NEWTON_REFS}, takes=takes)


def print_summary(results):
    """The takes with breakpoints, per pair, with the step at each (fitting.breakpoint_steps(), as on the
    pages); the frame rates the time columns gave; the dropped insole samples and the lost OMC frames;
    per Newton reference the median NCC as released / corrected; per pair, over the takes without
    breakpoints, the median rate and the median and 90th percentile of its plateau width; the withheld
    results and the flagged takes. Withheld results
    (withhold_duplicates()) count nowhere else."""
    kept = lambda name: [r for r in results if name not in r[2]['withheld']]
    broken = sorted((r for r in results if any(r[2][name]['breakpoints'] for name in fitting.pairs()
                                               if name not in r[2]['withheld'])), key=lambda r: r[1])
    print('\n' + '=' * 100)
    print(f'Breakpoints in {len(broken)}/{len(results)} takes '
          + ', '.join(f'({figures.PAIR_LABELS[name]}: {sum(bool(r[2][name]["breakpoints"]) for r in kept(name))})'
                      for name in fitting.pairs()))
    for _, name, summary in broken:
        parts = [f'{figures.PAIR_LABELS[p]} '
                 + ', '.join(f'{ts:.2f} s {step:.0f} ms'
                             for ts, step in zip(summary[p]['cut_times'], fitting.breakpoint_steps(summary[p])))
                 for p in fitting.pairs() if summary[p]['breakpoints'] and p not in summary['withheld']]
        print(f'  {name:20s} ' + '; '.join(parts))
    fps_i = [r[2]['fps_check']['insole'] for r in results]
    fps_m = [r[2]['fps_check']['imu'] for r in results]
    print(f'Frame rates from the time columns: insole [{min(fps_i):.4f}, {max(fps_i):.4f}] fps, '
          f'IMU [{min(fps_m):.4f}, {max(fps_m):.4f}] fps, OMC {results[0][2]["fps_check"]["omc"]:g} fps')
    gaps = [r[2]['insole_gaps'] for r in results]
    print(f'Insole time grid: {sum(bool(g) for g in gaps)}/{len(gaps)} takes with dropped samples '
          f'({sum(n for g in gaps for _, n in g)} frames in all)')
    lost = [r[2]['omc_gaps'] for r in results]
    for kind in ('zero', 'glitch'):
        runs_ = [[g for g in gs if g[3] == kind] for gs in lost]
        print(f'Skeleton, joints {"written as 0" if kind == "zero" else "off their path (glitch)"}: '
              f'{sum(bool(g) for g in runs_)}/{len(lost)} takes, {sum(g[1] for gs in runs_ for g in gs)} frames '
              '(left out with their margin where a pair or Newton reference uses the joint)')
    for ref in S.NEWTON_REFS if kept('Newton') else ():
        ncc = np.array([r[2]['Newton'][ref] for r in kept('Newton')])
        print(f'Newton ({NEWTON_LABELS[ref]}): median NCC {np.median(ncc[:, 0]):.3f} -> {np.median(ncc[:, 1]):.3f}, '
              f'lower after correction in {int((ncc[:, 1] < ncc[:, 0]).sum())}/{len(ncc)} takes')
    parts = []
    for name in fitting.pairs():
        one = [r[2][name] for r in kept(name) if len(r[2][name]['rates']) == 1 and np.isfinite(r[2][name]['rates'][0])]
        rate, width = [s['rates'][0] for s in one], [s['rate_widths'][0] for s in one]
        if one:
            parts.append(f'{figures.PAIR_LABELS[name]} {np.median(rate):.0f} ppm '
                         f'(plateau width {np.median(width):.0f}, '
                         f'90% {np.percentile(width, 90):.0f}; {len(one)} takes)')
    print('Rates of the takes without breakpoints (medians): ' + ', '.join(parts))
    for name in fitting.pairs():
        e = np.array([(r[2][name]['ends']['first_s'], r[2][name]['ends']['last_s'] - r[2]['omc_last_s'])
                      for r in kept(name)]) * 1000
        if len(e):
            print(f'Triggers, {figures.PAIR_LABELS[name]}: first sample on the '
                  'OMC clock 5/50/95% '
                  f'{" / ".join(f"{v:.0f}" for v in np.percentile(e[:, 0], [5, 50, 95]))} ms; last sample minus '
                  f'the OMC\'s last frame {" / ".join(f"{v:.0f}" for v in np.percentile(e[:, 1], [5, 50, 95]))} ms')
    for _, name, summary in sorted(results, key=lambda r: r[1]):
        for text in withheld_text(summary['withheld']):
            print(f'Withheld: {name:20s} {text}')
    flagged = sorted((r for r in results
                      if any(r[2][p]['flags'] for p in fitting.pairs() if p not in r[2]['withheld'])),
                     key=lambda r: r[1])
    print(f'Flagged: {len(flagged)}/{len(results)} takes')
    for _, name, summary in flagged:
        print(f'  {name:20s} ' + '; '.join(f'{figures.PAIR_LABELS[p]}: {", ".join(summary[p]["flags"])}'
                                           for p in fitting.pairs()
                                           if summary[p]['flags'] and p not in summary['withheld']))
    print('=' * 100)
