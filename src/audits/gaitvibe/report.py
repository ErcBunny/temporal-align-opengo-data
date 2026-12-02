"""The report: paths.out/report.md and paths.out/gaitvibe_alignment.json (audit_core.alignfile), from the fit's
tables (gaitvibe.csv, gaitvibe_corrected.csv), the model directory it copied (paths.out/model: the shared encoder,
heads and model-level tables prepared by src/train_lr.py) and the sessions' own metadata; the interactive pages:
pages.

The audit aligns only the two insoles of each Stage 2 text export (no Vicon/geophone matching), so the model is the
shared L/R sync score, applied unchanged: the report gives its training and held-out tables, then what it reads from
GaitVibe as exported, after our correction and with the right foot shifted further."""

import shutil
from pathlib import Path

import pandas as pd

from audit_core import lr_refine, lr_report as _lr_report

from .data import CONDITIONS, TIMING
from .settings import resolve

LABELS = _lr_report.LABELS
label_of = _lr_report.label_of
table = _lr_report.table
timing_text = _lr_report.timing_text
quantiles = _lr_report.quantiles
OUTPUTS = _lr_report.OUTPUTS

ALIGNMENT_FILE = 'gaitvibe_alignment.json'


ALIGNMENT_MODEL = {
    'time': "each Stage 2 Pressure Insole/<condition>.txt uses a 10 ms time grid: OpenGo puts both insoles "
            'on one timeline by their own absolute time stamps; a row where a foot has no data has that foot\'s '
            'columns empty. Reconstruction reinserts omitted timestamps as NaN frames before applying a shift; '
            'the output can therefore have more rows than the export.',
    'reference': "the left insole: the dataset's Vicon and geophone streams are not synced to the insole exports (the "
                 'paper says so) and this audit aligns the two insoles only; the left foot stays as exported.',
    'correction': "the right foot moved by correction_ms, a whole number of 10 ms frames c = correction_ms / 10: "
                  "after restoring the full time grid, corrected frame i holds right frame i + c (R'[i] = R[i + c]); "
                  'frames beyond the exported data are empty. Positive: the right foot was late in the export '
                  '(its data move to earlier frames). Every right column moves (the 16 pressures, acc, gyro, '
                  'total force, CoP). Discrete right steps[] event codes also move by exact rows without interpolation; '
                  'global annotations remain on the export clock.',
    **lr_refine.ALIGNMENT_MODEL,
    'timing': "start_off_ms, span_diff_ms, end_off_ms: right minus left, of the feet's first sample, their spans and "
              'their last sample in the export; timing: the class at 40 ms (both ends agree, starts agree, ends '
              "agree, shifted same length, neither agrees); gap_rows: rows without data inside each foot's span; "
              'omitted_rows: time rows the export file omits.',
    'p_desync': 'the probability that the feet are out of sync by 30 ms or more, as exported and after the '
                "correction, per head: platt (the zero-lag score) and logit (the score sweep's features); both "
                'fitted with both classes weighted equally (a 50% prior) on the shared model\'s held-out public '
                'sessions and applied here unchanged (see report.md).',
}


def sources():
    """The original GaitVibe data and the authors' code (audit_core.alignfile.source())."""
    from audit_core import alignfile
    return alignfile.source(
        'GaitVibe: Dong, Rose & Noh 2026, GaitVibe: A Floor Vibration Dataset for Accessible Gait Analysis in Daily '
        'Living, Scientific Data (2026), DOI 10.1038/s41597-026-07907-8; Zenodo DOI 10.5281/zenodo.18345014.',
        'Zenodo download, record 18345014 (CC BY 4.0): the Stage 1 and Stage 2 zips and MATLAB scripts.zip; the '
        'Stage 2 zip holds "Stage 2_ Kinematic and Kinetic Gait Analysis/P<k>/Pressure Insole/<condition>.txt", the '
        'insole exports this file applies to.',
        'the extracted GaitVibe root (the folder holding "Stage 2_ Kinematic and Kinetic Gait Analysis"): pass it as '
        'DATA_DIR; the exports are at Stage 2_ Kinematic and Kinetic Gait Analysis/P<k>/Pressure Insole/'
        '<condition>.txt.',
        "MATLAB scripts.zip in the record (the authors' code: it reads the Vicon CSVs, not the insole text "
        'exports). Not needed to rebuild the corrected exports.')


def coverage():
    """The streams of a GaitVibe session and what the audit did with them (audit_core.alignfile.stream())."""
    from audit_core import alignfile
    s = alignfile.stream
    return [s('Stage 2 .../Pressure Insole/<condition>.txt: the left insole columns', 'reference',
              'no reference system for the insoles: the left foot is the time base and stays as exported.'),
            s('Stage 2 .../Pressure Insole/<condition>.txt: the right insole columns', 'corrected',
              'every right column (the 16 pressures, acceleration, angular velocity, total force, CoP) moved by a '
              'constant number of 10 ms frames against the left (correction_ms), after restoring omitted time '
              'rows as NaN, by a learned L/R sync score (see model).'),
            s('Stage 2 .../Pressure Insole/<condition>.txt: the right steps[] column (P18 only)', 'corrected',
              'discrete step-event codes follow the right foot by exact rows, without interpolation; '
              'left step-event codes remain on the left reference clock.'),
            s('Stage 2 Vicon/geophone CSVs (both stages)', 'not corrected',
              'this audit aligns the two insoles only: the insole exports are not synced to the Vicon/geophone '
              'recordings (the paper says so), and that alignment is not audited here.'),
            s('P<k>.go files', 'not corrected',
              'the OpenGo raw recording of the same measurement: this audit reads the text exports, as released.')]


def write_alignment(cfg):
    """paths.out/ALIGNMENT_FILE in the format of the audits' (audit_core.alignfile.write()): the model, coverage,
    caveats and per session its timing, correction and P(desync) as exported and corrected, from
    gaitvibe_corrected.csv."""
    from audit_core import alignfile
    out = resolve(cfg['paths']['out'])
    c = pd.read_csv(out / 'gaitvibe_corrected.csv')
    c = c[c['model'] == 'ours']
    from .data import insole_files, take_of
    root = resolve(cfg['paths']['gaitvibe'])
    files = {take_of(p): p.relative_to(root).as_posix() for p in insole_files(root)}
    takes = _lr_report.recording_takes(c, files)
    from audit_core.opengo import column_kinds
    for take, result in takes.items():
        result['column_kinds'] = column_kinds(root/files[take])
    flagged = lambda w, h: [k for k, t in takes.items() if t['p_desync'][w] and (t['p_desync'][w][h] or 0) >= 0.5]
    method_phrase = ('valid 0/head/tail anchor neighbourhoods scored on common windows'
                     if cfg['gaitvibe']['selection_mode'] == 'simple'
                     else 'three bounded adaptive candidate neighbourhoods')
    caveats = [
        alignfile.caveat('no ground truth', list(takes),
                         'the insole exports have no independent reference for the feet\'s relative timing (the '
                         'dataset\'s Vicon and geophone streams are not synced to the insoles): each correction is '
                         f'the best of {method_phrase} by a score trained and '
                         'validated on other audited datasets, not a measured offset. Endpoint '
                         'differences are hypotheses and may reflect acquisition ranges or missing samples; they '
                         'are not independent timing truth.',
                         'use the corrected data as the best estimate; compare with the export where it matters.'),
        alignfile.caveat('out of sync as exported (logit)', flagged('before', 'logit'),
                         'P(desync) >= 0.5 by the logit head in the export: the feet are likely 30 ms or more apart.',
                         'use the corrected session.'),
        alignfile.caveat('still out of sync after the correction',
                         sorted(set(flagged('after', 'logit')) | set(flagged('after', 'platt'))),
                         'P(desync) >= 0.5 after the correction by either head.', "check the session's page."),
        alignfile.caveat('no correction', [k for k, t in takes.items() if t['correction_ms'] is None],
                         'no usable window (both feet moving, no long gap) to score.', 'use it as exported.'),
        alignfile.caveat('long gaps', [k for k, t in takes.items() if t['long_gap_rows']],
                         'a foot has no data for more than data.max_gap_frames rows in a row somewhere inside the '
                         'span both feet cover (long_gap_rows; shorter gaps are bridged): those rows were kept out '
                         'of the score; the correction is one constant shift over the session.',
                         'leave the gap rows as exported.'),
        alignfile.caveat('step event columns', [k for k in takes if k.startswith('P18/')],
                         'the right steps[] column of the four P18 exports is a sparse step-event code column, not a '
                         'waveform: its event codes follow the right '
                         "foot's correction by exact rows.", 'inspect shifted events against the corrected '
                         'right foot where the timing matters.'),
    ]
    caveats += lr_refine.caveats(takes)
    alignfile.write(out / ALIGNMENT_FILE, cfg['_path'], sources(), coverage(), caveats,
                    description='GaitVibe (Dong 2026): the right insole on the left insole\'s timeline, per insole '
                                'text session: all it takes to build the left/right aligned data from the Pressure '
                                'Insole exports (see model).',
                    model=dict(ALIGNMENT_MODEL, **lr_refine.alignment_model(cfg['gaitvibe'])), takes=takes)
    print(f'alignment file: {out / ALIGNMENT_FILE}')


def write(cfg):
    """paths.out/report.md and the alignment file; paths.out/config.yaml (this run's settings, which they record and
    the index links) is copied here first."""
    out = resolve(cfg['paths']['out'])
    out.mkdir(parents=True, exist_ok=True)
    config = Path(cfg['_path'])
    if config.resolve() != (out / 'config.yaml').resolve():
        from audit_core.runner import copy_config
        copy_config(config, out / 'config.yaml')
    model = out / 'model'
    s = cfg['session']
    md = ['# GaitVibe (Dong 2026) L/R sync audit', '',
          'Only the left and the right insole are aligned, one against the other, in every Stage 2 OpenGo insole '
          'text export; the shared L/R alignment encoder and two P(desync) heads are applied unchanged '
          f'(no retraining here). Two heads give P(desync): Platt on the zero-lag score, logistic on the sweep within '
          f'±{s["span_ms"]} ms (zero-lag and best score, |best shift|, peak sharpness). The dataset\'s Vicon and '
          'geophone streams are not synced to the insole exports and are left as released.', '']
    md += model_sections(cfg, model)
    md += exported_sections(cfg, out)
    md += corrected_sections(cfg, out)
    md += shifted_sections(out)
    summary, notes = after_probability_notes(cfg, out)
    md += ['## Remaining high after-correction probabilities', '', summary, '']
    for note in notes:
        md += [note, '']
    md += heads_sections(model)
    (out / 'report.md').write_text('\n'.join(md))
    print(f'report: {out / "report.md"}')
    write_alignment(cfg)


def after_probability_notes(cfg, out):
    """Current after-correction diagnostics shared by the report and index; no stored analysis conclusions."""
    cd = pd.read_csv(out / 'gaitvibe_corrected.csv')
    after = cd[(cd['model'] == 'ours') & (cd['when'] == 'after')]
    flagged = after[(after['p_logit'] >= 0.5) | (after['p_platt'] >= 0.5)]
    summary = (f'Flags at P(desync) >= 0.5 after correction: logistic '
               f'{int((after["p_logit"] >= 0.5).sum())}, Platt {int((after["p_platt"] >= 0.5).sum())}; '
               f'{len(flagged)} of {len(after)} scored sessions flagged by either head.')
    notes = ['The main P(desync) after column is logistic. Both heads are shown on the session pages and in the '
             'detailed report, with remaining flags listed in the alignment file. Platt reads only the absolute '
             'zero-lag score; logistic also reads the location and shape of the local score peak.']
    if len(flagged):
        scores = flagged['s0'].dropna()
        if len(scores):
            notes.append(f'Flagged sessions have corrected zero-lag scores {scores.min():.3f}–{scores.max():.3f}. '
                         f'{int((flagged["best_ms"] == 0).sum())} of {len(flagged)} have a best residual of 0 ms '
                         f'within the evaluated ±{cfg["session"]["span_ms"]:g} ms neighbourhood. Inspect the full '
                         'shift-search curves when assessing alternative constant shifts.')
    notes.append('After-correction probabilities and residuals use the same learned score as the correction; '
                 'they are consistency checks, not independent timing truth. Per-window variation and calibration '
                 'limits remain possible; no unique biological or signal cause is established.')
    return summary, notes


def model_sections(cfg, model):
    return _lr_report.model_sections(cfg, model, label='GaitVibe')


def exported_sections(cfg, out):
    return _lr_report.exported_sections(cfg, out, dataset='gaitvibe', label='GaitVibe',
                                        conditions=CONDITIONS, timing=TIMING)


def corrected_sections(cfg, out):
    """Shared statistics with this dataset's established correction explanation."""
    def introduction(still_after):
        return [
              lr_refine.description(cfg['gaitvibe']), '',
              'The corrected session is scored again. Sessions still flagged after: '
              + ', '.join(f'{h} {n}' for h, n in still_after.items()) + '.', '']
    return _lr_report.corrected_sections(cfg, out, dataset='gaitvibe', introduction=introduction)


def shifted_sections(out):
    return _lr_report.shifted_sections(out, dataset='gaitvibe', label='GaitVibe')


def heads_sections(model):
    return _lr_report.heads_sections(model, dataset='gaitvibe', label='GaitVibe',
                                   alignment_file=ALIGNMENT_FILE, export_kind='Pressure Insole')
