"""Wipperman report, alignment release, sources, coverage and caveats from the L/R inference tables."""

import json
import shutil
from pathlib import Path

import pandas as pd

from audit_core import lr_refine, lr_report as _lr_report

from .data import CONDITIONS, TIMING
from .settings import MODEL_SOURCE, resolve

LABELS = _lr_report.LABELS
label_of = _lr_report.label_of
table = _lr_report.table
timing_text = _lr_report.timing_text
quantiles = _lr_report.quantiles
OUTPUTS = _lr_report.OUTPUTS

ALIGNMENT_FILE = 'wipperman_alignment.json'


ALIGNMENT_MODEL = {
    'time': 'raw OpenGo time column, 10 ms grid; omitted time rows are reinserted as NaN, never compressed.',
    'reference': 'the left insole stays as exported. There is no simultaneous independent timing reference.',
    'correction': "R'[i] = R[i + c] on the restored full 10 ms grid, c = correction_rows = correction_ms / 10. "
                  'Frame indices are not original file row numbers. Positive c moves right data earlier; '
                  'empty beyond the export. All sampled right columns move together (pressure, acceleration, angular '
                  'velocity, force, CoP); sparse steps[] columns stay as exported.',
    **lr_refine.ALIGNMENT_MODEL,
    'channels': 'force N, acceleration g, CoP fractions -0.5..0.5. The old CoP [%] header already stores fractions '
                '(observed -0.46..0.41); no factor of 100 is applied.',
    'short_recordings': 'if the wide sweep has no usable window, score +/-400 ms (head sweep plus injected shifts). '
                        'Unsearched outer shifts remain NaN; candidate-centred sweeps are still tried separately.',
    'timing': 'start_off_ms, span_diff_ms and end_off_ms are right minus left; timing uses 40 ms tolerance. '
              'These endpoint differences are hypotheses, not timing ground truth.',
    'p_desync': 'Platt (zero-lag score) and logistic (sweep features within +/-200 ms), calibrated on the six '
                'audited public datasets with a balanced class prior. Applied here without retraining. The after '
                'score uses the same curve and is a consistency check, not independent validation.',
}


def sources():
    from audit_core import alignfile
    return alignfile.source(
        'Wipperman et al. 2024, Digital wearable insole-based identification of knee arthropathies and gait '
        'signatures using machine learning. eLife 13:e86132; https://doi.org/10.7554/eLife.86132.',
        'https://github.com/regeneron-mpds/wipperman_digital_wearable_insole_ML; clone or download the repository '
        'including data/Moticon_timeseries/raw/*.txt. See its LICENSE for the released terms.',
        'DATA_DIR is the repository root wipperman_digital_wearable_insole_ML, holding '
        'data/Moticon_timeseries/raw/digital_insole_<HC|OA>_<participant>_<recording>.txt.',
        'The repository notebooks reproduce the manuscript classifiers and processed-feature analyses. They are '
        'not needed for this audit or reconstruction; original raw exports and this alignment file suffice.')


def coverage():
    from audit_core import alignfile
    s = alignfile.stream
    return [
        s('data/Moticon_timeseries/raw/*.txt: left insole', 'reference',
          'each bilateral export is a separate session; its left insole is the time base.'),
        s('data/Moticon_timeseries/raw/*.txt: sampled right insole columns', 'corrected',
          'constant 10 ms row shift against left, estimated by the existing learned L/R model. A null correction '
          'means there is no usable scoring window; those recordings stay as exported.'),
        s('raw exports with a missing or entirely empty foot', 'not corrected',
          'cannot score L/R without two feet; individual files and reasons are listed in excluded.'),
        s('raw exports: sparse steps[] event columns', 'not corrected',
          'event codes stay as exported, including the HC_04/04_f export; rederive events from corrected signals '
          'if their timing is needed.'),
        s('data/Moticon/*vGRF*.csv', 'not corrected',
          'processed stance-normalized curves; no continuous time axis to align or independently validate.'),
        s('data/Moticon/*summary_parameters.csv and speed_correlated_features.txt', 'not corrected',
          'derived gait features rather than synchronized waveform streams.'),
        s('data/GaitREC/*.csv', 'not corrected',
          'separate force-plate cohort, not simultaneous reference recordings of these insole participants.'),
    ]


def model_provenance(out):
    """Portable model identity and hashes; remove storage locations from older manifests on republication."""
    path = out / 'model/provenance.json'
    provenance = json.loads(path.read_text())
    if provenance['source'] != MODEL_SOURCE:
        provenance['source'] = MODEL_SOURCE
        path.write_text(json.dumps(provenance, indent=2) + '\n')
    return provenance


def write_alignment(cfg):
    """paths.out/ALIGNMENT_FILE in the format of the audits' (audit_core.alignfile.write()): the model, coverage,
    caveats and per session its timing, correction and P(desync) as exported and corrected, from
    wipperman_corrected.csv."""
    from audit_core import alignfile
    out = resolve(cfg['paths']['out'])
    c = pd.read_csv(out / 'wipperman_corrected.csv')
    c = c[c['model'] == 'ours']
    from .data import inventory, take_of
    root = resolve(cfg['paths']['wipperman'])
    paths, excluded = inventory(root)
    files = {take_of(p): p.relative_to(root).as_posix() for p in paths}
    takes = _lr_report.recording_takes(c, files)
    flagged = lambda w, h: [k for k, t in takes.items() if t['p_desync'][w] and (t['p_desync'][w][h] or 0) >= 0.5]
    caveats = [
        alignfile.caveat('no ground truth', list(takes),
                         'no simultaneous independent reference is released. The correction is the best of three '
                         'bounded adaptive candidate neighbourhoods by a learned L/R score. Gait periodicity can produce competing '
                         'peaks; the model has not been calibrated on this cohort.',
                         'treat corrections as estimates and compare the before/after plot and score curve.'),
        alignfile.caveat('single-foot export', [t['take'] for t in excluded],
                         'one foot has no valid samples or no columns; L/R scoring is impossible.',
                         'use as exported; see excluded for the file and missing foot.'),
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
        alignfile.caveat('step event columns', ['HC_04/04_f'],
                         'sparse steps[] event codes stay on the original export timeline.',
                         'derive events again from the corrected right signals where timing matters.'),
        alignfile.caveat('constant shift only', list(takes),
                         'one constant shift per recording; drift and within-recording jumps are not fitted.',
                         'inspect local agreement throughout longer recordings before time-critical use.'),
    ]
    caveats += lr_refine.caveats(takes)
    alignfile.write(out / ALIGNMENT_FILE, cfg['_path'], sources(), coverage(), caveats,
                    description='Wipperman 2024: the right insole on the left insole\'s timeline, per insole '
                                'text session: all it takes to build the left/right aligned data from the raw '
                                'OpenGo exports (see model).',
                    model=ALIGNMENT_MODEL, provenance=model_provenance(out),
                    excluded=excluded, takes=takes)
    print(f'alignment file: {out / ALIGNMENT_FILE}')


def write(cfg):
    """paths.out/report.md and the alignment file; paths.out/config.yaml (this run's settings, which they record and
    the index links) is copied here first."""
    out = resolve(cfg['paths']['out'])
    out.mkdir(parents=True, exist_ok=True)
    config = Path(cfg['_path'])
    if config.resolve() != (out / 'config.yaml').resolve():
        shutil.copyfile(config, out / 'config.yaml')
    model = out / 'model'
    s = cfg['session']
    md = ['# Wipperman 2024 L/R sync audit', '',
          'Only the left and the right insole are aligned, one against the other, in every raw OpenGo insole '
          'text export; the ImbalanSense audit\'s L/R alignment encoder and two P(desync) heads are applied unchanged '
          f'(no retraining here). Two heads give P(desync): Platt on the zero-lag score, logistic on the sweep within '
          f'±{s["span_ms"]} ms (zero-lag and best score, |best shift|, peak sharpness). GaitREC is a separate '
          'force-plate cohort, not a simultaneous timing reference; processed curves and gait summaries stay as released.', '']
    from .data import inventory
    _, excluded = inventory(resolve(cfg['paths']['wipperman']))
    md += ['## Excluded raw exports', '', table(pd.DataFrame(excluded)[['take', 'file', 'reason']]), '',
           'All other raw exports have individual plots, including recordings without a usable moving window. '
           'HC ids and OA ids are separate subjects. HC recording suffix: repeat plus f/n/s speed; OA: D1/D85 visit.',
           '', 'Inference only: [model provenance and SHA-256 hashes](model/provenance.json). '
           'The encoder, normalization and calibrated heads are copied unchanged; no training or calibration here.',
           '', 'The old CoP [%] columns contain fractions (-0.46..0.41), matching the trained model without scaling.', '']
    md += model_sections(cfg, model)
    md += exported_sections(cfg, out)
    md += corrected_sections(cfg, out)
    md += shifted_sections(out)
    md += heads_sections(model)
    (out / 'report.md').write_text('\n'.join(md))
    print(f'report: {out / "report.md"}')
    write_alignment(cfg)


def model_sections(cfg, model):
    return _lr_report.model_sections(cfg, model, label='Wipperman')


def exported_sections(cfg, out):
    return _lr_report.exported_sections(cfg, out, dataset='wipperman', label='Wipperman',
                                        conditions=CONDITIONS, timing=TIMING, endpoint_proxy=True)


def corrected_sections(cfg, out):
    """Shared statistics with this dataset's established correction explanation."""
    def introduction(still_after):
        return [
              'The corrected session (the right foot moved by correction_rows) is scored again; the candidates are as '
              'exported (0), head (+start_off: both feet started together) and tail (+end_off: both ended together), '
              f'initial radius ±{cfg["wipperman"]["refine_ms"]} ms, rising boundaries expanded up to '
              f'{cfg["wipperman"]["max_refine_ms"]} ms (also capped by a quarter estimated stride), requiring score '
              'gain >=0.02 and rejecting whole/half-stride jumps. Weak selected scores <0.1 also get a bounded '
              '300 ms / 30%-stride valley-crossing search, requiring score >=0.5 and >=75% window support '
              '(at least 3 windows, best residual within 30 ms). The highest permitted score wins. Sessions still '
              f'flagged after: ' + ', '.join(f'{h} {n}' for h, n in still_after.items()) + '.', '']
    return _lr_report.corrected_sections(cfg, out, dataset='wipperman', introduction=introduction)


def shifted_sections(out):
    return _lr_report.shifted_sections(out, dataset='wipperman', label='Wipperman')


def heads_sections(model):
    return _lr_report.heads_sections(model, dataset='wipperman', label='Wipperman',
                                   alignment_file=ALIGNMENT_FILE, export_kind='raw OpenGo')
