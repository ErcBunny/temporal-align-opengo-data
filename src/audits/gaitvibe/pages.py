"""The interactive pages in paths.out, as the audits' (audit_core's page shell, figures and index):

- index.html: the notes (sources, coverage, caveats, model, training, calibration, GaitVibe) and the table of the
  74 sessions;
- P<k>/<condition>.html: both feet's total force as exported (before) and with the right foot moved by our model's
  correction (after) on one time axis, and below them the model's curve (the alignment score against the right
  foot's shift) with the candidates (0, +start_off, +end_off) and the correction;
- training.html, calibration.html (held-out test sessions) and gaitvibe.html (the sessions together)."""


import pandas as pd

from audit_core import lr_pages as _lr_pages
from audit_core.lr_pages import apply_display, write_session_index
from audit_core.lr_refine import REFINEMENT_COLUMNS, description

from .report import ALIGNMENT_FILE, LABELS, OUTPUTS, after_probability_notes, label_of, timing_text
from .settings import physical_cores, resolve

num = _lr_pages.num

p_text = _lr_pages.p_text
roc = _lr_pages.roc

TITLE = 'GaitVibe (Dong 2026) L/R sync audit'
OUTPUT_COLORS = _lr_pages.OUTPUT_COLORS
MODEL_COLORS = _lr_pages.MODEL_COLORS
SVG_MAX_POINTS = _lr_pages.SVG_MAX_POINTS


# --------------------------------------------------------------------------------------------------------------------
# One session
# --------------------------------------------------------------------------------------------------------------------


def recording_page(args):
    """Read this dataset's recording and render its shared L/R diagnostics."""
    from .data import read
    return _lr_pages.recording_page(args, read=read, max_gap_frames=args[0]['data']['max_gap_frames'])


# --------------------------------------------------------------------------------------------------------------------
# The summary pages (plain plotly, one figure each)
# --------------------------------------------------------------------------------------------------------------------
def summary_page(fig, path, title, note=''):
    return _lr_pages.summary_page(fig, path, title, dataset='gaitvibe', label='GaitVibe', note=note)


def training_page(out, model):
    fig, epochs, best = _lr_pages.training_figure(model)
    datasets = ', '.join(p.stem for p in sorted((model / 'corpus').glob('*.csv')))
    summary_page(
        fig, out / 'training.html',
        f'Model training: the shared L/R encoder on audited public datasets ({epochs} epochs; best.pt at epoch '
        f'{best}, dashed); no ImbalanSense or GaitVibe data, no retraining here',
        note='The L/R encoder and the two P(desync) heads were trained once, by the standalone L/R trainer '
             f'(src/train_lr.py, cfg/train_lr.yaml), on {datasets} (each foot moved onto its reference clock by its '
             'audit correction). ImbalanSense and GaitVibe are not part of that training corpus: both audits only '
             'apply the trained model. This page shows that training run.')


def calibration_page(out, model, cfg):
    fig, n = _lr_pages.calibration_figure(model, cfg, OUTPUTS, LABELS)
    datasets = ', '.join(p.stem for p in sorted((model / 'corpus').glob('*.csv')))
    summary_page(
        fig, out / 'calibration.html',
        f'Model calibration: the audited public datasets\' held-out test subjects ({n} sessions, the right foot '
        'shifted); no ImbalanSense or GaitVibe data',
        note=f'These are sessions of the held-out test subjects of {datasets}, each with the right foot shifted; the '
             'heads were fitted on the validation subjects of those datasets. Neither ImbalanSense nor GaitVibe has '
             'L/R ground truth, so neither is part of this calibration: both audits only score their sessions with it.')


def gaitvibe_page(out, cfg, table):
    fig = _lr_pages.session_figure(out, cfg, table, dataset='gaitvibe', outputs=OUTPUTS, labels=LABELS)
    summary_page(fig, out / 'gaitvibe.html', f'GaitVibe: {len(table)} sessions')


# --------------------------------------------------------------------------------------------------------------------
# Index
# --------------------------------------------------------------------------------------------------------------------
def index_notes(out, cfg, table):
    from audit_core.indexnotes import coverage_sections, section
    model = out / 'model'
    ev = pd.read_csv(model / 'evaluation.csv')
    ev = ev[ev['dataset'] == 'all']
    s = cfg['session']
    m = pd.read_csv(model / 'metrics.csv')
    corpus = pd.concat([pd.read_csv(p) for p in sorted((model / 'corpus').glob('*.csv'))])
    hours = corpus['length'].sum() * cfg['data']['grid_ms'] / 3.6e6
    datasets = ', '.join(p.stem for p in sorted((model / 'corpus').glob('*.csv')))
    held = [f'{label_of(r.model, r.head)}: AUROC {r.auroc:.3f}, false alarms {100 * r.fpr:.1f}%, detected '
            f'{100 * r.tpr:.1f}%' for r in ev.itertuples()]
    n_flag = int((table['logit_before'] >= 0.5).sum())
    after_summary, after_notes = after_probability_notes(cfg, out)
    sections = coverage_sections(out / ALIGNMENT_FILE) + [
        section('High after-correction probabilities', after_summary, after_notes),
        section('Model', 'the shared L/R alignment encoder (MoCo v3), trained by src/train_lr.py, applied unchanged', [
            f'Positives: {hours:.1f} h of {datasets} with each foot moved onto its reference clock by its audit '
            'correction: in sync by construction. Only windows where both feet move.',
            'Negatives: the right foot shifted 30-200 ms (never near a whole or half stride).',
            'A session\'s curve: the score of L[i] against R[i + s] per shift s, averaged over its usable windows. '
            f'P(desync): a Platt head on the zero-lag score and a logistic head on the sweep within ±{s["span_ms"]} '
            'ms (zero-lag and best score, |best shift|, peak sharpness), fitted on the audited public datasets\' '
            'validation subjects and applied here unchanged.']),
        section('Training', f'the shared model\'s training on audited public datasets (ImbalanSense and GaitVibe '
                f'are not in the corpus): {len(m)} epochs, best validation AUROC {m["val_auc"].max():.4f} per window '
                '(GaitVibe is not retrained): <a href="training.html">training</a>',
                ['Details: <a href="report.md">report.md</a>.']),
        section('Calibration', f'the audited public datasets\' held-out test subjects (ImbalanSense and GaitVibe '
                f'are not part of it): synced: |shift| <= {s["synced_max_ms"]:g} ms, desynced: >= '
                f'{s["desync_min_ms"]:g} ms: <a href="calibration.html">calibration</a>', held),
        section('GaitVibe', f'{len(table)} sessions; the logistic head flags {n_flag} as desynced: '
                '<a href="gaitvibe.html">summary</a>', [
                    'Only the two insoles are aligned: the dataset\'s Vicon and geophone streams are not synced to '
                    'the insole exports and are left as released.',
                    timing_text() + ' Offsets: when the right foot starts / ends after the left (ms).',
                    description(cfg['gaitvibe']),
                    'Click a session for its page: before, after and the shift search.',
                    'Hatched: undecidable (no window where both feet move).'])]
    return (f'<h3>{TITLE} ({len(table)} sessions) <span class="sub">· settings: <a href="config.yaml">'
            f'config.yaml</a> · <a href="report.md">report.md</a> · alignment file: <a href="{ALIGNMENT_FILE}">'
            f'{ALIGNMENT_FILE}</a> · click a column header to sort · click a '
            f'triangle below for details</span></h3><div class="notes">{"".join(sections)}</div>')


def write_index(out, cfg, table):
    return write_session_index(out, cfg, table, TITLE, index_notes(out, cfg, table))


def write(cfg):
    """Render release pages from unchanged scores and this dataset's metadata."""
    from .data import insole_files, take_of
    out = resolve(cfg['paths']['out'])
    apply_display(cfg)
    table, curves = _lr_pages.session_table(out, 'gaitvibe', REFINEMENT_COLUMNS)
    with curves:
        training_page(out, out / 'model')
        calibration_page(out, out / 'model', cfg)
        gaitvibe_page(out, cfg, table)
        write_index(out, cfg, table)
        paths = {take_of(p): p for p in insole_files(resolve(cfg['paths']['gaitvibe']))}
        jobs = _lr_pages.session_jobs(cfg, out, table, curves, paths)
    _lr_pages.write_recording_jobs(jobs, recording_page, physical_cores())
    print(f'pages: {out / "index.html"}', flush=True)
