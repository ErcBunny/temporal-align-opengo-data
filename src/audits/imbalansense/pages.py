"""The interactive pages in paths.out, as the audits' (audit_core's page shell, figures and index):

- index.html: the notes (model, training, calibration, ImbalanSense) and the table of the ImbalanSense recordings;
- <user>/<recording>.html: both feet's total force as exported (before) and with the right foot moved by our model's
  correction (after; bounded adaptive refinement) on one time axis, and below them the model's curve (the alignment
  score against the right foot's shift) with the candidates (0, +start_off, +end_off) and the correction;
- training.html, calibration.html (held-out test sessions) and imbalansense.html (the recordings together)."""

import html

import numpy as np

from audit_core import lr_pages as _lr_pages
from audit_core.lr_pages import apply_display, num, p_text
import pandas as pd

from audit_core.lr_refine import REFINEMENT_COLUMNS, description

from audit_core.lr_report import OUTPUTS

from .settings import physical_cores, resolve
from .report import LABELS, label_of, timing_text

roc = _lr_pages.roc

TITLE = 'ImbalanSense (Liu 2026) L/R sync audit'
OUTPUT_COLORS = _lr_pages.OUTPUT_COLORS
MODEL_COLORS = _lr_pages.MODEL_COLORS
SVG_MAX_POINTS = _lr_pages.SVG_MAX_POINTS


# --------------------------------------------------------------------------------------------------------------------
# One recording
# --------------------------------------------------------------------------------------------------------------------


def recording_page(args):
    """Adapt recording identifiers and probabilities to the common L/R page."""
    from .data import read
    cfg, path, subject, recording, curves, info, previous, following, out = args
    row = dict(info, logit_before=info['ours_before'], logit_after=info['ours_after'])
    note = (f'P(desync) after: logistic {p_text(info["ours_after"])}, '
            f'Platt {p_text(info["platt_after"])}')
    return _lr_pages.recording_page((cfg, path, recording, curves, row, previous, following, out),
        read=read, max_gap_frames=cfg['data']['max_gap_frames'], unit='recording',
        figure_title=f'{recording} · {info["condition"]} · block {info["intensity"]}',
        destination=out / subject / f'{recording}.html', after_note=note, mark_outside=True)


# --------------------------------------------------------------------------------------------------------------------
# The summary pages (plain plotly, one figure each)
# --------------------------------------------------------------------------------------------------------------------
def summary_page(fig, path, title, note=''):
    return _lr_pages.summary_page(fig, path, title, dataset='imbalansense', label='ImbalanSense', note=note)


def training_page(out, model):
    fig, epochs, best = _lr_pages.training_figure(model)
    summary_page(
        fig, out / 'training.html',
        f'Model training: the shared L/R encoder on audited public datasets ({epochs} epochs; best.pt at epoch '
        f'{best}, dashed); no ImbalanSense data, no retraining here',
        note='The L/R encoder and the two P(desync) heads were trained once by the standalone L/R trainer '
             '(src/train_lr.py, cfg/train_lr.yaml). ImbalanSense is not part of that training corpus: this audit '
             'only applies the trained model. This page shows that training run.')


def calibration_page(out, model, cfg):
    fig, n = _lr_pages.calibration_figure(model, cfg, OUTPUTS, LABELS, threshold_format='')
    summary_page(
        fig, out / 'calibration.html',
        f'Model calibration: the audited public datasets\' held-out test subjects ({n} sessions, the right foot '
        'shifted); no ImbalanSense data',
        note='These are sessions of the held-out test subjects of the datasets selected in cfg/train_lr.yaml, each '
             'with the right foot shifted; the heads were fitted on their validation subjects. ImbalanSense has no '
             'left/right ground truth, so it is not part of this calibration: this audit only scores its recordings '
             'with it.')


def imbalansense_page(out, cfg, table):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    im = pd.read_csv(out / 'imbalansense.csv')
    d0 = im[(im['shift_ms'] == 0) & (im['n_windows'] > 0)]
    cd = pd.read_csv(out / 'imbalansense_corrected.csv')
    span = cfg['session']['span_ms']
    fig = make_subplots(rows=2, cols=2, vertical_spacing=0.14, subplot_titles=(
        f'as exported: the sweep\'s best shift against the end offset (|end offset| <= {span} ms)',
        'P(desync) (logistic) before and after our correction',
        'share flagged against the shift added to the export', 'the correction (candidates whose peak it is)'))
    for mo in ('ours',):
        g = d0[(d0['model'] == mo) & (d0['end_off_ms'].abs() <= span)]
        fig.add_trace(go.Scatter(x=g['end_off_ms'], y=g['best_ms'], mode='markers', name='best shift',
                                 marker=dict(color=MODEL_COLORS[mo], size=6, opacity=0.6), text=g['recording'],
                                 hovertemplate='%{text}: end offset %{x:.0f} ms, best shift %{y:.0f} ms'), 1, 1)
    fig.add_trace(go.Scatter(x=[-span, span], y=[-span, span], mode='lines', name='best shift = end offset',
                             line=dict(dash='dash', color='#999999')), 1, 1)
    g = cd[(cd['model'] == 'ours') & cd['p_logit'].notna()]
    for when, color in (('before', '#EF553B'), ('after', '#00CC96')):
        fig.add_trace(go.Histogram(x=g[g['when'] == when]['p_logit'], name=f'P(desync) {when}', nbinsx=20,
                                   marker_color=color, opacity=0.6), 1, 2)
    for (mo, col), color in zip(OUTPUTS, OUTPUT_COLORS):
        gg = im[(im['model'] == mo) & (im['n_windows'] > 0)]
        k = gg.groupby(gg['shift_ms'].abs())[col].apply(lambda v: (v >= 0.5).mean())
        fig.add_trace(go.Scatter(x=k.index, y=k.values, name=LABELS[(mo, col)], mode='lines+markers',
                                 line_color=color), 2, 1)
    v = table['candidate'].replace('', 'undecidable').value_counts()
    fig.add_trace(go.Bar(x=v.values, y=v.index, orientation='h', name='correction', marker_color='#636EFA',
                         showlegend=False), 2, 2)
    fig.update_layout(barmode='overlay', height=900)
    fig.update_xaxes(title_text='end offset (ms)', row=1, col=1)
    fig.update_yaxes(title_text='best shift (ms)', row=1, col=1)
    fig.update_xaxes(title_text='P(desync)', row=1, col=2)
    fig.update_xaxes(title_text='|added shift| (ms)', row=2, col=1)
    fig.update_yaxes(title_text='share flagged', row=2, col=1)
    fig.update_xaxes(title_text='recordings', row=2, col=2)
    summary_page(fig, out / 'imbalansense.html', f'ImbalanSense: {len(table)} recordings')


# --------------------------------------------------------------------------------------------------------------------
# Index
# --------------------------------------------------------------------------------------------------------------------
def index_notes(out, cfg, table):
    from audit_core.indexnotes import coverage_sections, section
    from .report import ALIGNMENT_FILE
    model = out / 'model'
    ev = pd.read_csv(model / 'evaluation.csv')
    ev = ev[ev['dataset'] == 'all']
    s = cfg['session']
    m = pd.read_csv(model / 'metrics.csv')
    from audit_core import lr_snapshot
    tables = lr_snapshot.tables(model)
    corpus = pd.concat([pd.read_csv(path) for path in tables.values()])
    hours = corpus['length'].sum() * cfg['data']['grid_ms'] / 3.6e6
    held = [f'{label_of(r.model, r.head)}: AUROC {r.auroc:.3f}, false alarms {100 * r.fpr:.1f}%, detected '
            f'{100 * r.tpr:.1f}%' for r in ev.itertuples()]
    n_flag = int((table['ours_before'] >= 0.5).sum())
    sections = coverage_sections(out / ALIGNMENT_FILE) + [
        section('Model', 'the shared L/R alignment encoder (MoCo v3), trained by src/train_lr.py on the audited '
                'public datasets', [
            f'Positives: {hours:.1f} h of {", ".join(tables)} with each foot moved onto its '
            'reference clock by its audit correction: in sync by construction. Only windows where both feet move.',
            'Negatives: the right foot shifted 30-200 ms (never near a whole or half stride).',
            'A recording\'s curve: the score of L[i] against R[i + s] per shift s, averaged over its usable windows. '
            f'P(desync): a Platt head on the zero-lag score and a logistic head on the sweep within ±{s["span_ms"]} '
            'ms (zero-lag and best score, |best shift|, peak sharpness), fitted on held-out subjects.']),
        section('Training', f'{len(m)} epochs, best validation AUROC {m["val_auc"].max():.4f} per window: '
                '<a href="training.html">training</a>', ['Details: <a href="report.md">report.md</a>.']),
        section('Calibration', f'held-out test subjects, synced: |shift| <= {s["synced_max_ms"]} ms, desynced: >= '
                f'{s["desync_min_ms"]} ms: <a href="calibration.html">calibration</a>', held),
        section('ImbalanSense', f'{len(table)} recordings; the logistic head flags {n_flag} as desynced: '
                '<a href="imbalansense.html">summary</a>', [
                    timing_text() + ' Offsets: when the right foot starts / ends after the left (ms).',
                    description(cfg['imbalansense']),
                    'Click a recording for its page: before, after and the shift search.',
                    'Hatched: undecidable (no window where both feet move, or too short for the sweep).']),
    ]
    return (f'<h3>{TITLE} ({len(table)} recordings) <span class="sub">· settings: <a href="config.yaml">'
            f'config.yaml</a> · <a href="report.md">report.md</a> · alignment file: <a href="{ALIGNMENT_FILE}">'
            f'{ALIGNMENT_FILE}</a> · click a column header to sort · click a '
            f'triangle below for details</span></h3><div class="notes">{"".join(sections)}</div>')


def write_index(out, cfg, table):
    from audit_core import indexpage
    columns = [('', ['Recording']), ('Recording', ['User', 'Condition', 'Block', 'Timing']),
               ('P(desync) as exported', ['Logistic', 'Platt']),
               ('Our correction', ['Shift (ms)', 'Candidate', 'P(desync) after']),
               ('Right after left (ms)', ['Start', 'End'])]
    rows = []
    for r in table.itertuples():
        cells = [[f'<a href="{html.escape(r.subj)}/{html.escape(r.recording)}.html">{html.escape(r.recording)}</a>'],
                 html.escape(str(r.user)), html.escape(str(r.condition)), html.escape(str(r.intensity)), r.timing,
                 num(r.ours_before), num(r.platt_before),
                 num(r.correction_ms, '{:.0f}'), html.escape(r.candidate or ''), num(r.ours_after),
                 num(r.start_off_ms, '{:.0f}'), num(r.end_off_ms, '{:.0f}')]
        undecidable = not np.isfinite(r.ours_before)
        rows.append((cells, [False] * 5 + [undecidable] * 5 + [False] * 2))
    indexpage.write_index(out, TITLE, index_notes(out, cfg, table), columns, rows)


def write(cfg):
    out = resolve(cfg['paths']['out'])
    apply_display(cfg)
    cd = pd.read_csv(out / 'imbalansense_corrected.csv')
    one = lambda mo, when, col: cd[(cd['model'] == mo) & (cd['when'] == when)].set_index('recording')[col]
    base = cd.drop_duplicates('recording').set_index('recording')
    table = base[['user', 'condition', 'intensity', 'timing', 'start_off_ms', 'end_off_ms', 'correction_ms',
                  'candidate'] + REFINEMENT_COLUMNS].copy()
    table['ours_before'] = one('ours', 'before', 'p_logit')
    table['ours_after'] = one('ours', 'after', 'p_logit')
    table['platt_before'] = one('ours', 'before', 'p_platt')
    table['platt_after'] = one('ours', 'after', 'p_platt')
    table = table.reset_index().sort_values(['user', 'recording'])
    table['candidate'] = table['candidate'].fillna('')
    table['subj'] = table['user'].astype(str)
    model = out / 'model'
    training_page(out, model)
    calibration_page(out, model, cfg)
    imbalansense_page(out, cfg, table)
    write_index(out, cfg, table)

    z = np.load(out / 'imbalansense_curves.npz')
    at = {rid: k for k, rid in enumerate(z['recording'])}
    root = resolve(cfg['paths']['imbalansense']) / 'raw_recordings'
    names = [f'{r.subj}/{r.recording}' for r in table.itertuples()]
    jobs = []
    for k, r in enumerate(table.itertuples()):
        j = at[r.recording]
        jobs.append((cfg, root / f'{r.recording}.txt', r.subj, r.recording,
                     _lr_pages.curve_at(z, j), r._asdict(),
                     names[k - 1] if k else None, names[k + 1] if k + 1 < len(names) else None, out))
    z.close()
    _lr_pages.write_recording_jobs(jobs, recording_page, physical_cores(),
                                  progress_every=200, unit='recording')
    print(f'pages: {out / "index.html"}', flush=True)
