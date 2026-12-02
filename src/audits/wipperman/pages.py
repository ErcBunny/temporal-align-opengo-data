"""Wipperman L/R pages: index, per-recording before/after/shift-search plots, shared training and calibration,
and dataset summary, using audit_core's figure and page components as GaitVibe does."""

import html
import json

import numpy as np

import pandas as pd

from audit_core import lr_pages as _lr_pages
from audit_core.lr_pages import apply_display, p_text, write_session_index
from audit_core.lr_refine import description
from .report import ALIGNMENT_FILE, LABELS, OUTPUTS, label_of, timing_text
from .settings import physical_cores, resolve

num = _lr_pages.num

roc = _lr_pages.roc

TITLE = 'Wipperman 2024 L/R sync audit'
OUTPUT_COLORS = _lr_pages.OUTPUT_COLORS
MODEL_COLORS = _lr_pages.MODEL_COLORS
SVG_MAX_POINTS = _lr_pages.SVG_MAX_POINTS


# --------------------------------------------------------------------------------------------------------------------
# One session
# --------------------------------------------------------------------------------------------------------------------


def recording_page(args):
    """Read this dataset's recording and render its shared L/R diagnostics."""
    from .data import read
    note = None
    if args[4]['correction_ms'] is not None and np.isfinite(args[4]['correction_ms']) and args[4]['rescue_status'] == 'accepted':
        row = args[4]
        note = (f'P(desync) after: logistic {p_text(row["logit_after"])}, Platt {p_text(row["platt_after"])}'
                f'; weak-peak fallback: {row["rescue_vote_fraction"]:.0%} support in {row["rescue_windows"]:.0f} windows')
    return _lr_pages.recording_page(args, read=read, max_gap_frames=args[0]['data']['max_gap_frames'], exported_clock='exported time grid', after_note=note)


# --------------------------------------------------------------------------------------------------------------------
# The summary pages (plain plotly, one figure each)
# --------------------------------------------------------------------------------------------------------------------
def summary_page(fig, path, title, note=''):
    return _lr_pages.summary_page(fig, path, title, dataset='wipperman', label='Wipperman', note=note)


def training_page(out, model):
    fig, epochs, best = _lr_pages.training_figure(model)
    datasets = ', '.join(p.stem for p in sorted((model / 'corpus').glob('*.csv')))
    summary_page(
        fig, out / 'training.html',
        f'Model training: the shared L/R encoder on audited public datasets ({epochs} epochs; best.pt at epoch '
        f'{best}, dashed); no ImbalanSense or Wipperman data, no retraining here',
        note='The L/R encoder and the two P(desync) heads were trained once, by the standalone L/R trainer '
             f'(src/train_lr.py, cfg/train_lr.yaml), on {datasets} (each foot moved onto its reference clock by its '
             'audit correction). ImbalanSense and Wipperman are not part of that training corpus: both audits only '
             'apply the trained model. This page shows that training run.')


def calibration_page(out, model, cfg):
    fig, n = _lr_pages.calibration_figure(model, cfg, OUTPUTS, LABELS)
    datasets = ', '.join(p.stem for p in sorted((model / 'corpus').glob('*.csv')))
    summary_page(
        fig, out / 'calibration.html',
        f'Model calibration: the audited public datasets\' held-out test subjects ({n} sessions, the right foot '
        'shifted); no ImbalanSense or Wipperman data',
        note=f'These are sessions of the held-out test subjects of {datasets}, each with the right foot shifted; the '
             'heads were fitted on the validation subjects of those datasets. Neither ImbalanSense nor Wipperman has '
             'L/R ground truth, so neither is part of this calibration: both audits only score their sessions with it.')


def wipperman_page(out, cfg, table):
    fig = _lr_pages.session_figure(out, cfg, table, dataset='wipperman', outputs=OUTPUTS, labels=LABELS)
    summary_page(fig, out / 'wipperman.html', f'Wipperman: {len(table)} sessions')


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
    align = json.loads((out / ALIGNMENT_FILE).read_text())
    excluded = align['excluded']
    selection_section = (
        section('Common-support selection',
                f'search radius ±{cfg["wipperman"]["common_support_radius_ms"]} ms around valid 0/head/tail anchors', [
                    description(cfg['wipperman']),
                    'Selection details and common-support window indices are recorded in the alignment file '
                    'and selection-support artifact.'])
        if cfg['wipperman']['selection_mode'] == 'simple' else
        section('Adaptive refinement', 'bounded extension of still-rising candidate boundaries', [
            f'Start at ±{cfg["wipperman"]["refine_ms"]} ms around 0/head/tail. Grow only while the edge score '
            f'continues rising; cap at {cfg["wipperman"]["max_refine_ms"]} ms and '
            f'{100 * cfg["wipperman"]["stride_fraction"]:.0f}% of the estimated stride. '
            f'Require raw-score gain ≥{cfg["wipperman"]["min_score_gain"]:g}; reject changes within '
            f'{cfg["wipperman"]["alias_tolerance_ms"]} ms of whole/half strides. P(desync) does not select corrections.',
            f'Weak-peak fallback: selected raw score <{cfg["wipperman"]["weak_score_max"]:g}; '
            f'complete anchor neighbourhoods within {cfg["wipperman"]["rescue_max_ms"]} ms / '
            f'{100*cfg["wipperman"]["rescue_stride_fraction"]:.0f}% stride. Require score '
            f'≥{cfg["wipperman"]["rescue_min_score"]:g} and ≥{100*cfg["wipperman"]["rescue_vote_fraction"]:.0f}% '
            f'support in at least {cfg["wipperman"]["rescue_min_windows"]} windows '
            f'(best residual within {cfg["wipperman"]["rescue_vote_tolerance_ms"]} ms). '
            'Weak_peak_recovered means that fallback passed all checks.',
            'Refinement status: expanded = accepted extension; initial = fixed-radius choice retained; '
            'small_gain = extension not strong enough; periodic_ambiguity = possible cycle jump rejected; '
            'refinement_limit = still rising at the cap. Details are recorded in the alignment file and '
            'the individual session pages.'])
    )
    sections = coverage_sections(out / ALIGNMENT_FILE) + [
        section('Excluded raw exports', f'{len(excluded)} single-foot recordings; L/R scoring unavailable',
                [html.escape(f"{t['take']}: {t['reason']} ({t['file']})") for t in excluded]),
        section('Raw channels and sessions', 'HC repeats and OA visits are scored separately', [
            'HC_<id>/<repeat>_<f|n|s>: fast, normal, slow; OA_<id>/<D1|D85>: study visit. '
            'Subject ids include cohort to keep HC and OA distinct.',
            'CoP headers say [%] but store fractions; no scaling is applied.',
            'The model was calibrated on other datasets. Endpoint differences are hypotheses, not ground truth. '
            'After-correction probabilities are a consistency check using the same learned score.']),
        selection_section,
        section('High after-correction probabilities', 'the main after column is logistic; both heads are in the session pages', [
            'Platt uses the absolute zero-lag score; logistic also sees the peak location and shape. A high Platt '
            'value can remain even at the full-sweep maximum. Scores and probabilities are preserved, not forced down.',
            'Both heads and the score curve are shown on each session page; the alignment file lists the '
            'remaining flags and their caveats.']),
        section('Model', 'the shared L/R alignment encoder (MoCo v3), trained by src/train_lr.py, applied unchanged', [
            f'Positives: {hours:.1f} h of {datasets} with each foot moved onto its reference clock by its audit '
            'correction: in sync by construction. Only windows where both feet move.',
            'Negatives: the right foot shifted 30-200 ms (never near a whole or half stride).',
            'A session\'s curve: the score of L[i] against R[i + s] per shift s, averaged over its usable windows. '
            f'P(desync): a Platt head on the zero-lag score and a logistic head on the sweep within ±{s["span_ms"]} '
            'ms (zero-lag and best score, |best shift|, peak sharpness), fitted on the audited public datasets\' '
            'validation subjects and applied here unchanged.']),
        section('Training', f'the shared model\'s training on audited public datasets (ImbalanSense and Wipperman '
                f'are not in the corpus): {len(m)} epochs, best validation AUROC {m["val_auc"].max():.4f} per window '
                '(Wipperman is not retrained): <a href="training.html">training</a>',
                ['Details: <a href="report.md">report.md</a>.']),
        section('Calibration', f'the audited public datasets\' held-out test subjects (ImbalanSense and Wipperman '
                f'are not part of it): synced: |shift| <= {s["synced_max_ms"]:g} ms, desynced: >= '
                f'{s["desync_min_ms"]:g} ms: <a href="calibration.html">calibration</a>', held),
        section('Wipperman', f'{len(table)} sessions; the logistic head flags {n_flag} as desynced: '
                '<a href="wipperman.html">summary</a>', [
                    'Only bilateral raw insole exports are aligned. GaitREC is a separate cohort; processed vGRF '
                    'curves and summary features are left as released. No independent timing ground truth.',
                    timing_text() + ' Offsets: when the right foot starts / ends after the left (ms).',
                    'Correction: our model\'s choice among as exported, head (both feet started together: +start '
                    'offset) and tail (both ended together: +end offset), '
                    + ('using the valid-anchor common-support search described above. '
                       if cfg['wipperman']['selection_mode'] == 'simple'
                       else 'with bounded adaptive neighbourhoods as described above. ')
                    + 'After: P(desync) of the corrected session (a consistency '
                      'check: the correction sits on a peak of the same curve).',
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
    table, curves = _lr_pages.session_table(out, 'wipperman', ('initial_correction_ms', 'refinement_ms', 'refinement_limit_ms',
         'refinement_status', 'score_gain', 'rescue_status', 'rescue_vote_fraction', 'rescue_windows'))
    with curves:
        training_page(out, out / 'model')
        calibration_page(out, out / 'model', cfg)
        wipperman_page(out, cfg, table)
        write_index(out, cfg, table)
        paths = {take_of(p): p for p in insole_files(resolve(cfg['paths']['wipperman']))}
        jobs = _lr_pages.session_jobs(cfg, out, table, curves, paths)
    _lr_pages.write_recording_jobs(jobs, recording_page, physical_cores())
    print(f'pages: {out / "index.html"}', flush=True)
