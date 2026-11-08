"""The audit of the GaitVibe sessions (data): the L/R score model trained by the ImbalanSense audit on every Stage 2
OpenGo insole text export, and with the right foot shifted further (gaitvibe.inject_ms, both signs).

Correction: audit_core.lr_refine's bounded adaptive search around 0/head/tail, with rising-boundary
expansion, score-gain and gait-period guards, and a window-confirmed weak-peak fallback. Candidate-centred
sweeps cover hypotheses outside the wide curve; shorter windows handle long gaps. R'[i] = R[i + c].
The corrected recording is scored again; P(desync) is diagnostic, never the selection objective.

Writes to paths.out: model/ (the encoder and heads copied from paths.model, the model-level tables and the corpus
tables it reports), gaitvibe.csv (per session and shift: features and P(desync) per head), gaitvibe_curves.npz (per
session the mean curve over the wide sweep, and around a correction beyond it) and gaitvibe_corrected.csv (per session:
the correction and P(desync) before and after per head)."""

import json

from audit_core import lr_audit as _lr_audit
from audit_core.lr_audit import (CORRECTED_COLUMNS, DATA_COLUMNS, MODELS,
    copy_model as prepare_model, print_session_summary, score_recordings,
    session_metadata as meta, signed, write_scores)
from audit_core.lr_score import Scorer

from .data import insole_files, read
from .settings import resolve

# Compatibility export of the model bundle's original public file list.
MODEL_FILES = _lr_audit.MODEL_FILES


def wide_span(cfg):
    """The wide sweep's half-width in frames (gaitvibe.sweep_ms)."""
    return cfg['gaitvibe']['sweep_ms'] // cfg['data']['grid_ms']


def run(cfg):
    """Score and correct every session using the shared L/R inference pipeline."""
    out = resolve(cfg['paths']['out'])
    out.mkdir(parents=True, exist_ok=True)
    model_dir = prepare_model(cfg)
    sc = {model: Scorer(model_dir) for model in MODELS}
    heads = json.loads((model_dir / 'heads.json').read_text())
    span = wide_span(cfg)
    files = insole_files(resolve(cfg['paths']['gaitvibe']))
    scores = score_recordings(files, lambda path: read(path, cfg['data']['max_gap_frames']), cfg,
        sc, cfg['gaitvibe'], span, signed(cfg['gaitvibe']['inject_ms']), metadata=meta)
    frame, corrected = write_scores(out, 'gaitvibe', scores, cfg, heads, span,
                                    columns=DATA_COLUMNS, corrected_columns=CORRECTED_COLUMNS)
    print_session_summary('GaitVibe', frame, corrected)
    return out
