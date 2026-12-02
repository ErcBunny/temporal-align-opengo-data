"""Apply the shared learned L/R model to Wipperman's bilateral raw exports, without retraining.
Uses audit_core.lr_refine's common-support anchor selection (selection_mode: simple, default) or legacy
bounded adaptive refinement (selection_mode: legacy). P(desync) is diagnostic, never the search objective.
"""

import json

from audit_core.lr_audit import (CORRECTED_COLUMNS, DATA_COLUMNS, MODELS, copy_model,
    print_session_summary, score_recordings, session_metadata as meta, signed, write_scores)
from audit_core.lr_score import Scorer

from .data import insole_files, read
from .settings import resolve


def prepare_model(cfg):
    """Use the shared model input contract for every inference dataset."""
    return copy_model(cfg)


def wide_span(cfg):
    """The wide sweep's half-width in frames (wipperman.sweep_ms)."""
    return cfg['wipperman']['sweep_ms'] // cfg['data']['grid_ms']


def run(cfg):
    """Score bilateral exports, retaining the established short-recording fallback."""
    out = resolve(cfg['paths']['out'])
    out.mkdir(parents=True, exist_ok=True)
    model_dir = prepare_model(cfg)
    sc = {model: Scorer(model_dir) for model in MODELS}
    heads = json.loads((model_dir / 'heads.json').read_text())
    span = wide_span(cfg)
    files = insole_files(resolve(cfg['paths']['wipperman']))
    scores = score_recordings(files, lambda path: read(path, cfg['data']['max_gap_frames']), cfg,
        sc, cfg['wipperman'], span, signed(cfg['wipperman']['inject_ms']), metadata=meta,
        selection_path=out / 'wipperman_selection.json')
    frame, corrected = write_scores(out, 'wipperman', scores, cfg, heads, span,
                                    columns=DATA_COLUMNS, corrected_columns=CORRECTED_COLUMNS)
    print_session_summary('Wipperman', frame, corrected)
    return out
