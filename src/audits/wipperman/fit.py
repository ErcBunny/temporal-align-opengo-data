"""Apply the existing ImbalanSense L/R model to Wipperman's bilateral raw exports, without retraining.
Refine rising candidate boundaries; weak internal peaks get a bounded, window-confirmed fallback.
The raw-score gain and gait-period guards do not use P(desync) as an optimization target.
"""

import hashlib
import json

from audit_core.lr_audit import (CORRECTED_COLUMNS, DATA_COLUMNS, MODELS, copy_model,
    print_session_summary, score_recordings, session_metadata as meta, signed, write_scores)
from audit_core.lr_score import Scorer

from .data import insole_files, read
from .settings import MODEL_SOURCE, resolve


def prepare_model(cfg):
    """Copy the trained artifacts unchanged and record hashes proving their provenance; no training stage."""
    dst = copy_model(cfg)
    import yaml
    model_cfg = yaml.safe_load((dst / 'config.yaml').read_text())
    for key in ('grid_ms', 'channels', 'window_samples'):
        if model_cfg['data'][key] != cfg['data'][key]:
            raise SystemExit(f'data.{key} must match the trained model')
    manifest = dict(source=MODEL_SOURCE, training=False, calibration=False,
                    sha256={name: hashlib.sha256((dst / name).read_bytes()).hexdigest()
                            for name in ('best.pt', 'norm.npz', 'heads.json', 'config.yaml')})
    (dst / 'provenance.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return dst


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
        sc, cfg['wipperman'], span, signed(cfg['wipperman']['inject_ms']), metadata=meta, short_sweep=True)
    frame, corrected = write_scores(out, 'wipperman', scores, cfg, heads, span,
                                    columns=DATA_COLUMNS, corrected_columns=CORRECTED_COLUMNS)
    print_session_summary('Wipperman', frame, corrected)
    return out
