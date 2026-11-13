"""The audit of the ImbalanSense recordings (data): the shared L/R model on every recording as exported, and with the
right foot shifted further (imbalansense.inject_ms, both signs). The model is copied from paths.model; nothing here
trains or recalibrates it.

Correction: audit_core.lr_refine's bounded adaptive search around 0/head/tail, with rising-boundary
expansion, score-gain and gait-period guards, and a window-confirmed weak-peak fallback. Candidate-centred
sweeps cover hypotheses outside the wide curve; shorter windows handle long gaps. R'[i] = R[i + c].
The corrected recording is scored again; P(desync) is diagnostic, never the selection objective.

Writes to paths.out: model/ (the encoder and heads copied from paths.model, the model-level tables and the corpus
tables it reports), imbalansense.csv (per recording and shift: features and P(desync) per head), imbalansense_curves.npz
(per recording the mean curve over the wide span, and around a correction beyond it) and imbalansense_corrected.csv
(per recording: the correction and P(desync) before and after per head)."""

import json

import pandas as pd

from audit_core.lr_audit import (CORRECTED_COLUMNS, DATA_COLUMNS, MODELS, copy_model as prepare_model,
    recording_columns, score_recordings, signed, write_scores)
from audit_core.lr_score import Scorer

from .data import read
from .settings import resolve


def wide_span(cfg):
    """The wide sweep's half-width in frames (imbalansense.sweep_ms)."""
    return cfg['imbalansense']['sweep_ms'] // cfg['data']['grid_ms']


def run(cfg):
    """Score recordings with the same pipeline used by the other inference-only L/R audits."""
    out = resolve(cfg['paths']['out'])
    out.mkdir(parents=True, exist_ok=True)
    model_dir = prepare_model(cfg)
    sc = {model: Scorer(model_dir) for model in MODELS}
    heads = json.loads((model_dir / 'heads.json').read_text())
    span = wide_span(cfg)
    root = resolve(cfg['paths']['imbalansense'])
    metadata = pd.read_csv(root / 'metadata.csv').set_index('recording_id')

    def recording(path):
        left, right, bad, timing = read(path, cfg['data']['max_gap_frames'])
        recording_id = path.stem
        info = dict(timing, recording=recording_id)
        if recording_id in metadata.index:
            row = metadata.loc[recording_id]
            info.update(user=row['user'], condition=row['condition'], intensity=row['intensity'])
        return left, right, bad, info

    files = sorted((root / 'raw_recordings').glob('*.txt'))
    scores = score_recordings(files, recording, cfg, sc, cfg['imbalansense'], span,
        signed(cfg['imbalansense']['inject_ms']), id_column='recording', progress_every=50,
        selection_path=out / 'imbalansense_selection.json')
    dataset_columns = lambda rows, shared: list(dict.fromkeys(
        k for row in rows for k in row if k not in shared)) or ['recording']
    dataset_metadata = dataset_columns(scores.rows, DATA_COLUMNS[12:])
    corrected_meta = (list(dict.fromkeys([*dataset_columns(scores.corrected, CORRECTED_COLUMNS[12:]),
                                         *dataset_metadata]))
                      if scores.corrected else dataset_metadata)
    frame, _ = write_scores(out, 'imbalansense', scores, cfg, heads, span, id_column='recording',
        columns=recording_columns(dataset_metadata),
        corrected_columns=recording_columns(corrected_meta, corrected=True))
    before = frame[frame['shift_ms'] == 0]
    print(f'ImbalanSense: {before["recording"].nunique()} recordings; usable: '
          + ', '.join(f'{model} {int((rows["n_windows"] > 0).sum())}'
                      for model, rows in before.groupby('model')), flush=True)
