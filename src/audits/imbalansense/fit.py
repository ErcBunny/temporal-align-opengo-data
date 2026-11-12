"""The audit of the ImbalanSense recordings (data): the model on every recording as exported, and with the right foot
shifted further (evaluation.imbalansense_inject_ms, both signs).

Correction: audit_core.lr_refine's bounded adaptive search around 0/head/tail, with rising-boundary
expansion, score-gain and gait-period guards, and a window-confirmed weak-peak fallback. Candidate-centred
sweeps cover hypotheses outside the wide curve; shorter windows handle long gaps. R'[i] = R[i + c].
The corrected recording is scored again; P(desync) is diagnostic, never the selection objective.

Writes to paths.out: imbalansense.csv (per recording and shift: features and P(desync) per head),
imbalansense_curves.npz (per recording the mean curve over the wide span, and around a correction beyond it) and
imbalansense_corrected.csv (per recording: the correction and P(desync) before and after per head)."""

import json

import pandas as pd

from audit_core.lr_audit import score_recordings, write_scores, validate_model
from .calibrate import scorers, signed, wide_span
from .data import read
from .settings import resolve


def run(cfg):
    """Score recordings with the same pipeline used by inference-only L/R audits."""
    out = resolve(cfg['paths']['out'])
    validate_model(cfg, out)
    root = resolve(cfg['paths']['imbalansense'])
    meta = pd.read_csv(root / 'metadata.csv').set_index('recording_id')
    sc = scorers(cfg)
    heads = json.loads((out / 'heads.json').read_text())
    span = wide_span(cfg)

    def recording(path):
        left, right, bad, timing = read(path, cfg['corpus']['max_gap_frames'])
        rid = path.stem
        info = dict(timing, recording=rid)
        if rid in meta.index:
            row = meta.loc[rid]
            info.update(user=row['user'], condition=row['condition'], intensity=row['intensity'])
        return left, right, bad, info

    files = sorted((root / 'raw_recordings').glob('*.txt'))
    scores = score_recordings(files, recording, cfg, sc, cfg['imbalansense'], span,
        signed(cfg['evaluation']['imbalansense_inject_ms']), id_column='recording', progress_every=50,
        selection_path=out / 'imbalansense_selection.json')
    from audit_core.lr_audit import recording_columns, DATA_COLUMNS, CORRECTED_COLUMNS
    dataset_columns = lambda rows, shared: list(dict.fromkeys(
        k for row in rows for k in row if k not in shared)) or ['recording']
    metadata = dataset_columns(scores.rows, DATA_COLUMNS[12:])
    corrected_meta = (list(dict.fromkeys([*dataset_columns(scores.corrected, CORRECTED_COLUMNS[12:]), *metadata]))
                      if scores.corrected else metadata)
    frame, _ = write_scores(out, 'imbalansense', scores, cfg, heads, span, id_column='recording',
        columns=recording_columns(metadata), corrected_columns=recording_columns(corrected_meta, corrected=True))
    before = frame[frame['shift_ms'] == 0]
    print(f'ImbalanSense: {before["recording"].nunique()} recordings; usable: '
          + ', '.join(f'{model} {int((rows["n_windows"] > 0).sum())}'
                      for model, rows in before.groupby('model')), flush=True)
