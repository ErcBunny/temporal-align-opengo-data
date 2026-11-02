"""The report: paths.out/report.md, from the stages' outputs (the interactive pages: pages)."""

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from audit_core import lr_refine

from .calibrate import OUTPUTS
from .settings import resolve
from .data import TIMING, read

LABELS = {('ours', 'p_platt'): 'Platt (zero-lag score)', ('ours', 'p_logit'): 'logistic (the sweep)'}


def label_of(model, head):
    """LABELS for a model and an evaluation.csv / rates_by_shift.csv head ('platt', 'logit')."""
    return LABELS[(model, 'p_' + head)]


def table(df, floatfmt=3):
    cols = list(df.columns)
    fmt = lambda v: (f'{v:.{floatfmt}f}' if isinstance(v, float) and np.isfinite(v) else
                     '' if isinstance(v, float) else str(v))
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    lines += ['| ' + ' | '.join(fmt(v) for v in r) + ' |' for r in df.itertuples(index=False)]
    return '\n'.join(lines)


def timing_text():
    return ('Timing class, by each foot\'s first and last sample in the export (right minus left, within 40 ms): '
            'both ends agree; starts agree (the ends do not); ends agree (the starts do not); shifted, same length '
            '(neither, but the spans are equal: the whole recording shifted); neither agrees.')


ALIGNMENT_FILE = 'imbalansense_alignment.json'
ALIGNMENT_MODEL = {
    'time': "each raw_recordings/<recording>.txt row is 10 ms (its time column): OpenGo puts both insoles on one "
            'timeline by their own absolute time stamps; a row where a foot has no data has that foot\'s columns '
            'empty.',
    'reference': 'the left insole: there is no reference system in ImbalanSense, so only the two feet against each '
                 'other can be aligned; the left foot stays as exported.',
    'correction': "the right foot moved by correction_ms, a whole number of rows c = correction_ms / 10: the corrected "
                  "right foot at row i is the exported right foot at row i + c (R'[i] = R[i + c]); its rows beyond "
                  'the exported data are empty. Positive: the right foot was late in the export (its data move to '
                  'earlier rows). Every column of the right insole moves (pressures, acc, gyro, force, CoP, events).',
    **lr_refine.ALIGNMENT_MODEL,
    'timing': "start_off_ms, span_diff_ms, end_off_ms: right minus left, of the feet's first sample, their spans and "
              'their last sample in the export; timing: the class at 40 ms (both ends agree, starts agree, ends '
              'agree, shifted same length, neither agrees); gap_rows: rows without data inside each foot\'s span.',
    'p_desync': 'the probability that the feet are out of sync by 30 ms or more, as exported and after the '
                "correction, per head: platt (the zero-lag score) and logit (the score sweep's features); both "
                'fitted with both classes weighted equally (a 50% prior), validated on held-out public datasets '
                '(see report.md).',
}


def sources():
    """The original ImbalanSense data and the authors' code (audit_core.alignfile.source())."""
    from audit_core import alignfile
    return alignfile.source(
        'ImbalanSense: Liu et al. 2026, ImbalanSense: Smart Insole Data for Gait Imbalance Detection, Zenodo DOI '
        '10.5281/zenodo.20924766.',
        'Zenodo download (its license: see the record); raw_recordings.zip (720 OpenGo text exports) and '
        'metadata.csv are what this file applies to.',
        'the extracted record, holding raw_recordings/<recording>.txt: pass it as DATA_DIR.',
        "code.zip in the record (the authors' feature extraction and models, on the exports as they were). Not "
        'needed.')


def coverage():
    """The streams of an ImbalanSense recording and what the audit did with them (audit_core.alignfile.stream())."""
    from audit_core import alignfile
    s = alignfile.stream
    return [s('raw_recordings/<recording>.txt: the left insole columns', 'reference',
              'no reference system: the left foot is the time base and stays as exported.'),
            s('raw_recordings/<recording>.txt: the right insole columns', 'corrected',
              'moved by a constant number of rows against the left (correction_ms), by a learned L/R sync score '
              '(see model).'),
            s('metadata.csv, ml_data.csv, extracted_features.zip', 'not corrected',
              "the authors' tables derived from the exports as they were: recompute them from the corrected "
              'recordings where the left/right timing matters.')]


def write_alignment(cfg):
    """paths.out/ALIGNMENT_FILE in the format of the audits' (audit_core.alignfile.write()): the model, coverage,
    caveats and per recording its timing, correction and P(desync) as exported and corrected, from
    imbalansense_corrected.csv."""
    from audit_core import alignfile
    out = resolve(cfg['paths']['out'])
    c = pd.read_csv(out / 'imbalansense_corrected.csv')
    c = c[c['model'] == 'ours']
    num = alignfile.num
    root = resolve(cfg['paths']['imbalansense']) / 'raw_recordings'
    takes = {}
    for rid, g in c.groupby('recording', sort=True):
        r = g.iloc[0]
        _, _, bad, _ = read(root / f'{rid}.txt', cfg['corpus']['max_gap_frames'])
        p = {w: (g[g['when'] == w].iloc[0] if (g['when'] == w).any() else None) for w in ('before', 'after')}
        takes[rid] = dict(
            user=r['user'], condition=r['condition'], block=r['intensity'], timing=r['timing'],
            start_off_ms=num(r['start_off_ms']), span_diff_ms=num(r['span_diff_ms']), end_off_ms=num(r['end_off_ms']),
            gap_rows=dict(left=int(r['gap_rows_l']), right=int(r['gap_rows_r'])), long_gap_rows=int(bad.sum()),
            correction_ms=num(r['correction_ms']),
            correction_rows=None if pd.isna(r['correction_ms']) else int(round(r['correction_ms'] / 10)),
            candidate=None if pd.isna(r['candidate']) else r['candidate'],
            **lr_refine.diagnostics(r),
            p_desync={w: None if v is None else dict(platt=num(v['p_platt']), logit=num(v['p_logit']))
                      for w, v in p.items()})
    flagged = lambda w, h: [k for k, t in takes.items() if t['p_desync'][w] and (t['p_desync'][w][h] or 0) >= 0.5]
    caveats = [
        alignfile.caveat('no ground truth', list(takes),
                         'ImbalanSense has no reference system: each correction is the best of three bounded '
                         'adaptive candidate neighbourhoods by a score learned on six other audited datasets (held-out AUROC 0.97-1.00 there), not a '
                         'measured offset. That the feet\'s last samples are simultaneous is supported by the scores '
                         "(their peak lies at end_off for most recordings) but not independently verified.",
                         'use the corrected data as the best estimate; compare with the export where it matters.'),
        alignfile.caveat('out of sync as exported (logit)', flagged('before', 'logit'),
                         'P(desync) >= 0.5 by the logit head in the export: the feet are likely 30 ms or more apart.',
                         'use the corrected recording.'),
        alignfile.caveat('still out of sync after the correction', sorted(set(flagged('after', 'logit'))
                                                                          | set(flagged('after', 'platt'))),
                         'P(desync) >= 0.5 after the correction by either head.', 'check the recording\'s page.'),
        alignfile.caveat('no correction', [k for k, t in takes.items() if t['correction_ms'] is None],
                         'no usable window (both feet moving, no long gap) to score.', 'use it as exported.'),
        alignfile.caveat('long gaps', [k for k, t in takes.items() if t['long_gap_rows']],
                         'a foot has no data for more than corpus.max_gap_frames rows in a row somewhere inside the '
                         'span both feet cover (long_gap_rows; shorter gaps, in most recordings, are bridged): those '
                         'rows were kept out of the score; the correction is one constant shift over the recording.',
                         'leave the gap rows empty.')]
    caveats += lr_refine.caveats(takes)
    alignfile.write(out / ALIGNMENT_FILE, cfg['_path'], sources(), coverage(), caveats,
                    description='ImbalanSense (Liu 2026): the right insole on the left insole\'s timeline, per '
                                'recording: all it takes to build the left/right aligned data from raw_recordings '
                                '(see model).', model=ALIGNMENT_MODEL, takes=takes)
    print(f'alignment file: {out / ALIGNMENT_FILE}')


def write(cfg):
    out = resolve(cfg['paths']['out'])
    config = Path(cfg['_path'])
    if config.resolve() != (out / 'config.yaml').resolve():
        shutil.copyfile(config, out / 'config.yaml')
    root = resolve(cfg['paths']['corpus'])
    s = cfg['session']
    md = ['# ImbalanSense (Liu 2026) L/R sync audit', '',
          'The L/R alignment encoder trained here; two heads give P(desync): Platt on the zero-lag score, logistic on '
          f'the sweep within ±{s["span_ms"]} ms (zero-lag and best score, |best shift|, peak sharpness).', '']

    split = pd.read_csv(out / 'split.csv', dtype={'subject': str})
    rows = []
    for d in cfg['corpus']['datasets']:
        t = pd.read_csv(root / f'{d}.csv', dtype={'subject': str})
        sp = split[split['dataset'] == d]['split'].value_counts()
        rows.append(dict(dataset=d, takes=t['take'].nunique(), runs=len(t),
                         hours=t['length'].sum() * cfg['data']['grid_ms'] / 3.6e6,
                         subjects=f'{sp.get("train", 0)} / {sp.get("val", 0)} / {sp.get("test", 0)}'))
    md += ['## Corpus (positives: both feet on the reference clock by their audit corrections)', '',
           table(pd.DataFrame(rows), 1), '', 'Subjects: train / validation / test.', '']
    m = pd.read_csv(out / 'metrics.csv')
    b = m.loc[m['val_auc'].idxmax()]
    md += [f'Training: {len(m)} epochs, best validation AUROC (in sync vs 30-200 ms shifts, per window) '
           f'{b["val_auc"]:.4f} at epoch {int(b["epoch"])}.', '']

    ev = pd.read_csv(out / 'evaluation.csv')
    ev['output'] = [label_of(mo, h) for mo, h in zip(ev['model'], ev['head'])]
    allr = ev[ev['dataset'] == 'all'][['output', 'n', 'auroc', 'ap', 'brier', 'ece', 'fpr', 'tpr', 'balanced_acc']]
    md += ['## Held-out public sessions (test subjects, 20 s sessions, right foot shifted)', '',
           f'Synced: |shift| <= {s["synced_max_ms"]} ms; desynced: >= {s["desync_min_ms"]} ms (up to 2 s); the grey '
           'zone in between only in the rates by shift. Heads fitted on the validation subjects with both classes '
           'weighted equally; FPR / TPR: flagged at P(desync) >= 0.5.', '',
           table(allr), '']
    by = ev[ev['dataset'] != 'all'].pivot_table(index='dataset', columns='output', values='auroc')
    md += ['AUROC by dataset:', '', table(by.reset_index()), '']
    rates = pd.read_csv(out / 'rates_by_shift.csv')
    rates['output'] = [label_of(mo, h) for mo, h in zip(rates['model'], rates['head'])]
    rt = rates.pivot_table(index='abs_shift_ms', columns='output', values='flagged')
    md += ['Share flagged by |shift| (ms):', '', table(rt.reset_index(), 2), '']

    im = pd.read_csv(out / 'imbalansense.csv')
    d0 = im[im['shift_ms'] == 0]
    us = d0[d0['n_windows'] > 0]
    md += ['## ImbalanSense as exported', '',
           f'{d0["recording"].nunique()} recordings; usable (at least one window where both feet move): '
           + ', '.join(f'{mo} {g["recording"].nunique()}' for mo, g in us.groupby('model')) + '.', '',
           timing_text(), '']
    rows = []
    for (mo, col) in OUTPUTS:
        g = us[us['model'] == mo]
        r = dict(output=LABELS[(mo, col)], flagged=float((g[col] >= 0.5).mean()))
        for c in TIMING:
            gc = g[g['timing'] == c]
            r[f'{c} (n={len(gc)})'] = float((gc[col] >= 0.5).mean()) if len(gc) else np.nan
        rows.append(r)
    md += ['Share flagged, overall and by timing class:', '', table(pd.DataFrame(rows), 2), '']
    rows = [dict(output=LABELS[(mo, col)], **{c: float((gc[col] >= 0.5).mean())
                                               for c, gc in us[us['model'] == mo].groupby('condition')})
            for mo, col in OUTPUTS]
    md += ['By condition:', '', table(pd.DataFrame(rows), 2), '']
    piv = {LABELS[(mo, col)]: us[us['model'] == mo].set_index('recording')[col] >= 0.5 for mo, col in OUTPUTS}
    names = list(piv)
    agree = pd.DataFrame([[float((piv[a] == piv[b].reindex(piv[a].index)).mean()) for b in names] for a in names],
                         index=names, columns=names)
    md += ['Agreement of the two heads\' flags (share of recordings):', '', table(agree.reset_index(), 2), '']
    rows = []
    for mo in ('ours',):
        g = us[us['model'] == mo]
        sharp = g[g['sbest'] - g['s0'] > 0.02]
        for hyp, col in (('head', 'start_off_ms'), ('tail', 'end_off_ms')):
            inside = sharp[(sharp[col].abs() <= s['span_ms']) & (sharp[col].abs() >= s['desync_min_ms'])]
            rows.append(dict(model=mo, hypothesis=hyp, recordings=len(inside),
                             within_20ms=float(((inside['best_ms'] - inside[col]).abs() <= 20).mean())
                             if len(inside) else np.nan,
                             best_shift_median_ms=float(inside['best_ms'].median()) if len(inside) else np.nan))
    md += ['Residual shift against the timing hypotheses: head (the feet\'s first samples simultaneous: the residual '
           'shift is +start_off) and tail (their last samples: +end_off). Recordings whose sweep peaks off zero (best '
           'minus zero-lag score > 0.02) and whose hypothesis lies within the sweep (30-200 ms); within_20ms: the best '
           'shift within 20 ms of it.', '', table(pd.DataFrame(rows), 2), '']

    from sklearn.metrics import roc_auc_score
    e = us['end_off_ms'].abs()
    proxy = np.where(e <= s['synced_max_ms'], 0, np.where(e >= s['desync_min_ms'], 1, -1))
    ours = us['model'].to_numpy() == 'ours'
    rows = []
    for (mo, col) in OUTPUTS:
        sel = (us['model'] == mo).to_numpy() & (proxy >= 0)
        g, y = us[sel], proxy[sel]
        f = (g[col] >= 0.5).to_numpy()
        near = (y == 1) & (g['end_off_ms'].abs() <= s['span_ms']).to_numpy()
        far = (y == 1) & (g['end_off_ms'].abs() > s['span_ms']).to_numpy()
        rows.append(dict(output=LABELS[(mo, col)], auroc=float(roc_auc_score(y, g[col].to_numpy(float))),
                         fpr=float(f[y == 0].mean()), tpr=float(f[y == 1].mean()),
                         balanced_acc=float((f[y == 1].mean() + 1 - f[y == 0].mean()) / 2),
                         **{f'tpr {s["desync_min_ms"]}-{s["span_ms"]} ms': float(f[near].mean()),
                            f'tpr > {s["span_ms"]} ms': float(f[far].mean())}))
    md += ['Against the time stamps: if the feet\'s last samples are simultaneous, as the sweeps say, a recording is '
           f'off by its end_off. Label: synced if |end_off| <= {s["synced_max_ms"]} ms '
           f'(n={int((proxy[ours] == 0).sum())}), desynced if >= {s["desync_min_ms"]} ms '
           f'(n={int((proxy[ours] == 1).sum())}); flagged at P(desync) >= 0.5:',
           '', table(pd.DataFrame(rows)), '']
    md += ['Best shift (ms) as exported, 5 / 25 / 50 / 75 / 95%: '
           + '; '.join(f'{mo} ' + ', '.join(f'{v:.0f}' for v in np.percentile(g['best_ms'], [5, 25, 50, 75, 95]))
                       for mo, g in us.groupby('model')), '']

    rows = []
    for (mo, col) in OUTPUTS:
        g = im[(im['model'] == mo) & (im['n_windows'] > 0)]
        rows.append(dict(output=LABELS[(mo, col)], **{f'{int(k)} ms': float((gk[col] >= 0.5).mean())
                                                       for k, gk in g.groupby(g['shift_ms'].abs())}))
    md += ['## ImbalanSense, right foot shifted further', '',
           'Share flagged by the injected |shift| (added to whatever the export has):', '',
           table(pd.DataFrame(rows), 2), '']
    corrected = pd.read_csv(out / 'imbalansense_corrected.csv')
    after = corrected[(corrected['model'] == 'ours') & (corrected['when'] == 'after')]
    changed = after[after['correction_ms'] != after['initial_correction_ms']]
    md += ['## After our correction', '', lr_refine.description(cfg['imbalansense']), '',
           f'{len(after)} recordings corrected; {len(changed)} corrections differ from the fixed-radius choice. '
           f'Flags at P(desync) >= 0.5: logistic {int((after["p_logit"] >= 0.5).sum())}, '
           f'Platt {int((after["p_platt"] >= 0.5).sum())}.', '',
           table(after[['refinement_status']].value_counts().rename('recordings').reset_index()), '']
    heads = json.load(open(out / 'heads.json'))
    md += ['## Heads', '', '```', json.dumps({mo: {k: dict(zip(v['columns'], np.round(v['coef'], 3).tolist()))
                                                  for k, v in h.items()} for mo, h in heads.items()}, indent=1),
           '```', '',
           'Interactive: [index](index.html) (the recordings), [training](training.html), '
           '[calibration](calibration.html), [ImbalanSense](imbalansense.html).', '',
           f'The corrected data: {ALIGNMENT_FILE} (the correction per recording, its convention, coverage and '
           'caveats) and reconstruct.py next to it (a standalone script that applies it to raw_recordings).', '']
    (out / 'report.md').write_text('\n'.join(md))
    print(f'report: {out / "report.md"}')
    write_alignment(cfg)
