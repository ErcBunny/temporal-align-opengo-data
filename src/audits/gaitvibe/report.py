"""The report: paths.out/report.md and paths.out/gaitvibe_alignment.json (audit_core.alignfile), from the fit's
tables (gaitvibe.csv, gaitvibe_corrected.csv), the model directory it copied (paths.out/model: the ImbalanSense
audit's encoder, heads and model-level tables) and the sessions' own metadata; the interactive pages: pages.

The audit aligns only the two insoles of each Stage 2 text export (no Vicon/geophone matching), so the model is the
ImbalanSense audit's L/R sync score, applied unchanged: the report gives its training and held-out tables, then what
it reads from GaitVibe as exported, after our correction and with the right foot shifted further."""

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .data import CONDITIONS, TIMING
from .settings import resolve

LABELS = {('ours', 'p_platt'): 'Platt (zero-lag score)', ('ours', 'p_logit'): 'logistic (the sweep)'}
OUTPUTS = [('ours', 'p_platt'), ('ours', 'p_logit')]

ALIGNMENT_FILE = 'gaitvibe_alignment.json'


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


def quantiles(v, fmt='{:.2f}'):
    """5 / 25 / 50 / 75 / 95% of ``v`` (finite values only), as text; '–' without values."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return ', '.join(fmt.format(x) for x in np.percentile(v, [5, 25, 50, 75, 95])) if len(v) else '–'


ALIGNMENT_MODEL = {
    'time': "each Stage 2 Pressure Insole/<condition>.txt uses a 10 ms time grid: OpenGo puts both insoles "
            'on one timeline by their own absolute time stamps; a row where a foot has no data has that foot\'s '
            'columns empty. Reconstruction reinserts omitted timestamps as NaN frames before applying a shift; '
            'the output can therefore have more rows than the export.',
    'reference': "the left insole: the dataset's Vicon and geophone streams are not synced to the insole exports (the "
                 'paper says so) and this audit aligns the two insoles only; the left foot stays as exported.',
    'correction': "the right foot moved by correction_ms, a whole number of 10 ms frames c = correction_ms / 10: "
                  "after restoring the full time grid, corrected frame i holds right frame i + c (R'[i] = R[i + c]); "
                  'frames beyond the exported data are empty. Positive: the right foot was late in the export '
                  '(its data move to earlier frames). Every right column moves (the 16 pressures, acc, gyro, '
                  'total force, CoP); the four '
                  "P18 exports' right steps[] step-event column does not (reconstruct.py skips it: step codes, not a "
                  'waveform).',
    'candidates': 'the correction is the best of three candidate shifts by the L/R sync score: 0 (as exported), '
                  "+start_off_ms (head: the feet's first samples simultaneous) and +end_off_ms (tail: their last "
                  "samples simultaneous), each moved to the score curve's peak within +/- gaitvibe.refine_ms; "
                  'candidate names those whose peaks coincide with it (within 20 ms).',
    'timing': "start_off_ms, span_diff_ms, end_off_ms: right minus left, of the feet's first sample, their spans and "
              'their last sample in the export; timing: the class at 40 ms (both ends agree, starts agree, ends '
              "agree, shifted same length, neither agrees); gap_rows: rows without data inside each foot's span; "
              'omitted_rows: time rows the export file omits.',
    'p_desync': 'the probability that the feet are out of sync by 30 ms or more, as exported and after the '
                "correction, per head: platt (the zero-lag score) and logit (the score sweep's features); both "
                'fitted with both classes weighted equally (a 50% prior) on the ImbalanSense audit\'s held-out '
                'public sessions and applied here unchanged (see report.md).',
}


def sources():
    """The original GaitVibe data and the authors' code (audit_core.alignfile.source())."""
    from audit_core import alignfile
    return alignfile.source(
        'GaitVibe: Dong, Rose & Noh 2026, GaitVibe: A Floor Vibration Dataset for Accessible Gait Analysis in Daily '
        'Living, Scientific Data (2026), DOI 10.1038/s41597-026-07907-8; Zenodo DOI 10.5281/zenodo.18345014.',
        'Zenodo download, record 18345014 (CC BY 4.0): the Stage 1 and Stage 2 zips and MATLAB scripts.zip; the '
        'Stage 2 zip holds "Stage 2_ Kinematic and Kinetic Gait Analysis/P<k>/Pressure Insole/<condition>.txt", the '
        'insole exports this file applies to.',
        'the extracted GaitVibe root (the folder holding "Stage 2_ Kinematic and Kinetic Gait Analysis"): pass it as '
        'DATA_DIR; the exports are at Stage 2_ Kinematic and Kinetic Gait Analysis/P<k>/Pressure Insole/'
        '<condition>.txt.',
        "MATLAB scripts.zip in the record (the authors' code: it reads the Vicon CSVs, not the insole text "
        'exports). Not needed to rebuild the corrected exports.')


def coverage():
    """The streams of a GaitVibe session and what the audit did with them (audit_core.alignfile.stream())."""
    from audit_core import alignfile
    s = alignfile.stream
    return [s('Stage 2 .../Pressure Insole/<condition>.txt: the left insole columns', 'reference',
              'no reference system for the insoles: the left foot is the time base and stays as exported.'),
            s('Stage 2 .../Pressure Insole/<condition>.txt: the right insole columns', 'corrected',
              'every right column (the 16 pressures, acceleration, angular velocity, total force, CoP) moved by a '
              'constant number of 10 ms frames against the left (correction_ms), after restoring omitted time '
              'rows as NaN, by a learned L/R sync score (see model).'),
            s('Stage 2 .../Pressure Insole/<condition>.txt: the right steps[] column (P18 only)', 'not corrected',
              'a sparse step-event code column of the four P18 exports: it stays as exported (reconstruct.py skips '
              'it: the codes stamp events, they are not a waveform to move).'),
            s('Stage 2 Vicon/geophone CSVs (both stages)', 'not corrected',
              'this audit aligns the two insoles only: the insole exports are not synced to the Vicon/geophone '
              'recordings (the paper says so), and that alignment is not audited here.'),
            s('P<k>.go files', 'not corrected',
              'the OpenGo raw recording of the same measurement: this audit reads the text exports, as released.')]


def write_alignment(cfg):
    """paths.out/ALIGNMENT_FILE in the format of the audits' (audit_core.alignfile.write()): the model, coverage,
    caveats and per session its timing, correction and P(desync) as exported and corrected, from
    gaitvibe_corrected.csv."""
    from audit_core import alignfile
    out = resolve(cfg['paths']['out'])
    c = pd.read_csv(out / 'gaitvibe_corrected.csv')
    c = c[c['model'] == 'ours']
    from .data import insole_files, take_of
    root = resolve(cfg['paths']['gaitvibe'])
    files = {take_of(p): p.relative_to(root).as_posix() for p in insole_files(root)}
    num = alignfile.num
    takes = {}
    for take, g in c.groupby('take', sort=False):
        before = g[g['when'] == 'before']
        r = before.iloc[0] if len(before) else g.iloc[0]
        p = {w: (g[g['when'] == w].iloc[0] if (g['when'] == w).any() else None) for w in ('before', 'after')}
        takes[take] = dict(
            subject=r['subject'], condition=r['condition'], duration_s=num(r['duration_s']), timing=r['timing'],
            start_off_ms=num(r['start_off_ms']), span_diff_ms=num(r['span_diff_ms']), end_off_ms=num(r['end_off_ms']),
            gap_rows=dict(left=int(r['gap_rows_l']), right=int(r['gap_rows_r'])),
            omitted_rows=int(r['omitted_rows']), long_gap_rows=int(r['long_gap_rows']),
            correction_ms=num(r['correction_ms']),
            correction_rows=None if pd.isna(r['correction_rows']) else int(r['correction_rows']),
            candidate=None if pd.isna(r['candidate']) else r['candidate'],
            p_desync={w: None if v is None else dict(platt=num(v['p_platt']), logit=num(v['p_logit']))
                      for w, v in p.items()}, file=files[take])
    flagged = lambda w, h: [k for k, t in takes.items() if t['p_desync'][w] and (t['p_desync'][w][h] or 0) >= 0.5]
    caveats = [
        alignfile.caveat('no ground truth', list(takes),
                         'the insole exports have no independent reference for the feet\'s relative timing (the '
                         'dataset\'s Vicon and geophone streams are not synced to the insoles): each correction is '
                         'the best of three candidates by a score trained on six other audited datasets (held-out '
                         'AUROC 0.97-1.00 there), not a measured offset. That the feet\'s last samples are '
                         'simultaneous is supported by the scores (their peak lies at end_off for most sessions) but '
                         'not independently verified.',
                         'use the corrected data as the best estimate; compare with the export where it matters.'),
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
        alignfile.caveat('step event columns', [k for k in takes if k.startswith('P18/')],
                         'the right steps[] column of the four P18 exports is a sparse step-event code column, not a '
                         'waveform: it stays as exported (reconstruct.py skips it), so it does not follow the right '
                         "foot's correction.", 'read step events from the export; derive them from the corrected '
                         'right foot where the timing matters.'),
    ]
    alignfile.write(out / ALIGNMENT_FILE, cfg['_path'], sources(), coverage(), caveats,
                    description='GaitVibe (Dong 2026): the right insole on the left insole\'s timeline, per insole '
                                'text session: all it takes to build the left/right aligned data from the Pressure '
                                'Insole exports (see model).',
                    model=ALIGNMENT_MODEL, takes=takes)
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
    md = ['# GaitVibe (Dong 2026) L/R sync audit', '',
          'Only the left and the right insole are aligned, one against the other, in every Stage 2 OpenGo insole '
          'text export; the ImbalanSense audit\'s L/R alignment encoder and two P(desync) heads are applied unchanged '
          f'(no retraining here). Two heads give P(desync): Platt on the zero-lag score, logistic on the sweep within '
          f'±{s["span_ms"]} ms (zero-lag and best score, |best shift|, peak sharpness). The dataset\'s Vicon and '
          'geophone streams are not synced to the insole exports and are left as released.', '']
    md += model_sections(cfg, model)
    md += exported_sections(cfg, out)
    md += corrected_sections(cfg, out)
    md += shifted_sections(out)
    summary, notes = after_probability_notes(cfg, out)
    md += ['## Remaining high after-correction probabilities', '', summary, '']
    for note in notes:
        md += [note, '']
    md += heads_sections(model)
    (out / 'report.md').write_text('\n'.join(md))
    print(f'report: {out / "report.md"}')
    write_alignment(cfg)


def after_probability_notes(cfg, out):
    """Current after-correction diagnostics shared by the report and index; no stored analysis conclusions."""
    cd = pd.read_csv(out / 'gaitvibe_corrected.csv')
    after = cd[(cd['model'] == 'ours') & (cd['when'] == 'after')]
    flagged = after[(after['p_logit'] >= 0.5) | (after['p_platt'] >= 0.5)]
    summary = (f'Flags at P(desync) >= 0.5 after correction: logistic '
               f'{int((after["p_logit"] >= 0.5).sum())}, Platt {int((after["p_platt"] >= 0.5).sum())}; '
               f'{len(flagged)} of {len(after)} scored sessions flagged by either head.')
    notes = ['The main P(desync) after column is logistic. Both heads are shown on the session pages and in the '
             'detailed report, with remaining flags listed in the alignment file. Platt reads only the absolute '
             'zero-lag score; logistic also reads the location and shape of the local score peak.']
    if len(flagged):
        scores = flagged['s0'].dropna()
        if len(scores):
            notes.append(f'Flagged sessions have corrected zero-lag scores {scores.min():.3f}–{scores.max():.3f}. '
                         f'{int((flagged["best_ms"] == 0).sum())} of {len(flagged)} have a best residual of 0 ms '
                         f'within the evaluated ±{cfg["session"]["span_ms"]:g} ms neighbourhood. Inspect the full '
                         'shift-search curves when assessing alternative constant shifts.')
    notes.append('After-correction probabilities and residuals use the same learned score as the correction; '
                 'they are consistency checks, not independent timing truth. Per-window variation and calibration '
                 'limits remain possible; no unique biological or signal cause is established.')
    return summary, notes


def model_sections(cfg, model):
    """The model's own tables: corpus, training, held-out public sessions and rates by shift, copied with it from
    the ImbalanSense audit (paths.model -> paths.out/model)."""
    import yaml
    s = cfg['session']
    settings = yaml.safe_load((model / 'config.yaml').read_text())
    session_s = settings.get('evaluation', {}).get('session_s', 20)
    split = pd.read_csv(model / 'split.csv', dtype={'subject': str})
    rows = []
    for path in sorted((model / 'corpus').glob('*.csv')):
        d = path.stem
        t = pd.read_csv(path, dtype={'subject': str})
        sp = split[split['dataset'] == d]['split'].value_counts()
        rows.append(dict(dataset=d, takes=t['take'].nunique(), runs=len(t),
                         hours=t['length'].sum() * cfg['data']['grid_ms'] / 3.6e6,
                         subjects=f'{sp.get("train", 0)} / {sp.get("val", 0)} / {sp.get("test", 0)}'))
    m = pd.read_csv(model / 'metrics.csv')
    b = m.loc[m['val_auc'].idxmax()]
    ev = pd.read_csv(model / 'evaluation.csv')
    ev['output'] = [label_of(mo, h) for mo, h in zip(ev['model'], ev['head'])]
    allr = ev[ev['dataset'] == 'all'][['output', 'n', 'auroc', 'ap', 'brier', 'ece', 'fpr', 'tpr', 'balanced_acc']]
    by = ev[ev['dataset'] != 'all'].pivot_table(index='dataset', columns='output', values='auroc')
    rates = pd.read_csv(model / 'rates_by_shift.csv')
    rates['output'] = [label_of(mo, h) for mo, h in zip(rates['model'], rates['head'])]
    rt = rates.pivot_table(index='abs_shift_ms', columns='output', values='flagged')
    return ['## Model', '',
            'The shared L/R encoder and the two P(desync) heads were trained once, by the ImbalanSense audit\'s '
            'pipeline, on six audited public datasets (hgom, humaps, kedl, prism, underpressure, wgpd; each foot moved '
            'onto its reference clock by its audit correction). ImbalanSense and GaitVibe are not part of that '
            'training corpus or of the calibration below (neither has left/right ground truth): both audits only apply '
            'the trained model. The tables below are that model\'s, copied with it from paths.model; nothing here is '
            'retrained on GaitVibe.', '',
            'Corpus (positives: both feet on the reference clock by their audit corrections):', '',
            table(pd.DataFrame(rows), 1), '', 'Subjects: train / validation / test.', '',
            f'Training: {len(m)} epochs, best validation AUROC (in sync vs 30-200 ms shifts, per window) '
            f'{b["val_auc"]:.4f} at epoch {int(b["epoch"])}.', '',
            f'Held-out public sessions (test subjects of the six audited datasets, {session_s:g} s sessions, right '
            f'foot shifted). Synced: |shift| <= {s["synced_max_ms"]} ms; desynced: >= {s["desync_min_ms"]} ms (up to '
            '2 s); the grey zone in between only in the rates by shift. Heads fitted on the validation subjects with '
            'both classes weighted equally; FPR / TPR: flagged at P(desync) >= 0.5.', '',
            table(allr), '',
            'AUROC by dataset:', '', table(by.reset_index()), '',
            'Share flagged by |shift| (ms):', '', table(rt.reset_index(), 2), '']


def exported_sections(cfg, out):
    """GaitVibe as exported: the sessions, their timing, the heads' flags and their agreement, the residual shift
    against the timing hypotheses, the heads against the time stamps, and the best shift's quantiles."""
    s = cfg['session']
    im = pd.read_csv(out / 'gaitvibe.csv')
    d0 = im[im['shift_ms'] == 0]
    us = d0[(d0['model'] == 'ours') & (d0['n_windows'] > 0)]
    md = ['## GaitVibe as exported', '',
          f'{d0["take"].nunique()} sessions of {d0["subject"].nunique()} participants; usable (at least one window '
          f'where both feet move): {us["take"].nunique()}.', '',
          timing_text(), '',
          'Sessions by timing class: '
          + '; '.join(f'{c} {int((d0["timing"] == c).sum())}' for c in TIMING) + '.', '']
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
    md += ['By condition (the columns in file order):',
           '', table(pd.DataFrame(rows)[['output'] + [c for c in CONDITIONS
                                                      if c in set(us['condition'])]], 2), '']
    piv = {LABELS[(mo, col)]: us[us['model'] == mo].set_index('take')[col] >= 0.5 for mo, col in OUTPUTS}
    names = list(piv)
    agree = pd.DataFrame([[float((piv[a] == piv[b].reindex(piv[a].index)).mean()) for b in names] for a in names],
                         index=names, columns=names)
    md += ['Agreement of the two heads\' flags (share of sessions):', '', table(agree.reset_index(), 2), '']
    rows = []
    for mo in ('ours',):
        g = us[us['model'] == mo]
        sharp = g[g['sbest'] - g['s0'] > 0.02]
        for hyp, col in (('head', 'start_off_ms'), ('tail', 'end_off_ms')):
            inside = sharp[(sharp[col].abs() <= s['span_ms']) & (sharp[col].abs() >= s['desync_min_ms'])]
            rows.append(dict(model=mo, hypothesis=hyp, sessions=len(inside),
                             within_20ms=float(((inside['best_ms'] - inside[col]).abs() <= 20).mean())
                             if len(inside) else np.nan,
                             best_shift_median_ms=float(inside['best_ms'].median()) if len(inside) else np.nan))
    md += ['Residual shift against the timing hypotheses: head (the feet\'s first samples simultaneous: the residual '
           'shift is +start_off) and tail (their last samples: +end_off). Sessions whose sweep peaks off zero (best '
           'minus zero-lag score > 0.02) and whose hypothesis lies within the sweep (30-200 ms); within_20ms: the '
           'best shift within 20 ms of it.', '', table(pd.DataFrame(rows), 2), '']
    from sklearn.metrics import roc_auc_score
    e = us['end_off_ms'].abs()
    proxy = np.where(e <= s['synced_max_ms'], 0, np.where(e >= s['desync_min_ms'], 1, -1))
    rows = []
    for (mo, col) in OUTPUTS:
        sel = (us['model'] == mo).to_numpy() & (proxy >= 0)
        g, y = us[sel], proxy[sel]
        f = (g[col] >= 0.5).to_numpy()
        near = (y == 1) & (g['end_off_ms'].abs() <= s['span_ms']).to_numpy()
        far = (y == 1) & (g['end_off_ms'].abs() > s['span_ms']).to_numpy()
        rows.append(dict(output=LABELS[(mo, col)],
                         auroc=float(roc_auc_score(y, g[col].to_numpy(float))) if len(set(y)) > 1 else np.nan,
                         fpr=float(f[y == 0].mean()) if (y == 0).any() else np.nan,
                         tpr=float(f[y == 1].mean()) if (y == 1).any() else np.nan,
                         balanced_acc=float((f[y == 1].mean() + 1 - f[y == 0].mean()) / 2)
                         if (y == 1).any() and (y == 0).any() else np.nan,
                         **{f'tpr {s["desync_min_ms"]:g}-{s["span_ms"]:g} ms': float(f[near].mean()) if near.any()
                            else np.nan,
                            f'tpr > {s["span_ms"]:g} ms': float(f[far].mean()) if far.any() else np.nan}))
    md += ['Against the time stamps: if the feet\'s last samples are simultaneous, as the sweeps say, a session is '
           f'off by its end_off. Label: synced if |end_off| <= {s["synced_max_ms"]} ms '
           f'(n={int(((proxy == 0) & (us["model"] == "ours").to_numpy()).sum())}), desynced if >= '
           f'{s["desync_min_ms"]} ms (n={int(((proxy == 1) & (us["model"] == "ours").to_numpy()).sum())}); flagged at '
           'P(desync) >= 0.5:', '', table(pd.DataFrame(rows)), '']
    md += ['Best shift (ms) as exported, 5 / 25 / 50 / 75 / 95%: '
           + '; '.join(f'{mo} ' + quantiles(g['best_ms'], '{:.0f}') for mo, g in us.groupby('model')), '']
    return md


def corrected_sections(cfg, out):
    """After our correction: P(desync) before and after, what is still flagged, the candidates chosen and the
    residual offset the correction leaves."""
    s = cfg['session']
    cd = pd.read_csv(out / 'gaitvibe_corrected.csv')
    cd = cd[cd['model'] == 'ours']
    base = cd[cd['when'] == 'before'].set_index('take')
    after = cd[cd['when'] == 'after'].set_index('take')
    rows = []
    for (mo, col) in OUTPUTS:
        b, a = base[col].dropna(), after[col].dropna()
        rows.append(dict(output=LABELS[(mo, col)], before=float((b >= 0.5).mean()) if len(b) else np.nan,
                         after=float((a >= 0.5).mean()) if len(a) else np.nan,
                         median_before=float(b.median()) if len(b) else np.nan,
                         median_after=float(a.median()) if len(a) else np.nan))
    still_after = {h: int((after['p_' + h] >= 0.5).sum()) for h in ('platt', 'logit')}
    still_after['either'] = int(((after['p_platt'] >= 0.5) | (after['p_logit'] >= 0.5)).sum())
    md = ['## After our correction', '',
          'The corrected session (the right foot moved by correction_rows) is scored again; the candidates are as '
          'exported (0), head (+start_off: both feet started together) and tail (+end_off: both ended together), '
          f'each moved to its peak within ±{cfg["gaitvibe"]["refine_ms"]} ms, the highest score wins. Sessions still '
          f'flagged after: ' + ', '.join(f'{h} {n}' for h, n in still_after.items()) + '.', '',
          'Share flagged and the median P(desync), as exported and after our correction:', '',
          table(pd.DataFrame(rows)), '']
    md += ['P(desync) as exported and after our correction, 5 / 25 / 50 / 75 / 95%: '
           + '; '.join(f'{LABELS[(mo, col)]} before {quantiles(base[col])}, after {quantiles(after[col])}'
                       for mo, col in OUTPUTS), '']
    cand = base['candidate'].fillna('no correction').value_counts()
    md += ['Corrections chosen:', '',
           table(pd.DataFrame(dict(candidate=cand.index, sessions=cand.to_numpy()))) if len(cand) else 'none.', '']
    ok = base['correction_ms'].notna()
    end = (base.loc[ok, 'end_off_ms'] - base.loc[ok, 'correction_ms']).abs()
    start = (base.loc[ok, 'start_off_ms'] - base.loc[ok, 'correction_ms']).abs()
    if len(end):
        md += ['Residual offset after the correction (the exported end / start offset minus correction_ms, |.|): end '
               f'median {end.median():.0f} ms, within 20 ms {float((end <= 20).mean()):.0%}, 5 / 25 / 50 / 75 / 95% '
               f'{quantiles(end, "{:.0f}")}; start median {start.median():.0f} ms, 5 / 25 / 50 / 75 / 95% '
               f'{quantiles(start, "{:.0f}")}.', '']
    return md


def shifted_sections(out):
    """The heads on the sessions with the right foot shifted further (gaitvibe.inject_ms, both signs)."""
    im = pd.read_csv(out / 'gaitvibe.csv')
    rows = []
    for (mo, col) in OUTPUTS:
        g = im[(im['model'] == mo) & (im['n_windows'] > 0) & (im['shift_ms'] != 0)]
        rows.append(dict(output=LABELS[(mo, col)], **{f'{int(k)} ms': float((gk[col] >= 0.5).mean())
                                                       for k, gk in g.groupby(g['shift_ms'].abs())}))
    return ['## GaitVibe, right foot shifted further', '',
            'Share flagged by the injected |shift| (added to whatever the export has):', '',
            table(pd.DataFrame(rows), 2), '']


def heads_sections(model):
    """The heads' coefficients and the links to the pages and the corrected data."""
    heads = json.load(open(model / 'heads.json'))
    md = ['## Heads', '', '```', json.dumps({mo: {k: dict(zip(v['columns'], np.round(v['coef'], 3).tolist()))
                                                for k, v in h.items()} for mo, h in heads.items()}, indent=1),
          '```', '',
          'Interactive: [index](index.html) (the sessions), [training](training.html), '
          '[calibration](calibration.html), [GaitVibe](gaitvibe.html).', '',
          f'The corrected data: {ALIGNMENT_FILE} (the correction per session, its convention, coverage and caveats) '
          'and reconstruct.py next to it (a standalone script that applies it to the Pressure Insole exports).', '']
    return md
