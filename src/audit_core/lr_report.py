"""Shared learned L/R report tables and per-recording release projections.

Dataset modules supply their sources, caveats, file inventories and explanatory text.
Probability heads and correction rules are not changed by presentation helpers.
"""

import json

import numpy as np
import pandas as pd

from . import alignfile, lr_refine, lr_snapshot
from .opengo import GRID_VERSION

LABELS = {('ours', 'p_platt'): 'Platt (zero-lag score)', ('ours', 'p_logit'): 'logistic (the sweep)'}
OUTPUTS = [('ours', 'p_platt'), ('ours', 'p_logit')]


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


def model_sections(cfg, model, *, label):
    """The model's own tables: corpus, training, held-out public sessions and rates by shift, copied with it from
    the shared model bundle (src/train_lr.py, paths.model -> paths.out/model)."""
    import yaml
    s = cfg['session']
    settings = yaml.safe_load((model / 'config.yaml').read_text())
    session_s = settings.get('evaluation', {}).get('session_s', 20)
    split = pd.read_csv(model / 'split.csv', dtype={'subject': str})
    tables = lr_snapshot.tables(model)
    rows = []
    for d, path in tables.items():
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
    datasets = ', '.join(tables)
    return ['## Model', '', lr_snapshot.availability_description(model), '',
            'The shared L/R encoder and the two P(desync) heads were trained once, by the standalone trainer '
            '(src/train_lr.py, cfg/train_lr.yaml), on the audited public datasets selected there '
            f'({datasets}; each foot moved onto its reference clock by its audit correction). {label} is not part '
            'of that training corpus or of the calibration below (it has no left/right ground truth): this audit '
            'only applies the trained model. The tables below are that model\'s, copied with it from paths.model; '
            f'nothing here is retrained on {label}.', '',
            'Corpus (positives: both feet on the reference clock by their audit corrections):', '',
            table(pd.DataFrame(rows), 1), '', 'Subjects: train / validation / test.', '',
            f'Training: {len(m)} epochs, best validation AUROC (in sync vs 30-200 ms shifts, per window) '
            f'{b["val_auc"]:.4f} at epoch {int(b["epoch"])}.', '',
            f'Held-out public sessions (test subjects of the audited datasets, {session_s:g} s sessions, right '
            f'foot shifted). Synced: |shift| <= {s["synced_max_ms"]} ms; desynced: >= {s["desync_min_ms"]} ms (up to '
            '2 s); the grey zone in between only in the rates by shift. Heads fitted on the validation subjects with '
            'both classes weighted equally; FPR / TPR: flagged at P(desync) >= 0.5.', '',
            table(allr), '',
            'AUROC by dataset:', '', table(by.reset_index()), '',
            'Share flagged by |shift| (ms):', '', table(rt.reset_index(), 2), '']


def exported_sections(cfg, out, *, dataset, label, conditions, timing, endpoint_proxy=False):
    """The dataset as exported: the sessions, their timing, the heads' flags and their agreement, the residual shift
    against the timing hypotheses, the heads against the time stamps, and the best shift's quantiles."""
    s = cfg['session']
    im = pd.read_csv(out / f'{dataset}.csv')
    d0 = im[im['shift_ms'] == 0]
    us = d0[(d0['model'] == 'ours') & (d0['n_windows'] > 0)]
    md = [f'## {label} as exported', '',
          f'{d0["take"].nunique()} sessions of {d0["subject"].nunique()} participants; usable (at least one window '
          f'where both feet move): {us["take"].nunique()}.', '',
          timing_text(), '',
          'Sessions by timing class: '
          + '; '.join(f'{c} {int((d0["timing"] == c).sum())}' for c in timing) + '.', '']
    rows = []
    for (mo, col) in OUTPUTS:
        g = us[us['model'] == mo]
        r = dict(output=LABELS[(mo, col)], flagged=float((g[col] >= 0.5).mean()))
        for c in timing:
            gc = g[g['timing'] == c]
            r[f'{c} (n={len(gc)})'] = float((gc[col] >= 0.5).mean()) if len(gc) else np.nan
        rows.append(r)
    md += ['Share flagged, overall and by timing class:', '', table(pd.DataFrame(rows), 2), '']
    rows = [dict(output=LABELS[(mo, col)], **{c: float((gc[col] >= 0.5).mean())
                                              for c, gc in us[us['model'] == mo].groupby('condition')})
            for mo, col in OUTPUTS]
    md += ['By condition (the columns in file order):',
           '', table(pd.DataFrame(rows)[['output'] + [c for c in conditions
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
    endpoint = ('Endpoint proxy only (unverified): if the feet\'s last samples were simultaneous, a session would be '
                f'off by its end_off. This is not ground-truth model accuracy. Proxy: synced if |end_off| <= {s["synced_max_ms"]} ms '
                if endpoint_proxy else
                'Against the time stamps: if the feet\'s last samples are simultaneous, as the sweeps say, a session is '
                f'off by its end_off. Label: synced if |end_off| <= {s["synced_max_ms"]} ms ')
    md += [endpoint +
           f'(n={int(((proxy == 0) & (us["model"] == "ours").to_numpy()).sum())}), desynced if >= '
           f'{s["desync_min_ms"]} ms (n={int(((proxy == 1) & (us["model"] == "ours").to_numpy()).sum())}); flagged at '
           'P(desync) >= 0.5:', '', table(pd.DataFrame(rows)), '']
    md += ['Best shift (ms) as exported, 5 / 25 / 50 / 75 / 95%: '
           + '; '.join(f'{mo} ' + quantiles(g['best_ms'], '{:.0f}') for mo, g in us.groupby('model')), '']
    return md


def corrected_sections(cfg, out, *, dataset, introduction):
    """After our correction: P(desync) before and after, what is still flagged, the candidates chosen and the
    residual offset the correction leaves."""
    cd = pd.read_csv(out / f'{dataset}_corrected.csv')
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
    md = ['## After our correction', '', *introduction(still_after),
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


def shifted_sections(out, *, dataset, label):
    """The heads on the sessions with the right foot shifted further (the configured inject_ms, both signs)."""
    im = pd.read_csv(out / f'{dataset}.csv')
    rows = []
    for (mo, col) in OUTPUTS:
        g = im[(im['model'] == mo) & (im['n_windows'] > 0) & (im['shift_ms'] != 0)]
        rows.append(dict(output=LABELS[(mo, col)], **{f'{int(k)} ms': float((gk[col] >= 0.5).mean())
                                                       for k, gk in g.groupby(g['shift_ms'].abs())}))
    return [f'## {label}, right foot shifted further', '',
            'Share flagged by the injected |shift| (added to whatever the export has):', '',
            table(pd.DataFrame(rows), 2), '']


def heads_sections(model, *, dataset, label, alignment_file, export_kind):
    """The heads' coefficients and the links to the pages and the corrected data."""
    heads = json.loads((model / 'heads.json').read_text())
    md = ['## Heads', '', '```', json.dumps({mo: {k: dict(zip(v['columns'], np.round(v['coef'], 3).tolist()))
                                                for k, v in h.items()} for mo, h in heads.items()}, indent=1),
          '```', '',
          'Interactive: [index](index.html) (the sessions), [training](training.html), '
          f'[calibration](calibration.html), [{label}]({dataset}.html).', '',
          f'The corrected data: {alignment_file} (the correction per session, its convention, coverage and caveats); '
          f'the repository\'s src/reconstruct.py (standalone) applies it to the {export_kind} exports.', '']
    return md


def recording_takes(corrected, files):
    """The established GaitVibe/Wipperman per-take JSON schema, in input order."""
    num = alignfile.num
    takes = {}
    for take, g in corrected.groupby('take', sort=False):
        before = g[g['when'] == 'before']
        r = before.iloc[0] if len(before) else g.iloc[0]
        p = {w: (g[g['when'] == w].iloc[0] if (g['when'] == w).any() else None) for w in ('before', 'after')}
        takes[take] = dict(
            grid_version=GRID_VERSION,
            subject=r['subject'], condition=r['condition'], duration_s=num(r['duration_s']), timing=r['timing'],
            start_off_ms=num(r['start_off_ms']), span_diff_ms=num(r['span_diff_ms']), end_off_ms=num(r['end_off_ms']),
            gap_rows=dict(left=int(r['gap_rows_l']), right=int(r['gap_rows_r'])),
            omitted_rows=int(r['omitted_rows']), long_gap_rows=int(r['long_gap_rows']),
            correction_ms=num(r['correction_ms']),
            correction_rows=None if pd.isna(r['correction_rows']) else int(r['correction_rows']),
            candidate=None if pd.isna(r['candidate']) else r['candidate'],
            **lr_refine.diagnostics(r),
            p_desync={w: None if v is None else dict(platt=num(v['p_platt']), logit=num(v['p_logit']))
                      for w, v in p.items()}, file=files[take])
    return takes
