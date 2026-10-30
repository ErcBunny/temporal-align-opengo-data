"""Wipperman report, alignment release, sources, coverage and caveats from the L/R inference tables."""

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .data import CONDITIONS, TIMING
from .settings import MODEL_SOURCE, resolve

LABELS = {('ours', 'p_platt'): 'Platt (zero-lag score)', ('ours', 'p_logit'): 'logistic (the sweep)'}
OUTPUTS = [('ours', 'p_platt'), ('ours', 'p_logit')]

ALIGNMENT_FILE = 'wipperman_alignment.json'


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
    'time': 'raw OpenGo time column, 10 ms grid; omitted time rows are reinserted as NaN, never compressed.',
    'reference': 'the left insole stays as exported. There is no simultaneous independent timing reference.',
    'correction': "R'[i] = R[i + c] on the restored full 10 ms grid, c = correction_rows = correction_ms / 10. "
                  'Frame indices are not original file row numbers. Positive c moves right data earlier; '
                  'empty beyond the export. All sampled right columns move together (pressure, acceleration, angular '
                  'velocity, force, CoP); sparse steps[] columns stay as exported.',
    'candidates': 'start at +/-refine_ms around 0/head/tail. Grow only while the edge score is still rising, '
                  'up to max_refine_ms and stride_fraction of the estimated stride. Accept a changed correction '
                  'only with raw score gain >= min_score_gain; reject changes near whole/half strides '
                  '(alias_tolerance_ms). Probabilities do not select corrections. No global wide-sweep maximum.',
    'weak_peak_fallback': 'if the selected raw score is below weak_score_max, also scan complete neighbourhoods '
                          'of the original 0/head/tail anchors (including across valleys), within rescue_max_ms '
                          'and rescue_stride_fraction of a known stride. Require raw score >= rescue_min_score, '
                          'reject whole/half-stride jumps and a still-rising boundary, then require at least '
                          'rescue_vote_fraction of rescue_min_windows or more scoring windows to have best '
                          'residual within rescue_vote_tolerance_ms and score >= rescue_min_score. No P-based selection.',
    'refinement': 'initial_correction_ms is the fixed-radius choice, correction_ms the final choice. '
                  'refinement_ms is the selected candidate radius; refinement_limit_ms is its period-dependent cap; '
                  'refinement_status records expanded, initial, small_gain, periodic_ambiguity, refinement_limit or weak_peak_recovered. '
                  'score_gain compares the selected score with the initial score. stride_ms only bounds the search; '
                  'search_boundary marks a still-rising boundary; periodic_rejected marks a rejected alias jump. '
                  'rescue_status, rescue_correction_ms, rescue_score, rescue_vote_fraction and rescue_windows '
                  'record the weak-peak fallback and its window agreement; overlapping windows are not independent truth.',
    'channels': 'force N, acceleration g, CoP fractions -0.5..0.5. The old CoP [%] header already stores fractions '
                '(observed -0.46..0.41); no factor of 100 is applied.',
    'short_recordings': 'if the wide sweep has no usable window, score +/-400 ms (head sweep plus injected shifts). '
                        'Unsearched outer shifts remain NaN; candidate-centred sweeps are still tried separately.',
    'timing': 'start_off_ms, span_diff_ms and end_off_ms are right minus left; timing uses 40 ms tolerance. '
              'These endpoint differences are hypotheses, not timing ground truth.',
    'p_desync': 'Platt (zero-lag score) and logistic (sweep features within +/-200 ms), calibrated on the six '
                'audited public datasets with a balanced class prior. Applied here without retraining. The after '
                'score uses the same curve and is a consistency check, not independent validation.',
}


def sources():
    from audit_core import alignfile
    return alignfile.source(
        'Wipperman et al. 2024, Digital wearable insole-based identification of knee arthropathies and gait '
        'signatures using machine learning. eLife 13:e86132; https://doi.org/10.7554/eLife.86132.',
        'https://github.com/regeneron-mpds/wipperman_digital_wearable_insole_ML; clone or download the repository '
        'including data/Moticon_timeseries/raw/*.txt. See its LICENSE for the released terms.',
        'DATA_DIR is the repository root wipperman_digital_wearable_insole_ML, holding '
        'data/Moticon_timeseries/raw/digital_insole_<HC|OA>_<participant>_<recording>.txt.',
        'The repository notebooks reproduce the manuscript classifiers and processed-feature analyses. They are '
        'not needed for this audit or reconstruction; original raw exports and this alignment file suffice.')


def coverage():
    from audit_core import alignfile
    s = alignfile.stream
    return [
        s('data/Moticon_timeseries/raw/*.txt: left insole', 'reference',
          'each bilateral export is a separate session; its left insole is the time base.'),
        s('data/Moticon_timeseries/raw/*.txt: sampled right insole columns', 'corrected',
          'constant 10 ms row shift against left, estimated by the existing learned L/R model. A null correction '
          'means there is no usable scoring window; those recordings stay as exported.'),
        s('raw exports with a missing or entirely empty foot', 'not corrected',
          'cannot score L/R without two feet; individual files and reasons are listed in excluded.'),
        s('raw exports: sparse steps[] event columns', 'not corrected',
          'event codes stay as exported, including the HC_04/04_f export; rederive events from corrected signals '
          'if their timing is needed.'),
        s('data/Moticon/*vGRF*.csv', 'not corrected',
          'processed stance-normalized curves; no continuous time axis to align or independently validate.'),
        s('data/Moticon/*summary_parameters.csv and speed_correlated_features.txt', 'not corrected',
          'derived gait features rather than synchronized waveform streams.'),
        s('data/GaitREC/*.csv', 'not corrected',
          'separate force-plate cohort, not simultaneous reference recordings of these insole participants.'),
    ]


def model_provenance(out):
    """Portable model identity and hashes; remove storage locations from older manifests on republication."""
    path = out / 'model/provenance.json'
    provenance = json.loads(path.read_text())
    if provenance['source'] != MODEL_SOURCE:
        provenance['source'] = MODEL_SOURCE
        path.write_text(json.dumps(provenance, indent=2) + '\n')
    return provenance


def write_alignment(cfg):
    """paths.out/ALIGNMENT_FILE in the format of the audits' (audit_core.alignfile.write()): the model, coverage,
    caveats and per session its timing, correction and P(desync) as exported and corrected, from
    wipperman_corrected.csv."""
    from audit_core import alignfile
    out = resolve(cfg['paths']['out'])
    c = pd.read_csv(out / 'wipperman_corrected.csv')
    c = c[c['model'] == 'ours']
    from .data import inventory, take_of
    root = resolve(cfg['paths']['wipperman'])
    paths, excluded = inventory(root)
    files = {take_of(p): p.relative_to(root).as_posix() for p in paths}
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
            initial_correction_ms=num(r['initial_correction_ms']), refinement_ms=num(r['refinement_ms']),
            refinement_limit_ms=num(r['refinement_limit_ms']), refinement_status=r['refinement_status'],
            score_gain=num(r['score_gain']), stride_ms=num(r['stride_ms']),
            search_boundary=bool(r['search_boundary']), periodic_rejected=bool(r['periodic_rejected']),
            rescue_status=r['rescue_status'], rescue_correction_ms=num(r['rescue_correction_ms']),
            rescue_score=num(r['rescue_score']), rescue_vote_fraction=num(r['rescue_vote_fraction']),
            rescue_windows=int(r['rescue_windows']),
            p_desync={w: None if v is None else dict(platt=num(v['p_platt']), logit=num(v['p_logit']))
                      for w, v in p.items()}, file=files[take])
    flagged = lambda w, h: [k for k, t in takes.items() if t['p_desync'][w] and (t['p_desync'][w][h] or 0) >= 0.5]
    caveats = [
        alignfile.caveat('no ground truth', list(takes),
                         'no simultaneous independent reference is released. The correction is the best of three '
                         'bounded adaptive candidate neighbourhoods by a learned L/R score. Gait periodicity can produce competing '
                         'peaks; the model has not been calibrated on this cohort.',
                         'treat corrections as estimates and compare the before/after plot and score curve.'),
        alignfile.caveat('single-foot export', [t['take'] for t in excluded],
                         'one foot has no valid samples or no columns; L/R scoring is impossible.',
                         'use as exported; see excluded for the file and missing foot.'),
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
        alignfile.caveat('step event columns', ['HC_04/04_f'],
                         'sparse steps[] event codes stay on the original export timeline.',
                         'derive events again from the corrected right signals where timing matters.'),
        alignfile.caveat('adaptive expansion', [k for k, t in takes.items()
                                               if t['correction_ms'] != t['initial_correction_ms']],
                         'a rising fixed-radius boundary was expanded, with period and minimum-score-gain guards. '
                         'This is a better score-supported candidate, not independent timing ground truth.',
                         'compare the initial and final markers on the session page; see refinement comparison.'),
        alignfile.caveat('weak local peak recovered', [k for k, t in takes.items()
                                                     if t['refinement_status'] == 'weak_peak_recovered'],
                         'the initial correction was a weak local peak separated by a valley from a much stronger '
                         'bounded alternative. The alternative passed period and per-window agreement checks.',
                         'inspect the initial/final markers and rescue diagnostics; window agreement is supporting '
                         'evidence, not an independent clock.'),
        alignfile.caveat('rising search boundary', [k for k, t in takes.items() if t['search_boundary']],
                         'the retained candidate lies on a still-rising search edge; a larger change was limited '
                         'or had insufficient score gain. A boundary alone does not imply high P(desync).',
                         'inspect the curve and refinement_status before using precise timing.'),
        alignfile.caveat('periodic alternative rejected', [k for k, t in takes.items() if t['periodic_rejected']],
                         'an expanded alternative was near a whole/half stride from the initial choice.',
                         'keep the initial choice and inspect the periodic ambiguity.'),
        alignfile.caveat('constant shift only', list(takes),
                         'one constant shift per recording; drift and within-recording jumps are not fitted.',
                         'inspect local agreement throughout longer recordings before time-critical use.'),
    ]
    alignfile.write(out / ALIGNMENT_FILE, cfg['_path'], sources(), coverage(), caveats,
                    description='Wipperman 2024: the right insole on the left insole\'s timeline, per insole '
                                'text session: all it takes to build the left/right aligned data from the raw '
                                'OpenGo exports (see model).',
                    model=ALIGNMENT_MODEL, provenance=model_provenance(out),
                    excluded=excluded, takes=takes)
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
    md = ['# Wipperman 2024 L/R sync audit', '',
          'Only the left and the right insole are aligned, one against the other, in every raw OpenGo insole '
          'text export; the ImbalanSense audit\'s L/R alignment encoder and two P(desync) heads are applied unchanged '
          f'(no retraining here). Two heads give P(desync): Platt on the zero-lag score, logistic on the sweep within '
          f'±{s["span_ms"]} ms (zero-lag and best score, |best shift|, peak sharpness). GaitREC is a separate '
          'force-plate cohort, not a simultaneous timing reference; processed curves and gait summaries stay as released.', '']
    from .data import inventory
    _, excluded = inventory(resolve(cfg['paths']['wipperman']))
    md += ['## Excluded raw exports', '', table(pd.DataFrame(excluded)[['take', 'file', 'reason']]), '',
           'All other raw exports have individual plots, including recordings without a usable moving window. '
           'HC ids and OA ids are separate subjects. HC recording suffix: repeat plus f/n/s speed; OA: D1/D85 visit.',
           '', 'Inference only: [model provenance and SHA-256 hashes](model/provenance.json). '
           'The encoder, normalization and calibrated heads are copied unchanged; no training or calibration here.',
           '', 'The old CoP [%] columns contain fractions (-0.46..0.41), matching the trained model without scaling.', '']
    md += model_sections(cfg, model)
    md += exported_sections(cfg, out)
    md += corrected_sections(cfg, out)
    md += shifted_sections(out)
    md += heads_sections(model)
    (out / 'report.md').write_text('\n'.join(md))
    print(f'report: {out / "report.md"}')
    write_alignment(cfg)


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
            'onto its reference clock by its audit correction). ImbalanSense and Wipperman are not part of that '
            'training corpus or of the calibration below (neither has left/right ground truth): both audits only apply '
            'the trained model. The tables below are that model\'s, copied with it from paths.model; nothing here is '
            'retrained on Wipperman.', '',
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
    """Wipperman as exported: the sessions, their timing, the heads' flags and their agreement, the residual shift
    against the timing hypotheses, the heads against the time stamps, and the best shift's quantiles."""
    s = cfg['session']
    im = pd.read_csv(out / 'wipperman.csv')
    d0 = im[im['shift_ms'] == 0]
    us = d0[(d0['model'] == 'ours') & (d0['n_windows'] > 0)]
    md = ['## Wipperman as exported', '',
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
    md += ['Endpoint proxy only (unverified): if the feet\'s last samples were simultaneous, a session would be '
           f'off by its end_off. This is not ground-truth model accuracy. Proxy: synced if |end_off| <= {s["synced_max_ms"]} ms '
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
    cd = pd.read_csv(out / 'wipperman_corrected.csv')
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
          f'initial radius ±{cfg["wipperman"]["refine_ms"]} ms, rising boundaries expanded up to '
          f'{cfg["wipperman"]["max_refine_ms"]} ms (also capped by a quarter estimated stride), requiring score '
          'gain >=0.02 and rejecting whole/half-stride jumps. Weak selected scores <0.1 also get a bounded '
          '300 ms / 30%-stride valley-crossing search, requiring score >=0.5 and >=75% window support '
          '(at least 3 windows, best residual within 30 ms). The highest permitted score wins. Sessions still '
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
    """The heads on the sessions with the right foot shifted further (wipperman.inject_ms, both signs)."""
    im = pd.read_csv(out / 'wipperman.csv')
    rows = []
    for (mo, col) in OUTPUTS:
        g = im[(im['model'] == mo) & (im['n_windows'] > 0) & (im['shift_ms'] != 0)]
        rows.append(dict(output=LABELS[(mo, col)], **{f'{int(k)} ms': float((gk[col] >= 0.5).mean())
                                                       for k, gk in g.groupby(g['shift_ms'].abs())}))
    return ['## Wipperman, right foot shifted further', '',
            'Share flagged by the injected |shift| (added to whatever the export has):', '',
            table(pd.DataFrame(rows), 2), '']


def heads_sections(model):
    """The heads' coefficients and the links to the pages and the corrected data."""
    heads = json.load(open(model / 'heads.json'))
    md = ['## Heads', '', '```', json.dumps({mo: {k: dict(zip(v['columns'], np.round(v['coef'], 3).tolist()))
                                                for k, v in h.items()} for mo, h in heads.items()}, indent=1),
          '```', '',
          'Interactive: [index](index.html) (the sessions), [training](training.html), '
          '[calibration](calibration.html), [Wipperman](wipperman.html).', '',
          f'The corrected data: {ALIGNMENT_FILE} (the correction per session, its convention, coverage and caveats) '
          'and reconstruct.py next to it (a standalone script that applies it to the raw OpenGo exports).', '']
    return md
