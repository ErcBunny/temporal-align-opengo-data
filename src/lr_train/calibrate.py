"""Sessions of the held-out subjects, the heads that turn a session's sweep into P(desync), and their evaluation.

Sessions: the validation and test subjects' runs cut into evaluation.session_s pieces, at most
evaluation.max_sessions_per_dataset per dataset and split. Each is swept once (audit_core.lr_score.Scorer.curves(),
wide_span()); every injected shift d (evaluation.shifts_ms and, beyond the sweep, evaluation.large_shifts_ms except
those within negatives.stride_tolerance_ms of a whole or half stride of the session; both signs) is read off that curve
(audit_core.lr_score.features()). Label: synced if |d| <= session.synced_max_ms, desynced if |d| >=
session.desync_min_ms, else the grey zone (kept for the rates by shift, left out of fitting and of the scores).

Heads, fitted on the validation sessions with both classes weighted equally (so P(desync) assumes a 50% prior): platt,
logistic regression on the zero-lag score s0; logit, logistic regression on the standardized s0, best score, |best
shift| and peak sharpness. MODELS: the model scored ('ours'; the tables keep a model column).

Writes to paths.out: curves_<split>.npz and sessions_meta_<split>.csv (per session its curve, usable windows, stride),
features_<split>.csv (per session and shift: the features and the label), heads.json, sessions_test.csv (the test rows
with P(desync) per head), evaluation.csv (per head: AUROC, AP, Brier, ECE, rates at P >= 0.5; overall and by dataset)
and rates_by_shift.csv."""

import json

import numpy as np
import pandas as pd

from . import corpus
from .settings import resolve
from audit_core import lr_audit as _lr_audit
from audit_core.lr_score import FEATURES, Scorer, features
from audit_core.lr_windows import locks, stride_s

from audit_core.lr_audit import MODELS, predict, signed
sigmoid = _lr_audit.sigmoid


def scorers(cfg):
    _lr_audit.validate_model(cfg, resolve(cfg['paths']['out']), heads=False)
    return {'ours': Scorer(resolve(cfg['paths']['out']))}


def wide_span(cfg):
    e = cfg['evaluation']
    return (cfg['session']['span_ms'] + max(e['shifts_ms'] + e['large_shifts_ms'])) // cfg['data']['grid_ms']


def saved_split(model, table):
    """The subject split saved with the trained bundle, as (dataset, subject) -> train/val/test.

    Calibration and evaluation must use the split the encoder was trained on; recomputing it from the current config
    would silently move a subject to the other side after a config reorder or a seed/split edit."""
    path = resolve(model) / 'split.csv'
    try:
        saved = pd.read_csv(path, dtype={'dataset': str, 'subject': str})
    except FileNotFoundError as exc:
        raise SystemExit(f'{path}: the trained bundle has no saved subject split') from exc
    split = {(row.dataset, row.subject): row.split for row in saved.itertuples()}
    missing = set(zip(table['dataset'], table['subject'])) - set(split)
    if missing:
        raise SystemExit(f'{path}: the saved split does not cover {len(missing)} corpus subjects')
    return split


def held_out_sessions(cfg, which):
    """[(dataset, subject, take, L, R)] of split ``which``: runs cut into session_s pieces, capped per dataset."""
    data = corpus.load(cfg, frozen_model=resolve(cfg['paths']['out']))
    table = pd.concat([t for _, _, t in data.values()], ignore_index=True)
    split = saved_split(cfg['paths']['out'], table)
    n = int(cfg['evaluation']['session_s'] * 1000 / cfg['data']['grid_ms'])
    rng = np.random.default_rng(cfg['data']['seed'] + (1 if which == 'test' else 2))
    out = []
    for dataset, (L, R, t) in data.items():
        pieces = []
        for r in t.itertuples():
            if split[(dataset, r.subject)] != which:
                continue
            for a in range(0, r.length - n + 1, n):
                pieces.append((dataset, r.subject, r.take, r.start + a))
        cap = cfg['evaluation']['max_sessions_per_dataset']
        if len(pieces) > cap:
            pieces = [pieces[k] for k in np.sort(rng.choice(len(pieces), cap, replace=False))]
        out += [(d, s, tk, L[a:a + n], R[a:a + n]) for d, s, tk, a in pieces]
    return out


def frozen_curve_mean(values):
    """The frozen calibration protocol requires a fully observed rectangle."""
    if not np.isfinite(values).all():
        raise ValueError('Frozen calibration/read-off requires all diagnostic cells finite; '
                         'missing cells need an explicit feature-cohort protocol')
    return values.mean(axis=0)


def sweep_split(cfg, which, sc):
    """Per session its mean curve over the usable windows (NaN: none usable), and its stride (windows.stride_s())."""
    span = wide_span(cfg)
    sessions = held_out_sessions(cfg, which)
    curves = {m: np.full((len(sessions), 2 * span + 1), np.nan, np.float32) for m in MODELS}
    nwin = {m: np.zeros(len(sessions), int) for m in MODELS}
    strides = np.full(len(sessions), np.nan)
    for k, (_, _, _, L, R) in enumerate(sessions):
        st = stride_s(L[:, 0].astype(np.float64), 1000 / cfg['data']['grid_ms'])
        strides[k] = np.nan if st is None else st
        for m in MODELS:
            c, starts = sc[m].curves(L, R, span, cfg)
            if c is not None:
                curves[m][k] = frozen_curve_mean(c)
                nwin[m][k] = len(starts)
        if (k + 1) % 500 == 0:
            print(f'  {which}: {k + 1}/{len(sessions)} sessions swept', flush=True)
    meta = pd.DataFrame([dict(dataset=d, subject=s, take=t) for d, s, t, _, _ in sessions])
    meta['stride_s'] = strides
    np.savez(resolve(cfg['paths']['out']) / f'curves_{which}.npz', **{f'curve_{m}': curves[m] for m in MODELS},
             **{f'nwin_{m}': nwin[m] for m in MODELS})
    meta.to_csv(resolve(cfg['paths']['out']) / f'sessions_meta_{which}.csv', index=False)
    return meta, curves, nwin


def label(d_ms, cfg):
    s = cfg['session']
    return 0 if abs(d_ms) <= s['synced_max_ms'] else 1 if abs(d_ms) >= s['desync_min_ms'] else -1


def expand(cfg, meta, curves, nwin, shifts_ms, large_ms=()):
    """One row per session and injected shift: the features (score.features()) and the label; the large shifts
    only where they do not lock onto another step of the session (windows.locks())."""
    g, span = cfg['data']['grid_ms'], cfg['session']['span_ms'] // cfg['data']['grid_ms']
    tol = cfg['negatives']['stride_tolerance_ms']
    rows = []
    for m in MODELS:
        for k, r in enumerate(meta.itertuples()):
            if nwin[m][k] == 0:
                continue
            stride = None if not np.isfinite(r.stride_s) else r.stride_s
            for d in list(shifts_ms) + [d for d in large_ms if not locks(d, stride, tol)]:
                f = features(curves[m][k], int(round(d / g)), span, g)
                rows.append(dict(model=m, session=k, dataset=r.dataset, subject=r.subject, take=r.take, shift_ms=d,
                                 label=label(d, cfg), n_windows=int(nwin[m][k]), **f))
    return pd.DataFrame(rows)


def fit_heads(rows):
    """platt (s0) and logit (FEATURES, standardized) logistic regressions, classes weighted equally."""
    from sklearn.linear_model import LogisticRegression
    heads = {}
    for m, g in rows[rows['label'] >= 0].groupby('model'):
        y = g['label'].to_numpy()
        h = {}
        for name, cols in (('platt', ['s0']), ('logit', FEATURES)):
            X = g[cols].to_numpy(float)
            mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-12
            lr = LogisticRegression(C=10.0, class_weight='balanced', max_iter=5000).fit((X - mu) / sd, y)
            h[name] = dict(columns=cols, mean=mu.tolist(), std=sd.tolist(), coef=lr.coef_[0].tolist(),
                           intercept=float(lr.intercept_[0]))
        heads[m] = h
    return heads


def ece(p, y, bins=10):
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p >= a) & ((p < b) if b < 1 else (p <= b))
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def metrics(p, y):
    from sklearn.metrics import average_precision_score, roc_auc_score
    flag = p >= 0.5
    out = dict(n=len(y), auroc=float(roc_auc_score(y, p)) if len(set(y)) > 1 else np.nan,
               ap=float(average_precision_score(y, p)) if len(set(y)) > 1 else np.nan,
               brier=float(np.mean((p - y) ** 2)), ece=ece(p, y),
               fpr=float(flag[y == 0].mean()), tpr=float(flag[y == 1].mean()))
    out['balanced_acc'] = (out['tpr'] + 1 - out['fpr']) / 2
    return out


OUTPUTS = [('ours', 'p_platt'), ('ours', 'p_logit')]


def run(cfg):
    """Sweep the validation and test sessions, fit the heads on validation."""
    out = resolve(cfg['paths']['out'])
    sc = scorers(cfg)
    shifts = signed(cfg['evaluation']['shifts_ms'])
    for which in ('val', 'test'):
        meta, curves, nwin = sweep_split(cfg, which, sc)
        expand(cfg, meta, curves, nwin, shifts, signed(cfg['evaluation']['large_shifts_ms'])).to_csv(
            out / f'features_{which}.csv', index=False)
    heads = fit_heads(pd.read_csv(out / 'features_val.csv', dtype={'subject': str}))
    with open(out / 'heads.json', 'w') as stream:
        json.dump(heads, stream, indent=1)
    print('heads fitted:', {m: {k: dict(zip(v['columns'], np.round(v['coef'], 3))) for k, v in h.items()}
                            for m, h in heads.items()}, flush=True)


def readoff_check(cfg, n_sessions=200, shifts_ms=(30, 50, 100, 200, 500, 1000), seed=7):
    """How well an injected shift read off a session's curve (expand(): the windows fixed, features(curve, d)) stands
    for the session actually shifted: for n_sessions test sessions with usable windows and each shift d (both signs),
    the right foot moved by d within the session (R'[i] = R[i + d], the |d| frames without a partner dropped at one
    end), swept again (Scorer.curves(): its own usable windows) and its features read at 0. Writes readoff_check.csv
    (per session and shift: s0 and P(desync) per head, read off and actually shifted) and prints the agreement."""
    out = resolve(cfg['paths']['out'])
    sc, heads = scorers(cfg)['ours'], json.load(open(out / 'heads.json'))
    g, inner = cfg['data']['grid_ms'], cfg['session']['span_ms'] // cfg['data']['grid_ms']
    sessions = held_out_sessions(cfg, 'test')
    z = np.load(out / 'curves_test.npz')
    curves, nwin = z['curve_ours'], z['nwin_ours']
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(np.flatnonzero(nwin > 0), min(n_sessions, int((nwin > 0).sum())), replace=False))
    rows = []
    for k in pick:
        dataset, _, take, L, R = sessions[k]
        n = len(L)
        for d in signed(shifts_ms):
            f = int(round(d / g))
            Ls, Rs = (L[:n - f], R[f:]) if f >= 0 else (L[-f:], R[:n + f])
            c, starts = sc.curves(Ls, Rs, inner, cfg)
            base = dict(model='ours', session=int(k), dataset=dataset, take=take, shift_ms=d, label=label(d, cfg))
            rows.append(dict(base, how='read off', n_windows=int(nwin[k]), **features(curves[k], f, inner, g)))
            if c is not None:
                rows.append(dict(base, how='shifted', n_windows=len(starts), **features(frozen_curve_mean(c), 0, inner, g)))
    df = predict(pd.DataFrame(rows), heads)
    df.to_csv(out / 'readoff_check.csv', index=False)
    wide = df.pivot_table(index=['session', 'shift_ms'], columns='how', values=['s0', 'p_logit', 'p_platt']).dropna()
    print(f'read off vs actually shifted: {len(pick)} test sessions, {len(wide)} (session, shift) pairs', flush=True)
    for d, w in wide.groupby(wide.index.get_level_values('shift_ms').map(abs)):
        same = {h: float(((w[(f'p_{h}', 'read off')] >= 0.5) == (w[(f'p_{h}', 'shifted')] >= 0.5)).mean())
                for h in ('logit', 'platt')}
        print(f'  |d| {d:5.0f} ms: |delta s0| median {np.median(np.abs(w[("s0", "read off")] - w[("s0", "shifted")])):.3f}; '
              f'same decision: logit {same["logit"]:.1%}, platt {same["platt"]:.1%}', flush=True)


def evaluate(cfg):
    """Predictions on the test sessions and the scores per head (overall, by dataset), rates by shift."""
    out = resolve(cfg['paths']['out'])
    heads = json.load(open(out / 'heads.json'))
    rows = predict(pd.read_csv(out / 'features_test.csv', dtype={'subject': str}), heads)
    rows.to_csv(out / 'sessions_test.csv', index=False)
    res = []
    for m, col in OUTPUTS:
        g = rows[(rows['model'] == m) & (rows['label'] >= 0)]
        res.append(dict(model=m, head=col[2:], dataset='all',
                        **metrics(g[col].to_numpy(float), g['label'].to_numpy())))
        for d, gd in g.groupby('dataset'):
            res.append(dict(model=m, head=col[2:], dataset=d,
                            **metrics(gd[col].to_numpy(float), gd['label'].to_numpy())))
    ev = pd.DataFrame(res)
    ev.to_csv(out / 'evaluation.csv', index=False)
    rates = []
    for m, col in OUTPUTS:
        g = rows[rows['model'] == m]
        for d, gd in g.groupby(g['shift_ms'].abs()):
            rates.append(dict(model=m, head=col[2:], abs_shift_ms=d,
                              flagged=float((gd[col] >= 0.5).mean()), n=len(gd)))
    pd.DataFrame(rates).to_csv(out / 'rates_by_shift.csv', index=False)
    print(ev[ev['dataset'] == 'all'].round(3).to_string(index=False), flush=True)
