"""Left-right model and application figures (Figures 7-12).

All values come from the learned model bundle (``<audit_dir>/lr_model``) and the
learned L/R audits' alignment files and take pages.
"""

import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from . import common
from .common import C, CORR_CMAP, GUIDE, LR_NAMES, THRESH, ZERO

INPUTS = (
    'imbalansense/imbalansense_alignment.json',
    'gaitvibe/gaitvibe_alignment.json',
    'wipperman/wipperman_alignment.json',
    'lr_model/split.csv',
    'lr_model/metrics.csv',
    'lr_model/features_val.csv',
    'lr_model/features_test.csv',
    'lr_model/curves_test.npz',
    'lr_model/rates_by_shift.csv',
    'lr_model/evaluation.csv',
    'lr_model/heads.json',
)


def logit10(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log10(p / (1 - p))


def _predict(head, rows):
    cols = head['columns']
    mean = np.asarray(head['mean'], float)
    std = np.asarray(head['std'], float)
    coef = np.asarray(head['coef'], float)
    x = np.array([[float(row[c]) for c in cols] for row, _ in rows])
    y = np.array([label for _, label in rows], float)
    logits = ((x - mean) / std) @ coef + head['intercept']
    p = 1.0 / (1.0 + np.exp(-logits))
    return p, y


def _balanced_weights(y):
    y = np.asarray(y, float)
    n1 = float(np.sum(y == 1))
    n0 = float(np.sum(y == 0))
    if n1 == 0.0 or n0 == 0.0:
        return np.full(len(y), 1.0 / max(len(y), 1), float)
    return np.where(y == 1, 0.5 / n1, 0.5 / n0)


def _reliability_bins(p, y, bins=10, balanced=True):
    p = np.asarray(p, float)
    y = np.asarray(y, float)
    n1 = float(np.sum(y == 1))
    n0 = float(np.sum(y == 0))
    use_balanced = balanced and n1 > 0.0 and n0 > 0.0
    w = _balanced_weights(y) if use_balanced else np.full(len(y), 1.0 / max(len(y), 1), float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    xs, ys, ns, lo, hi = [], [], [], [], []
    z = 1.959963984540054
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p >= a) & ((p < b) if b < 1.0 else (p <= b))
        if not m.any():
            continue
        wm = w[m]
        mp = float(np.average(p[m], weights=wm))
        my = float(np.average(y[m], weights=wm))
        xs.append(mp)
        ys.append(my)
        ns.append(int(m.sum()))
        k1 = float(np.sum(y[m] == 1))
        k0 = float(np.sum(y[m] == 0))
        if use_balanced:
            if k1 > 0.0 and k0 > 0.0:
                eta = np.log((k1 / n1) / (k0 / n0))
                se = np.sqrt(max(0.0, (1.0 / k1 - 1.0 / n1) + (1.0 / k0 - 1.0 / n0)))
            else:
                eta = np.log(((k1 + 0.5) / (n1 + 1.0)) / ((k0 + 0.5) / (n0 + 1.0)))
                se = np.sqrt(max(0.0, (1.0 / (k1 + 0.5) - 1.0 / (n1 + 1.0))
                                 + (1.0 / (k0 + 0.5) - 1.0 / (n0 + 1.0))))
            lo_val = float(1.0 / (1.0 + np.exp(-(eta - z * se))))
            hi_val = float(1.0 / (1.0 + np.exp(-(eta + z * se))))
        else:
            n_bin = float(m.sum())
            ph = k1 / n_bin
            denom = 1.0 + z * z / n_bin
            centre = (ph + z * z / (2.0 * n_bin)) / denom
            half = z * np.sqrt((ph * (1.0 - ph) + z * z / (4.0 * n_bin)) / n_bin) / denom
            lo_val = float(max(0.0, centre - half))
            hi_val = float(min(1.0, centre + half))
        lo.append(min(lo_val, my))
        hi.append(max(hi_val, my))
    return (np.asarray(xs, float), np.asarray(ys, float), np.asarray(ns, int),
            np.asarray(lo, float), np.asarray(hi, float))


def _reliability(p, y, bins=10, balanced=True):
    xs, ys, ns, _, _ = _reliability_bins(p, y, bins=bins, balanced=balanced)
    return xs.tolist(), ys.tolist(), ns.tolist()


def _calibration_metrics(p, y, bins=10, balanced=True):
    p = np.asarray(p, float)
    y = np.asarray(y, float)
    n1 = float(np.sum(y == 1))
    n0 = float(np.sum(y == 0))
    use_balanced = balanced and n1 > 0.0 and n0 > 0.0
    w = _balanced_weights(y) if use_balanced else np.full(len(y), 1.0 / max(len(y), 1), float)
    brier = float(np.sum(w * (p - y) ** 2))
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p >= a) & ((p < b) if b < 1.0 else (p <= b))
        if m.any():
            wm = w[m]
            ece += float(wm.sum()) * abs(float(np.average(y[m], weights=wm))
                                         - float(np.average(p[m], weights=wm)))
    return dict(brier=brier, ece=float(ece))


def _trace(plot, name):
    for trace in plot:
        if trace.get('name') == name:
            return trace
    raise ValueError(f'no {name!r} trace on the take page')


def _xy(trace):
    x = np.asarray(trace['x'], float)
    y = np.asarray(trace['y'], float)
    m = np.isfinite(x) & np.isfinite(y)
    return x[m], y[m]


def training_figure(audit_dir, out_path):
    """Figure 7: training corpus, training curves and held-out raw score."""
    split = {}
    with (audit_dir / 'lr_model/split.csv').open() as fh:
        for row in csv.DictReader(fh):
            split[(row['dataset'], row['subject'])] = row['split']

    corpus = {}
    for path in sorted((audit_dir / 'lr_model/corpus').glob('*.csv')):
        ds = path.stem
        hours = {'train': 0.0, 'val': 0.0, 'test': 0.0, 'unknown': 0.0}
        takes, subjects, runs = set(), set(), 0
        with path.open() as fh:
            for row in csv.DictReader(fh):
                key = (ds, row['subject'])
                part = split.get(key, 'unknown')
                hours[part] += float(row['length']) / 100.0 / 3600.0
                takes.add(row['take'])
                subjects.add(row['subject'])
                runs += 1
        corpus[ds] = dict(hours=hours, takes=len(takes), subjects=len(subjects),
                          runs=runs)

    metrics = list(csv.DictReader((audit_dir / 'lr_model/metrics.csv').open()))
    test = []
    with (audit_dir / 'lr_model/features_test.csv').open() as fh:
        for row in csv.DictReader(fh):
            label = int(float(row['label']))
            if label in (0, 1):
                shift = float(row['shift_ms'])
                test.append((shift, float(row['s0']), label))
    scores = np.array([v for _, v, _ in test])
    score_labels = np.array([lab for _, _, lab in test])
    pos, neg = scores[score_labels == 0], scores[score_labels == 1]
    neg_sorted = np.sort(neg)
    hi = np.searchsorted(neg_sorted, pos, side='right')
    lo = np.searchsorted(neg_sorted, pos, side='left')
    test_auc = float((lo + 0.5 * (hi - lo)).sum() / (len(pos) * len(neg)))

    fig = plt.figure(figsize=(12.6, 4.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.08, 1.0, 1.22], wspace=0.36)
    ax = fig.add_subplot(gs[0, 0])
    order = sorted(corpus, key=lambda d: -sum(corpus[d]['hours'].values()))
    dataset_names = {'hgom': 'HGOM', 'humaps': 'HUMAPS-4D', 'kedl': 'KEDL',
                     'prism': 'PRISM', 'step2motion': 'Step2Motion',
                     'underpressure': 'UnderPressure', 'wgpd': 'WearGait-PD'}
    colors = {'train': C['ref'], 'val': C['lr'], 'test': C['test']}
    left = np.zeros(len(order))
    for part in ('train', 'val', 'test'):
        vals = np.array([corpus[d]['hours'][part] for d in order])
        ax.barh(range(len(order)), vals, left=left, color=colors[part],
                height=0.62, label=part)
        left += vals
    for i, d in enumerate(order):
        total = sum(corpus[d]['hours'].values())
        ax.text(total + 0.25, i,
                f"{total:.1f} h · {corpus[d]['takes']} takes",
                va='center', fontsize=6.4, color=C['muted'])
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([dataset_names.get(d, d) for d in order])
    ax.invert_yaxis()
    ax.set_xlabel('hours')
    ax.set_xlim(0, max(left) * 1.50 if len(left) else 1)
    ax.legend(loc='lower right', frameon=False, ncol=3, title='split')
    ax.set_title('Training corpus', loc='left', pad=4)
    ax.grid(axis='y', visible=False)

    ax2 = fig.add_subplot(gs[0, 1])
    epoch = np.array([float(r['epoch']) for r in metrics])
    loss = np.array([float(r['train_loss']) for r in metrics])
    auc = np.array([float(r['val_auc']) for r in metrics])
    best = int(np.argmax(auc))
    ax2.plot(epoch, loss, color=C['ref'], lw=1.4, label='train loss')
    ax2.set_xlabel('epoch')
    ax2.set_ylabel('train loss', color=C['ref'])
    ax2.tick_params(axis='y', colors=C['ref'])
    ax3 = ax2.twinx()
    ax3.plot(epoch, auc, color=C['lr'], lw=1.4, label='validation AUROC')
    ax3.tick_params(axis='y', colors=C['lr'])
    ax3.set_ylim(min(0.85, float(np.min(auc))), 1.0)
    ax3.axvline(epoch[best], **GUIDE)
    ax3.plot(epoch[best], auc[best], marker='o', ms=4, color=C['lr'])
    ax3.annotate(f'best {auc[best]:.3f} @ {int(epoch[best])}',
                 xy=(epoch[best], auc[best]), xytext=(6, -12),
                 textcoords='offset points', fontsize=7, color=C['lr'])
    ax2.set_title('Training curves', loc='left', pad=4)
    ax2.grid(True)
    ax3.grid(False)
    lines = [Line2D([], [], color=C['ref'], lw=1.4, label='train loss'),
             Line2D([], [], color=C['lr'], lw=1.4, label='validation AUROC')]
    ax2.legend(handles=lines, loc='center right', frameon=False)

    right = gs[0, 2]
    ax4 = fig.add_subplot(right)
    with np.load(audit_dir / 'lr_model/curves_test.npz') as npz:
        curves = npz['curve_ours']
    half = curves.shape[1] // 2
    shift_grid = (np.arange(curves.shape[1]) - half) * 10.0
    med = np.nanmean(curves, axis=0)
    lo = np.nanpercentile(curves, 5, axis=0)
    hi = np.nanpercentile(curves, 95, axis=0)
    ax4.fill_between(shift_grid, lo, hi, color=C['ref'], alpha=0.16, lw=0)
    ax4.plot(shift_grid, med, color=C['ref'], lw=1.0, marker='o', ms=0.9)

    ax4.axvline(0, **ZERO)
    ax4.axvline(-30, **THRESH)
    ax4.axvline(30, **THRESH)
    ax4.text(-32, 0.85, '−30 ms', ha='right', va='top', fontsize=6,
             color=C['muted'])
    ax4.text(32, 0.85, '30 ms', ha='left', va='top', fontsize=6,
             color=C['muted'])

    ax4.set_xscale('symlog', linthresh=10)
    ax4.set_xlim(-2200, 2200)
    ax4.set_xticks([-2000, -100, -10, 0, 10, 100, 2000])
    ax4.set_xticklabels(['-2000', '-100', '-10', '0', '10', '100', '2000'],
                        fontsize=6.2)
    ax4.set_xlabel('raw curve shift (ms, symlog 10 ms; 10 ms grid)', labelpad=1)
    ax4.grid(which='minor', visible=False)
    ax4.tick_params(axis='x', which='minor', bottom=False)
    ax4.set_ylabel('raw score $s_0$')
    ax4.set_title('Held-out raw score', loc='left', pad=3, fontsize=8.5)
    ax4.text(0.03, 0.05, f'AUROC {test_auc:.3f}', transform=ax4.transAxes,
             fontsize=6.4, color=C['muted'], va='bottom')

    fig.suptitle('Left–right sync model: training and held-out score', y=1.02,
                 fontsize=11.5, fontweight='bold')
    common.save(fig, out_path)


def heldout_figure(audit_dir, out_path):
    """Figure 8: logit-head detection and calibration on held-out test subjects."""
    rates = list(csv.DictReader((audit_dir / 'lr_model/rates_by_shift.csv').open()))
    eval_rows = list(csv.DictReader((audit_dir / 'lr_model/evaluation.csv').open()))
    head = json.loads((audit_dir / 'lr_model/heads.json').read_text())['ours']['logit']

    feat_test = []
    with (audit_dir / 'lr_model/features_test.csv').open() as fh:
        for row in csv.DictReader(fh):
            label = int(float(row['label']))
            if label in (0, 1):
                feat_test.append((row, label))

    fig = plt.figure(figsize=(12.6, 4.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.0], wspace=0.30)
    ax = fig.add_subplot(gs[0, 0])
    rows = [r for r in rates if r['head'] == 'logit'
            and float(r['abs_shift_ms']) <= 200.0]
    x = np.array([float(r['abs_shift_ms']) for r in rows])
    y = np.array([float(r['flagged']) for r in rows])
    ax.plot(x, y, color=C['ref'], marker='s', ms=3.2, lw=1.2)
    ax.axvline(30, **THRESH)
    ax.text(31, 0.02, '30 ms', fontsize=7, color=C['muted'], va='bottom')
    ax.set_xlim(0, 200)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel('injected |shift| (ms)')
    ax.set_ylabel('flagged share')
    ax.set_title('Detection on held-out test subjects', loc='left', pad=4)

    row = next(r for r in eval_rows
               if r['model'] == 'ours' and r['head'] == 'logit'
               and r['dataset'] == 'all')
    p, y_true = _predict(head, feat_test)
    order = np.argsort(-p)
    hits = (y_true[order] == 1).astype(float)
    tpr = np.r_[0.0, np.cumsum(hits) / hits.sum()]
    fpr = np.r_[0.0, np.cumsum(1.0 - hits) / (1.0 - hits).sum()]
    ax_roc = fig.add_subplot(gs[0, 1])
    chance = np.logspace(-4, 0, 100)
    ax_roc.plot(chance, chance, **GUIDE)
    keep = fpr > 0
    ax_roc.plot(fpr[keep], tpr[keep], color=C['ref'], lw=1.5)
    ax_roc.set_xscale('log')
    ax_roc.set_xlim(1e-4, 1)
    ax_roc.set_ylim(0, 1.02)
    ax_roc.set_xticks([1e-4, 1e-3, 1e-2, 0.1, 1])
    ax_roc.set_xticklabels(['1e-4', '1e-3', '1e-2', '0.1', '1'])
    ax_roc.set_xlabel('false-positive rate (log scale)')
    ax_roc.set_ylabel('true-positive rate')
    ax_roc.set_title(f"ROC, AUROC {float(row['auroc']):.3f}",
                     loc='left', pad=4)

    ax2 = fig.add_subplot(gs[0, 2])
    ax2.plot([0, 1], [0, 1], **GUIDE)
    xs, ys, _, lo, hi = _reliability_bins(p, y_true, bins=10, balanced=True)
    cal = _calibration_metrics(p, y_true, bins=10, balanced=True)
    ax2.errorbar(xs, ys, yerr=[ys - lo, hi - ys], color=C['ref'], marker='s',
                 ms=3.4, lw=1.2, elinewidth=0.9, capsize=2.0)
    text = (f"test (50% prior): AUROC {float(row['auroc']):.3f} · "
            f"Brier {cal['brier']:.3f} · ECE {cal['ece']:.3f}")
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.set_xlabel('predicted P(desync)')
    ax2.set_ylabel('observed desync fraction')
    ax2.set_title('Reliability of predicted P(desync) on test subjects',
                  loc='left', pad=4)
    ax2.text(0.97, 0.03, text, transform=ax2.transAxes,
             fontsize=6.4, color=C['muted'], ha='right', va='bottom')

    fig.suptitle('Left–right model: held-out evaluation (logistic head)', y=1.02,
                 fontsize=11.5, fontweight='bold')
    common.save(fig, out_path)


def application_figure(audit_dir, out_path):
    """Figure 9: before/after P(desync) for the insole-only datasets."""
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.7))
    sc = None
    ticks_p = [1e-6, 1e-4, 1e-3, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999,
               1 - 1e-6]
    tick_pos = logit10(ticks_p)
    tick_lab = ['1e-6', '1e-4', '0.001', '0.01', '0.1', '0.5', '0.9',
                '0.99', '0.999', '1']
    for ax, ds in zip(axes, ('imbalansense', 'gaitvibe', 'wipperman')):
        doc = json.loads((audit_dir / ds / f'{ds}_alignment.json').read_text())
        before, after, corr = [], [], []
        for entry in doc['takes'].values():
            p = entry.get('p_desync') or {}
            b = common.finite((p.get('before') or {}).get('logit'))
            a = common.finite((p.get('after') or {}).get('logit'))
            if b is None or a is None:
                continue
            before.append(b)
            after.append(a)
            c = common.finite(entry.get('correction_ms'))
            corr.append(abs(c) if c is not None else 0.0)
        before = np.asarray(before)
        after = np.asarray(after)
        corr = np.asarray(corr)
        sc = ax.scatter(logit10(before), logit10(after), c=np.clip(corr, 0, 1000),
                        cmap=CORR_CMAP, s=9, alpha=0.65, linewidths=0,
                        vmin=0, vmax=1000, rasterized=True)
        ax.plot([-7, 6.6], [-7, 6.6], **GUIDE)
        ax.axvline(0, **THRESH, zorder=1.5)
        ax.axhline(0, **THRESH, zorder=1.5)
        ax.set_xlim(-7, 6.6)
        ax.set_ylim(-7, 6.6)
        ax.set_xticks(tick_pos)
        ax.set_yticks(tick_pos)
        ax.set_xticklabels(tick_lab, rotation=45, ha='right')
        ax.set_yticklabels(tick_lab)
        ax.set_xlabel('P(desync) before')
        ax.set_ylabel('P(desync) after')
        flag_b = float(np.mean(before >= 0.5))
        flag_a = float(np.mean(after >= 0.5))
        ax.text(0.03, 0.97,
                f'n={len(before)}\nflagged {flag_b:.1%}→{flag_a:.1%}\n'
                f'median {common.fmt_p(float(np.median(before)))}→'
                f'{common.fmt_p(float(np.median(after)))}',
                transform=ax.transAxes, va='top', fontsize=6.7,
                bbox=dict(boxstyle='round,pad=0.22', fc='white', ec='#ded7ca',
                          alpha=0.92, linewidth=0.6))
        ax.set_title(LR_NAMES[ds], loc='left', pad=4)
        ax.tick_params(length=2.5)
        for spine in ax.spines.values():
            spine.set_linewidth(0.7)
            spine.set_color('#B9AFA0')
    if sc is not None:
        fig.subplots_adjust(left=0.06, right=0.87, top=0.84, bottom=0.20, wspace=0.28)
        cax = fig.add_axes([0.895, 0.20, 0.013, 0.64])
        cb = fig.colorbar(sc, cax=cax)
        cb.set_label('|correction| (ms), capped at 1000', fontsize=7)
        cb.ax.tick_params(labelsize=6.5)
    fig.suptitle('Left–right application: before–after P(desync), logistic head',
                 y=1.02, fontsize=11.5, fontweight='bold')
    common.save(fig, out_path)


def correction_histogram(audit_dir, out_path):
    """Figure 10: left-right correction magnitude histograms."""
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.5))
    limit = 1400
    bins = np.arange(-limit, limit + 1, 25)
    hist_max = 0
    for ax, ds in zip(axes, ('imbalansense', 'gaitvibe', 'wipperman')):
        doc = json.loads((audit_dir / ds / f'{ds}_alignment.json').read_text())
        vals = np.array([float(e['correction_ms']) for e in doc['takes'].values()
                         if common.finite(e.get('correction_ms')) is not None])
        counts, edges, patches = ax.hist(vals, bins=bins, alpha=0.82,
                                        edgecolor='white', linewidth=0.35)
        hist_max = max(hist_max, float(counts.max()) if counts.size else 0.0)
        centers = 0.5 * (edges[:-1] + edges[1:])
        for patch, center in zip(patches, centers):
            patch.set_facecolor(CORR_CMAP(np.clip(abs(center), 0, 1000) / 1000))
        for x in (-100, 100):
            ax.axvline(x, **GUIDE)
        for x in (-30, 30):
            ax.axvline(x, **THRESH)
        ax.axvline(0, **ZERO)
        ax.set_yscale('log')
        ax.set_xlim(-limit - 20, limit + 20)
        ax.set_xlabel('correction (ms)')
        ax.set_ylabel('recordings (log scale)')
        n = len(vals)
        if n:
            median_text = common.fmt_signed(float(np.median(vals))) + ' ms'
            share30 = float(np.mean(np.abs(vals) >= 30))
            share100 = float(np.mean(np.abs(vals) >= 100))
        else:
            median_text, share30, share100 = '—', float('nan'), float('nan')
        beyond = int(np.sum(np.abs(vals) > limit))
        ax.text(0.03, 0.97,
                f'n={n}\nmedian {median_text}\n'
                f'|c|≥30: {share30:.1%}\n|c|≥100: {share100:.1%}\n'
                f'beyond ±{limit}: {beyond}',
                transform=ax.transAxes, va='top', fontsize=6.8,
                bbox=dict(boxstyle='round,pad=0.22', fc='white', ec='#ded7ca',
                          alpha=0.92, linewidth=0.6))
        ax.set_title(LR_NAMES[ds], loc='left', pad=4)
        ax.tick_params(length=2.5)
        for spine in ax.spines.values():
            spine.set_linewidth(0.7)
            spine.set_color('#B9AFA0')
    for ax in axes:
        ax.set_ylim(0.7, max(1.0, hist_max * 1.7))
    fig.suptitle('Left–right correction distribution', y=1.02,
                 fontsize=11.5, fontweight='bold')
    fig.tight_layout()
    common.save(fig, out_path)


def take_score_figure(audit_dir, out_path):
    """Figure 11: ImbalanSense representative take and score curve."""
    ds = 'imbalansense'
    take = 'user21-heavy2-vr'
    doc = json.loads((audit_dir / ds / f'{ds}_alignment.json').read_text())
    entry = doc['takes'][take]
    correction = float(entry['correction_ms'])
    p_before = float(entry['p_desync']['before']['logit'])
    p_after = float(entry['p_desync']['after']['logit'])
    data = common.first_plot(audit_dir / ds / take.split('-')[0] / f'{take}.html')

    lx, ly = _xy(_trace(data, 'left'))
    rx, ry = _xy(_trace(data, 'right'))
    mx, my = _xy(_trace(data, 'right (moved)'))
    score = _trace(data, 'diagnostic mean')

    # window around a sharp left-force onset
    grad = np.gradient(ly, lx)
    idx = int(np.nanargmax(grad[np.where(lx > 1.0)[0]]))
    idx = int(np.where(lx > 1.0)[0][idx])
    t0 = float(lx[idx])
    win = (max(0.0, t0 - 3.0), t0 + 3.0)

    fig = plt.figure(figsize=(12.6, 4.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.1, 1.0], hspace=0.24, wspace=0.28)
    ax_b = fig.add_subplot(gs[0, 0])
    ax_a = fig.add_subplot(gs[1, 0], sharex=ax_b, sharey=ax_b)
    ax_s = fig.add_subplot(gs[:, 1])

    for ax, xr, yr, title in (
            (ax_b, rx, ry, 'Before correction'),
            (ax_a, mx, my, 'After correction')):
        ax.plot(lx, ly, color=C['ref'], lw=1.1, label='Left')
        ax.plot(xr, yr, color=C['lr'], lw=1.1, label='Right')
        ax.set_xlim(*win)
        ax.set_ylim(0, max(float(np.nanmax(ly)), float(np.nanmax(ry))) * 1.08)
        ax.set_title(title, loc='left', pad=2)
        ax.set_ylabel('total force (N)')
        ax.tick_params(length=2.5)
    ax_a.set_xlabel('time (s)')
    ax_b.tick_params(labelbottom=False)
    ax_b.legend(loc='upper right', frameon=False, ncol=2, fontsize=7)
    ax_b.text(0.02, 0.93, f'correction {common.fmt_signed(correction)} ms',
              transform=ax_b.transAxes, fontsize=7, color=C['muted'], va='top')

    sx, sy = _xy(score)
    ax_s.plot(sx, sy, color=C['ref'], lw=1.3)
    ax_s.axvline(correction, **GUIDE)
    ax_s.plot(correction, float(np.interp(correction, sx, sy)),
              marker='o', ms=4.5, mfc='white', mec=C['ref'], mew=1.0)
    ax_s.set_xlim(-2200, 2200)
    ax_s.set_xticks(np.arange(-2000, 2001, 500))
    ax_s.set_xlabel('shift (ms)')
    ax_s.set_ylabel('score')
    ax_s.set_title('Score vs shift', loc='left', pad=3)
    ax_s.text(0.03, 0.03,
              f'selected {common.fmt_signed(correction)} ms\n'
              f'P(desync) {common.fmt_p(p_before)} → {common.fmt_p(p_after)}',
              transform=ax_s.transAxes, va='bottom', fontsize=7,
              color=C['muted'])

    fig.suptitle(f'ImbalanSense {take} · left–right correction',
                 y=1.02, fontsize=11.5, fontweight='bold')
    common.save(fig, out_path)


def multipeak_figure(audit_dir, out_path):
    """Figure 12: GaitVibe toe-walk take with a multi-peak score curve."""
    ds = 'gaitvibe'
    take = 'P4/toe_walk'
    doc = json.loads((audit_dir / ds / f'{ds}_alignment.json').read_text())
    entry = doc['takes'][take]
    p = entry['p_desync']
    subject, activity = take.split('/')
    data = common.first_plot(audit_dir / ds / subject / f'{activity}.html')
    sx, sy = _xy(_trace(data, 'diagnostic mean'))

    idx = np.where((sy[1:-1] >= sy[:-2]) & (sy[1:-1] >= sy[2:]))[0] + 1
    peaks = idx[sy[idx] > 0.20]
    main = peaks[np.argmax(sy[peaks])]

    correction = float(entry['correction_ms'])
    lx, ly = _xy(_trace(data, 'left'))
    rx, ry = _xy(_trace(data, 'right'))
    mx, my = _xy(_trace(data, 'right (moved)'))

    # a window around a sharp left-force onset, as in the single-take figure
    grad = np.gradient(ly, lx)
    onset = np.where(lx > 1.0)[0]
    idx = int(onset[np.nanargmax(grad[onset])])
    t0 = float(lx[idx])
    win = (max(0.0, t0 - 3.0), t0 + 3.0)

    fig = plt.figure(figsize=(12.6, 4.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.1, 1.0], hspace=0.24,
                          wspace=0.28)
    ax_b = fig.add_subplot(gs[0, 0])
    ax_a = fig.add_subplot(gs[1, 0], sharex=ax_b, sharey=ax_b)
    ax_s = fig.add_subplot(gs[:, 1])

    ax_s.axhline(0, **ZERO, zorder=1)
    ax_s.axvline(sx[main], **THRESH, zorder=1)
    ax_s.plot(sx, sy, color=C['ref'], lw=1.3, zorder=3)
    ax_s.plot(sx[main], sy[main], 'o', ms=8, mfc='white', mec=C['ref'],
              mew=1.6, zorder=5)
    ax_s.annotate(f'selected {common.fmt_signed(sx[main])} ms',
                  (sx[main], sy[main]), xytext=(10, 8),
                  textcoords='offset points', fontsize=8, color=C['ink'])
    ax_s.set_xlim(-2200, 2200)
    ax_s.set_ylim(min(-0.05, float(sy.min()) - 0.05), float(sy.max()) + 0.12)
    ax_s.set_xticks(np.arange(-2000, 2001, 500))
    ax_s.set_xlabel('shift (ms)')
    ax_s.set_ylabel('score')
    ax_s.set_title('Score vs shift', loc='left', pad=4)
    ax_s.text(0.015, 0.96,
              f"P(desync) {common.fmt_p(p['before']['logit'])} → "
              f"{common.fmt_p(p['after']['logit'])}",
              transform=ax_s.transAxes, va='top', fontsize=7.4,
              color=C['muted'],
              bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='#ded7ca',
                        alpha=0.92, linewidth=0.6))

    ymax = max(float(np.nanmax(ly)), float(np.nanmax(ry)),
               float(np.nanmax(my))) * 1.08
    for ax, xr, yr, title in (
            (ax_b, rx, ry, 'Before correction'),
            (ax_a, mx, my, 'After correction')):
        ax.plot(lx, ly, color=C['ref'], lw=1.1, label='Left')
        ax.plot(xr, yr, color=C['lr'], lw=1.1, label='Right')
        ax.set_xlim(*win)
        ax.set_ylim(0, ymax)
        ax.set_title(title, loc='left', pad=2)
        ax.set_ylabel('total force (N)')
        ax.tick_params(length=2.5)
    ax_a.set_xlabel('time (s)')
    ax_b.tick_params(labelbottom=False)
    ax_b.legend(loc='upper right', frameon=False, ncol=2, fontsize=7)
    ax_b.text(0.02, 0.93, f'correction {common.fmt_signed(correction)} ms',
              transform=ax_b.transAxes, fontsize=7, color=C['muted'],
              va='top')

    fig.suptitle(f'GaitVibe {take} · multi-peak score and force alignment',
                 y=1.02, fontsize=11.5, fontweight='bold')
    common.save(fig, out_path)


def render(audit_dir, assets_dir):
    """Render Figures 7-12 (L/R model, application and representative takes)."""
    training_figure(audit_dir, assets_dir / 'fig7_training.png')
    heldout_figure(audit_dir, assets_dir / 'fig8_heldout.png')
    application_figure(audit_dir, assets_dir / 'fig9_application.png')
    correction_histogram(audit_dir, assets_dir / 'fig10_hist.png')
    take_score_figure(audit_dir, assets_dir / 'fig11_take_score.png')
    multipeak_figure(audit_dir, assets_dir / 'fig12_multipeak.png')