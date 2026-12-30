"""Part 1 aggregate figures from the per-dataset alignment files.

Definitions used by :func:`extract`:

* A take is skipped when it is listed in ``summary_cohort.excluded_takes``.
* A pair or validation metric is skipped when any dot-separated component of its
  key is present in the take's ``withheld`` mapping.
* A segment contributes its offset and rate when both are finite; its drift is
  ``|rate_ppm| * duration_s * 1e-3`` ms over the segment's frame span at the
  pair's frame rate.
* A breakpoint contributes its finite step (ms), location status, time and
  frame.  Before/after NCC and RMS pairs are the ``released`` and ``corrected``
  values of the take's reporting entry.
"""

import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D

from . import common
from .common import C, GUIDE, ZERO

DATASETS = [
    dict(key='humaps', name='HUMAPS-4D', file='humaps/humaps_alignment.json',
         fit=('L_Foot.pair', 'R_Foot.pair'), box='pairs',
         val=[('Newton.com', 'COM'), ('Newton.hips', 'hips')],
         newton=('Newton.com', 'COM')),
    dict(key='prism', name='PRISM', file='prism/prism_alignment.json',
         fit=('L_Foot.pair', 'R_Foot.pair'), box='pairs',
         val=[('Newton.com', 'COM'), ('Newton.omc_pelvis', 'OMC pelvis')],
         newton=('Newton.com', 'COM')),
    dict(key='step2motion', name='Step2Motion', file='step2motion/step2motion_alignment.json',
         fit=('L_Foot.pair', 'R_Foot.pair'), box='pairs',
         val=[('Newton.hips', 'hips')],
         newton=('Newton.hips', 'hips')),
    dict(key='wgpd', name='WearGait-PD', file='wgpd/wgpd_alignment.json',
         fit=('L_Foot.pair', 'R_Foot.pair'), box='feet',
         val=[('checks.lowerback.pair', 'lower back'),
              ('checks.walkway_L.pair', 'L walkway'),
              ('checks.walkway_R.pair', 'R walkway')],
         newton=('checks.lowerback.pair', 'lower back')),
    dict(key='whip', name='WHIP', file='whip/whip_alignment.json',
         fit=('L_Foot.pair', 'R_Foot.pair'), box='pairs',
         val=[('Newton.hips', 'hips')],
         newton=('Newton.hips', 'hips')),
    dict(key='castellaz', name='Castellaz ADL', file='castellaz/castellaz_alignment.json',
         fit=('L_Foot.pair', 'R_Foot.pair'), box='pairs',
         val=[('Newton.com', 'COM'),
              ('Newton_ForceShoe.forceshoe', 'force shoe'),
              ('InsoleForceShoe.L_Foot', 'L force shoe'),
              ('InsoleForceShoe.R_Foot', 'R force shoe')],
         newton=('Newton.com', 'COM')),
    dict(key='hgom', name='HGOM', file='hgom/hgom_alignment.json',
         fit=('feet.L_Foot.pair', 'feet.R_Foot.pair'), box='pairs',
         val=[('Newton.pair', 'pelvis')],
         newton=('Newton.pair', 'pelvis')),
    dict(key='kedl', name='KEDL', file='kedl/kedl_alignment.json',
         fit=('fits.L_Foot.pair', 'fits.R_Foot.pair'), box='feet',
         val=[('validations.newton.com', 'COM'),
              ('validations.newton.pelvis', 'pelvis'),
              ('validations.treadmill.L_Foot.treadmill', 'L treadmill'),
              ('validations.treadmill.R_Foot.treadmill', 'R treadmill')],
         newton=('validations.newton.com', 'COM')),
    dict(key='underpressure', name='UnderPressure', file='underpressure/underpressure_alignment.json',
         fit=('feet.L_Foot.pair', 'feet.R_Foot.pair'), box='feet',
         val=[('Newton.com', 'COM'), ('Newton.pelvis', 'pelvis')],
         newton=('Newton.com', 'COM')),
]

INPUTS = tuple(spec['file'] for spec in DATASETS)

PANEL_FIG = (3.2, 2.95)
PANEL_MARGINS = dict(left=0.17, right=0.83, bottom=0.27, top=0.84)
PANEL_STATS_SIZE = 5.8


def is_withheld(key, withheld):
    if not withheld:
        return False
    return any(part in withheld for part in str(key).split('.'))


def extract(spec, audit_dir):
    doc = json.loads((audit_dir / spec['file']).read_text())
    excluded = set(((doc.get('summary_cohort') or {}).get('excluded_takes') or {}).keys())
    out = {
        'ncc_l': [], 'ncc_r': [], 'rms_l': [], 'rms_r': [],
        'val': {name: [] for _, name in spec['val']},
        'segments': [], 'breakpoints': [],
    }
    for take, entry in doc['takes'].items():
        if take in excluded:
            continue
        rep = entry.get('reporting') or {}
        withheld = entry.get('withheld') or {}
        for side, key in zip(('l', 'r'), spec['fit']):
            if is_withheld(key, withheld):
                continue
            metric = rep.get(key) or {}
            ncc = metric.get('ncc') or {}
            b, a = common.finite(ncc.get('released')), common.finite(ncc.get('corrected'))
            if b is not None and a is not None:
                out[f'ncc_{side}'].append((b, a, take))
            rms = metric.get('rms') or {}
            b, a = common.finite(rms.get('released')), common.finite(rms.get('corrected'))
            if b is not None and a is not None:
                out[f'rms_{side}'].append((b, a, take))
        for key, label in spec['val']:
            if is_withheld(key, withheld):
                continue
            metric = rep.get(key) or {}
            ncc = metric.get('ncc') or {}
            b, a = common.finite(ncc.get('released')), common.finite(ncc.get('corrected'))
            if b is not None and a is not None:
                out['val'][label].append((b, a, take))
        box = entry.get(spec['box']) or {}
        for side, foot in (('l', 'L_Foot'), ('r', 'R_Foot')):
            if is_withheld(foot, withheld):
                continue
            pair = box.get(foot) or {}
            if not pair:
                continue
            fps = float(pair.get('fps') or entry.get('fps') or 100.0)
            pair_ncc = common.finite((pair.get('ncc') or {}).get('corrected'))
            pair_segments = pair.get('segments') or []
            for seg in pair_segments:
                offset = common.finite(seg.get('offset_ms'))
                rate = common.finite(seg.get('rate_ppm'))
                if offset is None or rate is None:
                    continue
                start, end = seg.get('start_frame'), seg.get('end_frame')
                duration = ((end - start) / fps
                            if start is not None and end is not None else None)
                drift = abs(rate) * duration * 1e-3 if duration is not None else None
                out['segments'].append(dict(take=take, side=side, offset=offset,
                                            rate=rate, drift=drift, duration=duration,
                                            ncc_after=pair_ncc,
                                            segmented=len(pair_segments) > 1))
            dm = (entry.get('decision_metrics') or {}).get(foot) or {}
            reaccepted_times = [
                float(c['candidate_time_s'])
                for c in (dm.get('selection_comparisons') or [])
                if c.get('stage') == 'reaccept' and common.finite(c.get('candidate_time_s')) is not None
            ]
            for bp in pair.get('breakpoints') or []:
                step = common.finite(bp.get('step_ms'))
                if step is None:
                    continue
                location = bp.get('location')
                if isinstance(location, dict):
                    location = location.get('status')
                t_s = bp.get('time_s')
                reaccepted = (t_s is not None and any(
                    abs(float(t_s) - ct) <= 0.5 / fps for ct in reaccepted_times))
                out['breakpoints'].append(dict(take=take, side=side, step=step,
                                               location=location,
                                               time_s=t_s,
                                               frame=bp.get('frame'),
                                               reaccepted=reaccepted))
    return out


def panel_stats(fig, lines):
    fig.text(0.5, 0.02, '\n'.join(lines), ha='center', va='bottom',
             fontsize=PANEL_STATS_SIZE, color=C['ink'])


def panel_offset(data, out_path, xlim, ylim):
    fig, ax = plt.subplots(figsize=PANEL_FIG)
    segs = data['segments']
    size, alpha = common.marker_style(len(segs))
    for side, marker in (('l', 'o'), ('r', 's')):
        pts = [s for s in segs if s['side'] == side]
        if not pts:
            continue
        raw = [p.get('ncc_after') for p in pts]
        ncc = np.array([x if x is not None else np.nan for x in raw], float)
        valid = np.isfinite(ncc)
        if valid.any():
            ax.scatter([p['offset'] for p, ok in zip(pts, valid) if ok],
                       [p['rate'] for p, ok in zip(pts, valid) if ok],
                       s=size, marker=marker, c=np.clip(ncc[valid], 0, 1),
                       cmap='viridis_r', vmin=0, vmax=1, alpha=alpha,
                       linewidths=0, rasterized=True, zorder=3)
        if (~valid).any():
            ax.scatter([p['offset'] for p, ok in zip(pts, valid) if not ok],
                       [p['rate'] for p, ok in zip(pts, valid) if not ok],
                       s=size, marker=marker, color='#999999', alpha=alpha,
                       linewidths=0, rasterized=True, zorder=3)
        rings = [p for p in pts if p.get('segmented')]
        if rings:
            ax.scatter([p['offset'] for p in rings], [p['rate'] for p in rings],
                       s=size, marker=marker, facecolors='none',
                       edgecolors='black', linewidths=0.7, alpha=0.9,
                       rasterized=True, zorder=4)
    ax.set_xscale('symlog', linthresh=10.0)
    ax.set_yscale('symlog', linthresh=10.0)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axhline(0, **ZERO, zorder=1)
    ax.axvline(0, **ZERO, zorder=1)
    offsets = [abs(p['offset']) for p in segs]
    rates = [abs(p['rate']) for p in segs]
    drifts = [p['drift'] for p in segs if p['drift'] is not None]
    med_off = np.median(offsets) if offsets else float('nan')
    med_rate = np.median(rates) if rates else float('nan')
    med_drift = np.median(drifts) if drifts else float('nan')
    ax.set_xlabel('offset (ms, symlog)')
    ax.set_ylabel('rate (ppm, symlog)')
    common.style_panel(ax, '')
    fig.subplots_adjust(**PANEL_MARGINS)
    panel_stats(fig, [f'n={len(segs)}   |offset| {med_off:,.0f} ms',
                      f'|rate| {med_rate:,.0f} ppm   drift {med_drift:,.1f} ms'])
    common.save(fig, out_path, tight=False)


def panel_pair(data, rms_axis_max, out_path):
    ncc_all = [p for side in ('l', 'r') for p in data[f'ncc_{side}']]
    rms_all = [p for side in ('l', 'r') for p in data[f'rms_{side}']]
    # Charcoal NCC points stay distinct from the viridis-scaled panels beside them.
    ncc_color = '#4D4D4D'
    fig, ax = plt.subplots(figsize=PANEL_FIG)
    fig.subplots_adjust(**PANEL_MARGINS)
    if ncc_all:
        arr = np.asarray([p[:2] for p in ncc_all], float)
        size, alpha = common.marker_style(len(ncc_all))
        ax.scatter(arr[:, 0], arr[:, 1], s=size, marker='o',
                   color=ncc_color, alpha=alpha, linewidths=0,
                   rasterized=True, zorder=3)
    if rms_all:
        arr = np.asarray([p[:2] for p in rms_all], float) / rms_axis_max
        size, alpha = common.marker_style(len(rms_all))
        ax.scatter(arr[:, 0], arr[:, 1], s=size, marker='o',
                   color=C['rms'], alpha=alpha, linewidths=0,
                   rasterized=True, zorder=3)
    ax.plot([-0.2, 1.02], [-0.2, 1.02], **GUIDE, zorder=0)
    ax.set_xlim(-0.2, 1.02)
    ax.set_ylim(-0.2, 1.02)
    ax.set_xticks(np.arange(-0.2, 1.01, 0.2))
    ax.set_yticks(np.arange(-0.2, 1.01, 0.2))
    ax.axhline(0, **ZERO, zorder=1)
    ax.axvline(0, **ZERO, zorder=1)
    ax.set_xlabel('NCC before correction', color=ncc_color)
    ax.set_ylabel('NCC after correction', color=ncc_color)
    secx = ax.secondary_xaxis('top', functions=(
        lambda v: v * rms_axis_max, lambda v: v / rms_axis_max))
    secy = ax.secondary_yaxis('right', functions=(
        lambda v: v * rms_axis_max, lambda v: v / rms_axis_max))
    secx.set_xlabel('RMS before correction', labelpad=4, color=C['rms'])
    secy.set_ylabel('RMS after correction', labelpad=4, color=C['rms'])
    ticks = np.arange(0, rms_axis_max + 0.1, 5.0)
    secx.set_xticks(ticks)
    secy.set_yticks(ticks)
    ax.tick_params(axis='both', colors=ncc_color)
    for axis in (secx, secy):
        axis.tick_params(labelsize=6.6, length=2.5, width=0.6,
                         colors=C['rms'])
        axis.spines['top' if axis is secx else 'right'].set_linewidth(0.7)
        axis.spines['top' if axis is secx else 'right'].set_color('#B9AFA0')
    common.style_panel(ax, '')
    panel_stats(fig, [f'NCC  {common.compact_stats(ncc_all, 3)}',
                      f'RMS  {common.compact_stats(rms_all, 2, True)}'])
    common.save(fig, out_path, tight=False)


def panel_newton(spec, data, out_path):
    label = spec['newton'][1]
    pairs = data['val'].get(label) or []
    fig, ax = plt.subplots(figsize=PANEL_FIG)
    fig.subplots_adjust(**PANEL_MARGINS)
    fit_after = {}
    for side in ('l', 'r'):
        for _, after, take in data[f'ncc_{side}']:
            fit_after.setdefault(take, []).append(after)
    fit_after = {t: float(np.mean(v)) for t, v in fit_after.items()}
    if pairs:
        size, alpha = common.marker_style(len(pairs))
        xs = [p[0] for p in pairs]
        ys = [p[1] for p in pairs]
        cols = np.array([fit_after.get(p[2], np.nan) for p in pairs], float)
        valid = np.isfinite(cols)
        if valid.any():
            ax.scatter([x for x, ok in zip(xs, valid) if ok],
                       [y for y, ok in zip(ys, valid) if ok],
                       s=size, marker='o', c=np.clip(cols[valid], 0, 1),
                       cmap='viridis_r', vmin=0, vmax=1, alpha=alpha,
                       linewidths=0, rasterized=True, zorder=3)
        if (~valid).any():
            ax.scatter([x for x, ok in zip(xs, valid) if not ok],
                       [y for y, ok in zip(ys, valid) if not ok],
                       s=size, marker='o', color='#999999', alpha=alpha,
                       linewidths=0, rasterized=True, zorder=3)
    ax.plot([-0.7, 1.02], [-0.7, 1.02], **GUIDE, zorder=0)
    ax.set_xlim(-0.7, 1.02)
    ax.set_ylim(-0.7, 1.02)
    ax.set_xticks(np.arange(-0.6, 1.01, 0.2))
    ax.set_yticks(np.arange(-0.6, 1.01, 0.2))
    ax.axhline(0, **ZERO, zorder=1)
    ax.axvline(0, **ZERO, zorder=1)
    ax.set_xlabel('NCC before correction')
    ax.set_ylabel('NCC after correction')
    common.style_panel(ax, '')
    if pairs:
        arr = np.asarray([p[:2] for p in pairs], float)
        med = np.median(arr, axis=0)
        improved = int(np.sum(arr[:, 1] > arr[:, 0]))
        lines = [f'{label}   n={len(arr)}',
                 f'median {med[0]:.3f}→{med[1]:.3f}   improved {improved}/{len(arr)}']
    else:
        lines = [f'{label}   n=0']
    panel_stats(fig, lines)
    common.save(fig, out_path, tight=False)


def _short_stats(pairs, ndigits=3):
    arr = np.asarray([p[:2] for p in pairs], float)
    if len(arr) == 0:
        return 'n=0'
    med = np.median(arr, axis=0)
    improved = int(np.sum(arr[:, 1] > arr[:, 0]))
    return (f'n={len(arr)}  {med[0]:.{ndigits}f}→{med[1]:.{ndigits}f}  '
            f'{improved}/{len(arr)}')


def force_validation(data_by_ds, out_path):
    picks = {
        'wgpd': ['L walkway', 'R walkway'],
        'castellaz': ['L force shoe', 'R force shoe'],
        'kedl': ['L treadmill', 'R treadmill'],
    }
    by_key = {spec['key']: (spec, data) for spec, data in data_by_ds}
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.4))
    for ax, key in zip(axes, ('wgpd', 'castellaz', 'kedl')):
        spec, data = by_key[key]
        fit_after = {}
        for side in ('l', 'r'):
            fit_after[side] = {take: after for _, after, take in data[f'ncc_{side}']}
        xs, ys, cols, pairs_all = [], [], [], []
        for label in picks[key]:
            side = 'l' if label.startswith('L') else 'r'
            pairs = data['val'].get(label) or []
            for before, after, take in pairs:
                xs.append(before)
                ys.append(after)
                cols.append(fit_after[side].get(take, np.nan))
                pairs_all.append((before, after))
        cols = np.array(cols, float)
        valid = np.isfinite(cols)
        size, alpha = common.marker_style(len(pairs_all))
        if valid.any():
            ax.scatter([x for x, ok in zip(xs, valid) if ok],
                       [y for y, ok in zip(ys, valid) if ok],
                       s=size, marker='o', c=np.clip(cols[valid], 0, 1),
                       cmap='viridis_r', vmin=0, vmax=1, alpha=alpha,
                       linewidths=0, rasterized=True, zorder=3)
        if (~valid).any():
            ax.scatter([x for x, ok in zip(xs, valid) if not ok],
                       [y for y, ok in zip(ys, valid) if not ok],
                       s=size, marker='o', color='#999999', alpha=alpha,
                       linewidths=0, rasterized=True, zorder=3)
        ax.plot([-0.05, 1], [-0.05, 1], **GUIDE, zorder=0)
        ax.set_xlim(-0.05, 1.01)
        ax.set_ylim(-0.05, 1.01)
        ax.set_xticks(np.arange(0, 1.01, 0.2))
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.set_xlabel('NCC before correction')
        ax.set_ylabel('NCC after correction')
        common.style_panel(ax, spec['name'])
        common.add_stats(ax, f'force  {_short_stats(pairs_all, 3)}', fontsize=6.0)
    fig.suptitle('Force-device validation', y=1.02,
                 fontsize=11.5, fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    common.save(fig, out_path)


def breakpoint_strip(data_by_ds, out_path):
    rows = []
    for spec, data in data_by_ds:
        bps = data['breakpoints']
        if bps:
            rows.append((spec['name'], bps))
    fig, ax = plt.subplots(figsize=(12.6, 4.0))
    if not rows:
        ax.text(0.5, 0.5, 'No breakpoints', ha='center', va='center',
                transform=ax.transAxes, color=C['muted'])
        ax.set_axis_off()
        common.save(fig, out_path)
        return
    dy = 0.16
    left_color, right_color = C['left'], C['right']
    pairs = []
    for name, bps in rows:
        by_take = {}
        for b in bps:
            by_take.setdefault(b['take'], {})[b['side']] = b
        for feet in by_take.values():
            if 'l' in feet and 'r' in feet:
                pairs.append(abs(feet['r']['time_s'] - feet['l']['time_s']))
    cmap = LinearSegmentedColormap.from_list(
        'dt', ['#1F2D36', '#C9D2D6'])
    norm = Normalize(0, max(pairs) if pairs else 1.0)
    for y, (name, bps) in enumerate(rows):
        by_take = {}
        for b in bps:
            by_take.setdefault(b['take'], {})[b['side']] = b
        for feet in by_take.values():
            if 'l' in feet and 'r' in feet:
                dt = abs(feet['r']['time_s'] - feet['l']['time_s'])
                ax.plot([abs(feet['l']['step']), abs(feet['r']['step'])],
                        [y + dy, y - dy],
                        color=cmap(norm(dt)), lw=1.3, zorder=2,
                        solid_capstyle='round')
        for side, color, offset in (('l', left_color, dy), ('r', right_color, -dy)):
            pts = [b for b in bps if b['side'] == side]
            ax.scatter([abs(b['step']) for b in pts], [y + offset] * len(pts),
                       s=26, marker='o', linewidths=0, color=color,
                       alpha=0.85, zorder=3)
    ax.axvline(0, **ZERO)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f'{name}  ({len(bps)})' for name, bps in rows])
    ax.set_xlabel('|breakpoint step| (ms)')
    ax.set_xlim(0, max(abs(b['step']) for _, bps in rows for b in bps) * 1.06)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.grid(axis='y', visible=False)
    handles = [
        Line2D([], [], marker='o', linestyle='', color=left_color, markersize=5, label='Left foot'),
        Line2D([], [], marker='o', linestyle='', color=right_color, markersize=5, label='Right foot'),
    ]
    ax.legend(handles=handles, loc='lower right', frameon=False, ncol=2, fontsize=7)
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label('|Δt| between feet (s)', fontsize=7.5)
    cb.ax.tick_params(labelsize=6.5)
    fig.suptitle('Breakpoint steps by dataset', y=1.02,
                 fontsize=11.5, fontweight='bold')
    fig.tight_layout()
    common.save(fig, out_path)


def render(audit_dir, assets_dir):
    """Render Figures 1-3 (per-dataset panels, force validation, breakpoints)."""
    data_by_ds = []
    for spec in DATASETS:
        print('reading', spec['name'], flush=True)
        data_by_ds.append((spec, extract(spec, audit_dir)))

    rms_values = [v for _, data in data_by_ds for side in ('l', 'r')
                  for p in data[f'rms_{side}'] for v in p[:2]]
    rms_max = float(np.ceil(max(rms_values) / 5.0) * 5.0) if rms_values else 5.0

    all_segs = [s for _, data in data_by_ds for s in data['segments']]
    if all_segs:
        xlo = np.floor(min(s['offset'] for s in all_segs) / 100) * 100 - 100
        xhi = np.ceil(max(s['offset'] for s in all_segs) / 100) * 100 + 100
        ylo = np.floor(min(s['rate'] for s in all_segs) / 1000) * 1000 - 1000
        yhi = np.ceil(max(s['rate'] for s in all_segs) / 1000) * 1000 + 1000
        xspan = max(abs(xlo), abs(xhi)) * 1.75
        offset_xlim = (float(-xspan), float(xspan))
        offset_ylim = (float(ylo), float(yhi))
    else:
        offset_xlim = (-100.0, 100.0)
        offset_ylim = (-1000.0, 1000.0)

    for spec, data in data_by_ds:
        panel_offset(data, assets_dir / f"panel_offset_{spec['key']}.png",
                     offset_xlim, offset_ylim)
        panel_pair(data, rms_max, assets_dir / f"panel_pair_{spec['key']}.png")
        panel_newton(spec, data, assets_dir / f"panel_newton_{spec['key']}.png")

    force_validation(data_by_ds, assets_dir / 'fig_force_validation.png')
    breakpoint_strip(data_by_ds, assets_dir / 'fig3_breakpoints.png')