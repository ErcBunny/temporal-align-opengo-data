"""Generate publication-grade vector PDF figures for the Scientific Data manuscript.

Reads directly from ``audit_ws/`` and writes 18 vector PDFs to
``<ms_dir>/figures/`` sized to ``\\textwidth`` (6.30 in) with crisp vector
typography, integrated colorbars, and zero overlapping labels.

Usage
-----
    python src/report_plot/ms_figures.py [--audit-dir DIR] [--out DIR]
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.font_manager import FontProperties
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.transforms import Bbox

LM_DIR = Path('/usr/share/texmf/fonts/opentype/public/lm')
LM_SC_FONT = str(LM_DIR / 'lmromancaps10-regular.otf')
LM_TT_FONT = str(LM_DIR / 'lmmono10-regular.otf')

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from report_plot import common, lr, reference, takes

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_AUDIT = REPO_ROOT / 'audit_ws'
DEFAULT_OUT = REPO_ROOT.parent / 'ms' / 'sci_data' / 'figures'

TEXTWIDTH = 16.0 / 2.54  # A4 (21.0 cm) - 2 * 2.5 cm margins = 16.0 cm (453.54 bp)

FS_TITLE = 7.4
FS_LABEL = 6.8
FS_TICK = 6.0
FS_CBAR = 5.8
FS_LEGEND = 5.2
FS_BADGE = 5.0

PAL = {
    'ink': '#1B1E23',
    'muted': '#5A626A',
    'spine': '#8D959E',
    'grid': '#EAECEF',
    'guide': '#AEB5BC',
    'left': '#1F5A8A',
    'right': '#C25E1A',
    'ncc': '#343D46',
    'rms': '#C25E1A',
    'test': '#6E5782',
    'gap': '#DCE5EC',
}

GUIDE = dict(color=PAL['guide'], lw=0.75, ls=(0, (3.5, 2.5)))
ZERO = dict(color='#CBD1D8', lw=0.65)
THRESH = dict(color=PAL['ink'], lw=0.80, ls=(0, (3.5, 2.5)))
CORR_CMAP = LinearSegmentedColormap.from_list(
    'viridis_corr', plt.cm.viridis(np.linspace(0.0, 0.85, 256)))

# Order matches Table 2 / manuscript narrative
DS_ORDER = [
    'step2motion', 'prism', 'humaps', 'whip',
    'wgpd', 'castellaz', 'kedl', 'hgom', 'underpressure',
]

DS_DISPLAY = {
    'step2motion': 'Step2Motion',
    'prism': 'PRISM',
    'humaps': 'HUMAPS-4D',
    'whip': 'WHIP',
    'wgpd': 'WearGait-PD',
    'castellaz': 'ADL (Castellaz et al.)',
    'kedl': 'KEDL',
    'hgom': 'HGOM',
    'underpressure': 'UnderPressure',
}


def apply_ms_style():
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['STIXGeneral', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'pdf.fonttype': 3,
        'ps.fonttype': 3,
        'font.size': 7.0,
        'axes.titlesize': FS_TITLE,
        'axes.titleweight': 'normal',
        'axes.labelsize': FS_LABEL,
        'xtick.labelsize': FS_TICK,
        'ytick.labelsize': FS_TICK,
        'legend.fontsize': FS_LEGEND,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.edgecolor': PAL['spine'],
        'axes.linewidth': 0.55,
        'axes.axisbelow': True,
        'axes.grid': True,
        'grid.color': PAL['grid'],
        'grid.linewidth': 0.40,
        'xtick.major.size': 2.0,
        'ytick.major.size': 2.0,
        'xtick.major.width': 0.50,
        'ytick.major.width': 0.50,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'savefig.facecolor': 'white',
        'savefig.dpi': 600,
    })


def _save_pdf(fig, path, *, tight=True):
    if tight:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        tb = fig.get_tightbbox(renderer, bbox_extra_artists=fig.get_default_bbox_extra_artists())
        pad = 0.015
        if tb.width > TEXTWIDTH:
            raise ValueError(f'{path.name}: tight width {tb.width:.4f} in exceeds TEXTWIDTH {TEXTWIDTH:.4f} in')
        extra_x = 0.5 * (TEXTWIDTH - tb.width)
        bbox = Bbox.from_extents(
            tb.x0 - extra_x, tb.y0 - pad,
            tb.x1 + extra_x, tb.y1 + pad,
        )
        fig.savefig(path, format='pdf', bbox_inches=bbox)
    else:
        fig.savefig(path, format='pdf')
    plt.close(fig)
    print('wrote', path, flush=True)


def _badge(ax, text, *, loc='tl', fontsize=FS_BADGE):
    coords = {
        'tl': (0.035, 0.960, 'left', 'top'),
        'tr': (0.965, 0.960, 'right', 'top'),
        'bl': (0.035, 0.040, 'left', 'bottom'),
        'br': (0.965, 0.040, 'right', 'bottom'),
    }
    x, y, ha, va = coords[loc]
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va,
            fontsize=fontsize, color=PAL['ink'], linespacing=1.22,
            bbox=dict(boxstyle='round,pad=0.20', facecolor='white',
                      edgecolor='#D5DBE0', alpha=0.92, linewidth=0.45),
            zorder=8)


def _ms_marker(n):
    if n >= 1500:
        return 3.0, 0.28
    if n >= 250:
        return 5.2, 0.36
    if n >= 50:
        return 9.0, 0.48
    return 15.0, 0.65


def _uniform_alpha(n):
    if n >= 1500:
        return 0.30
    if n >= 250:
        return 0.42
    if n >= 50:
        return 0.58
    return 0.78


def _style_ax(ax, title='', pad=3.5):
    if title:
        ax.set_title(title, loc='left', pad=pad, fontweight='normal', color=PAL['ink'])
    for sp in ('bottom', 'left'):
        ax.spines[sp].set_linewidth(0.55)
        ax.spines[sp].set_color(PAL['spine'])


def _font_for_style(style, size):
    if style == 'sc':
        return FontProperties(fname=LM_SC_FONT, size=size)
    if style == 'tt':
        return FontProperties(fname=LM_TT_FONT, size=size)
    return FontProperties(family=['STIXGeneral', 'DejaVu Serif'], size=size)


def _draw_rich_line(fig, renderer, x_px, y_base_px, segments, *,
                    fontsize=7.4, color=PAL['ink']):
    inv = fig.transFigure.inverted()
    cur_x = float(x_px)
    artists = []
    for txt, style in segments:
        if not txt:
            continue
        fp = _font_for_style(style, fontsize)
        xf, yf = inv.transform((cur_x, float(y_base_px)))
        t = fig.text(xf, yf, txt, ha='left', va='baseline',
                     fontproperties=fp, color=color)
        artists.append(t)
        w, _, _ = renderer.get_text_width_height_descent(txt, fp, False)
        cur_x += w
    return artists


def _axes_left_px(renderer, objs):
    xs = []
    for obj in objs:
        if hasattr(obj, 'yaxis'):
            xs.append(obj.get_window_extent(renderer).x0)
            ybb = obj.yaxis.get_tightbbox(renderer)
            if ybb is not None and np.isfinite(ybb.x0):
                xs.append(ybb.x0)
        else:
            bb = obj.get_window_extent(renderer)
            if bb is not None and np.isfinite(bb.x0):
                xs.append(bb.x0)
    return min(xs)


def _place_titles(fig, items):
    """Place plain or rich-font titles aligned to the outer left edge.

    Each item is (objs, title_spec, y_ref, pad_pt, kwargs) where title_spec
    is either a str or a list of (text, style) tuples ('rm', 'sc', 'tt').
    y_ref may be an Axes or a float figure-y coordinate for figure headers.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for objs, spec, y_ref, pad_pt, kw in items:
        opts = {'fontsize': 7.4, 'color': PAL['ink']}
        opts.update(kw)
        fs = opts['fontsize']
        col = opts['color']
        segs = [(spec, 'rm')] if isinstance(spec, str) else list(spec)

        x_px = _axes_left_px(renderer, objs)
        max_desc = max(
            renderer.get_text_width_height_descent(t, _font_for_style(st, fs), False)[2]
            for t, st in segs if t
        )
        max_h = max(
            renderer.get_text_width_height_descent(t, _font_for_style(st, fs), False)[1]
            for t, st in segs if t
        )
        if isinstance(y_ref, (int, float)):
            y_fig_px = float(y_ref) * fig.get_figheight() * fig.dpi
            va_mode = opts.pop('va', 'center')
            if va_mode == 'bottom':
                y_base_px = y_fig_px + max_desc
            else:
                y_base_px = y_fig_px - 0.36 * (max_h - max_desc)
        else:
            y_base_px = (y_ref.get_window_extent(renderer).y1
                         + pad_pt * fig.dpi / 72.0 + max_desc)

        _draw_rich_line(fig, renderer, x_px, y_base_px, segs,
                        fontsize=fs, color=col)


def _fmt_symlog_ticks(ax, axis, ticks):
    labels = []
    for t in ticks:
        if t == 0:
            labels.append('0')
        else:
            exp = int(round(np.log10(abs(t))))
            sign = '−' if t < 0 else ''
            labels.append(rf'${sign}10^{{{exp}}}$')
    if axis == 'x':
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels)
    else:
        ax.set_yticks(ticks)
        ax.set_yticklabels(labels)


def _panel_footer(ax, text):
    ax.text(0.5, -0.34, text, transform=ax.transAxes, ha='center', va='top',
            fontsize=5.2, color=PAL['muted'], linespacing=1.22)


# ---------------------------------------------------------------------------
# Appendix Figure A1 (two balanced pages: 5 + 4 datasets, true 1:1 square panels)
# ---------------------------------------------------------------------------

def _render_dataset_block(specs, extracted, keys, rms_max, offset_xlim, rate_ylim,
                          out_path, *, show_header_legend=True):
    n_rows = len(keys)
    panel_in = 1.22
    pitch_in = 1.34
    top_in = 0.62 if show_header_legend else 0.40
    bot_in = 0.28
    fig_h = top_in + n_rows * pitch_in + bot_in
    fig = plt.figure(figsize=(TEXTWIDTH, fig_h))

    w = panel_in / TEXTWIDTH
    row_h = panel_in / fig_h
    pitch = pitch_in / fig_h
    top_y = 1.0 - top_in / fig_h

    x_a = 0.108
    x_b = 0.445
    x_c = 0.785

    if show_header_legend:
        header_handles = [
            Line2D([], [], marker='o', ls='', ms=3.4, color=PAL['ncc'], label='Fit NCC'),
            Line2D([], [], marker='^', ls='', ms=3.4, color=PAL['rms'], label='Fit RMS'),
            Line2D([], [], marker='o', ls='', ms=3.2, color=PAL['muted'], label='Left'),
            Line2D([], [], marker='s', ls='', ms=3.2, color=PAL['muted'], label='Right'),
            (
                Line2D([], [], marker='o', ls='', ms=3.6, mfc='none',
                       mec='black', mew=0.60),
                Line2D([], [], marker='s', ls='', ms=3.6, mfc='none',
                       mec='black', mew=0.60),
            ),
        ]
        header_labels = ['Fit NCC', 'Fit RMS', 'Left', 'Right', 'Segmented']
        fig.legend(handles=header_handles, labels=header_labels,
                   handler_map={tuple: HandlerTuple(ndivide=2, pad=0.15)},
                   loc='upper left',
                   bbox_to_anchor=(0.002, 0.996), frameon=False,
                   ncol=len(header_handles), fontsize=6.0,
                   handletextpad=0.25, columnspacing=0.95)

        cax = fig.add_axes([0.802, 1.0 - 0.145 / fig_h, 0.177, 0.080 / fig_h])
        sm = ScalarMappable(norm=Normalize(0, 1), cmap='viridis_r')
        sm.set_array([])
        cb = fig.colorbar(sm, cax=cax, orientation='horizontal')
        cb.set_ticks([0.0, 0.5, 1.0])
        cb.ax.tick_params(labelsize=5.4, length=1.6, width=0.45, pad=1.0)
        cb.outline.set_linewidth(0.45)
        cb.outline.set_edgecolor(PAL['spine'])
        fig.text(0.792, 1.0 - 0.105 / fig_h, 'Fit-pair NCC:', ha='right', va='center',
                 fontsize=5.8, color=PAL['ink'])

    col_title_y = top_y + 0.23 / fig_h
    col_axes = {'a': [], 'b': [], 'c': []}

    ds_short_row = {
        'step2motion': 'Step2Motion',
        'prism': 'PRISM',
        'humaps': 'HUMAPS-4D',
        'whip': 'WHIP',
        'wgpd': 'WearGait-PD',
        'castellaz': 'ADL',
        'kedl': 'KEDL',
        'hgom': 'HGOM',
        'underpressure': 'UnderPressure',
    }

    for r, key in enumerate(keys):
        spec = specs[key]
        data = extracted[key]
        y0 = top_y - (r + 1) * pitch + (pitch - row_h) * 0.5
        is_first = (r == 0)
        is_last = (r == n_rows - 1)

        proxy = spec['newton'][1]
        fig.text(0.012, y0 + row_h * 0.5, ds_short_row[key],
                 ha='center', va='center', rotation=90,
                 fontproperties=_font_for_style('sc', 7.0), color=PAL['ink'])
        fig.text(0.032, y0 + row_h * 0.5, f'proxy: {proxy}',
                 ha='center', va='center', rotation=90,
                 fontsize=5.6, style='italic', color=PAL['muted'])

        ax_a = fig.add_axes([x_a, y0, w, row_h])
        ax_b = fig.add_axes([x_b, y0, w, row_h])
        ax_c = fig.add_axes([x_c, y0, w, row_h])
        col_axes['a'].append(ax_a)
        col_axes['b'].append(ax_b)
        col_axes['c'].append(ax_c)

        # --- Column (a): Fit-pair NCC & RMS ---
        ncc_all = [p for s in ('l', 'r') for p in data[f'ncc_{s}']]
        rms_all = [p for s in ('l', 'r') for p in data[f'rms_{s}']]
        sz_pt = 5.5
        if ncc_all:
            arr = np.asarray([p[:2] for p in ncc_all], float)
            al = 0.30
            ax_a.scatter(arr[:, 0], arr[:, 1], s=sz_pt, marker='o',
                         color=PAL['ncc'], alpha=al, linewidths=0, zorder=3)
        if rms_all:
            arr = np.asarray([p[:2] for p in rms_all], float) / rms_max
            al = 0.30
            ax_a.scatter(arr[:, 0], arr[:, 1], s=sz_pt, marker='^',
                         color=PAL['rms'], alpha=al, linewidths=0, zorder=3)
        ax_a.plot([-0.2, 1.02], [-0.2, 1.02], **GUIDE, zorder=1)
        ax_a.axhline(0, **ZERO, zorder=0)
        ax_a.axvline(0, **ZERO, zorder=0)
        ax_a.set_xlim(-0.2, 1.02)
        ax_a.set_ylim(-0.2, 1.02)
        ax_a.set_xticks([0, 0.5, 1.0])
        ax_a.set_yticks([0, 0.5, 1.0])
        ax_a.set_ylabel('Fit NCC', color=PAL['ncc'], fontsize=6.0, labelpad=1.5)
        ax_a.tick_params(axis='both', colors=PAL['ncc'], labelsize=5.5, length=1.8)
        if not is_last:
            ax_a.tick_params(labelbottom=False)
        else:
            ax_a.set_xlabel('Fit NCC before', color=PAL['ncc'], fontsize=6.2, labelpad=1.8)

        secy = ax_a.secondary_yaxis('right', functions=(
            lambda v: v * rms_max, lambda v: v / rms_max))
        secy.set_yticks([0, 10, 20])
        secy.tick_params(labelsize=5.4, length=1.6, width=0.45, colors=PAL['rms'])
        secy.spines['right'].set_linewidth(0.45)
        secy.spines['right'].set_color(PAL['spine'])
        secy.set_ylabel('RMS (m/s²)', color=PAL['rms'], fontsize=5.8, labelpad=1.5)

        if is_first:
            secx = ax_a.secondary_xaxis('top', functions=(
                lambda v: v * rms_max, lambda v: v / rms_max))
            secx.set_xticks([0, 10, 20])
            secx.tick_params(labelsize=5.4, length=1.6, width=0.45, colors=PAL['rms'])
            secx.spines['top'].set_linewidth(0.45)
            secx.spines['top'].set_color(PAL['spine'])
            secx.set_xlabel('RMS before (m/s²)', color=PAL['rms'], fontsize=5.8, labelpad=2.0)

        _style_ax(ax_a)

        # --- Column (b): Newton validation ---
        pairs = data['val'].get(proxy) or []
        fit_after = {}
        for s in ('l', 'r'):
            for _, a, tk in data[f'ncc_{s}']:
                fit_after.setdefault(tk, []).append(a)
        fit_after = {tk: float(np.mean(v)) for tk, v in fit_after.items()}
        if pairs:
            al = 0.30
            xs = np.array([p[0] for p in pairs], float)
            ys = np.array([p[1] for p in pairs], float)
            cols = np.array([fit_after.get(p[2], np.nan) for p in pairs], float)
            ok = np.isfinite(cols)
            if ok.any():
                ax_b.scatter(xs[ok], ys[ok], s=sz_pt, marker='o',
                             c=np.clip(cols[ok], 0, 1), cmap='viridis_r',
                             vmin=0, vmax=1, alpha=al, linewidths=0, zorder=3)
            if (~ok).any():
                ax_b.scatter(xs[~ok], ys[~ok], s=sz_pt, marker='o',
                             color='#9AA3AD', alpha=al, linewidths=0, zorder=3)
        ax_b.plot([-0.7, 1.02], [-0.7, 1.02], **GUIDE, zorder=1)
        ax_b.axhline(0, **ZERO, zorder=0)
        ax_b.axvline(0, **ZERO, zorder=0)
        ax_b.set_xlim(-0.7, 1.02)
        ax_b.set_ylim(-0.7, 1.02)
        ax_b.set_xticks([-0.5, 0, 0.5, 1.0])
        ax_b.set_yticks([-0.5, 0, 0.5, 1.0])
        ax_b.set_ylabel('Newton NCC', fontsize=6.0, labelpad=1.5)
        ax_b.tick_params(labelsize=5.5, length=1.8)
        if not is_last:
            ax_b.tick_params(labelbottom=False)
        else:
            ax_b.set_xlabel('Newton NCC before', fontsize=6.2, labelpad=1.8)
        _style_ax(ax_b)

        # --- Column (c): Offset vs rate ---
        segs = data['segments']
        al = 0.30
        for side, marker in (('l', 'o'), ('r', 's')):
            pts = [s for s in segs if s['side'] == side]
            if not pts:
                continue
            cols = np.array([s.get('ncc_after') if s.get('ncc_after') is not None else np.nan
                             for s in pts], float)
            ok = np.isfinite(cols)
            if ok.any():
                ax_c.scatter([p['offset'] for p, m in zip(pts, ok) if m],
                             [p['rate'] for p, m in zip(pts, ok) if m],
                             s=sz_pt, marker=marker, c=np.clip(cols[ok], 0, 1),
                             cmap='viridis_r', vmin=0, vmax=1, alpha=al,
                             linewidths=0, zorder=3)
            if (~ok).any():
                ax_c.scatter([p['offset'] for p, m in zip(pts, ok) if not m],
                             [p['rate'] for p, m in zip(pts, ok) if not m],
                             s=sz_pt, marker=marker, color='#9AA3AD', alpha=al,
                             linewidths=0, zorder=3)
            rings = [p for p in pts if p.get('segmented')]
            if rings:
                ax_c.scatter([p['offset'] for p in rings],
                             [p['rate'] for p in rings],
                             s=sz_pt, marker=marker, facecolors='none',
                             edgecolors='black', linewidths=0.52, alpha=1.0,
                             zorder=4)
        ax_c.set_xscale('symlog', linthresh=10.0)
        ax_c.set_yscale('symlog', linthresh=10.0)
        ax_c.set_xlim(*offset_xlim)
        ax_c.set_ylim(*rate_ylim)
        _fmt_symlog_ticks(ax_c, 'x', [-10000, -100, 0, 100, 10000])
        _fmt_symlog_ticks(ax_c, 'y', [-10000, 0, 10000])
        ax_c.grid(which='minor', visible=False)
        ax_c.tick_params(which='minor', bottom=False, left=False)
        ax_c.set_ylabel('rate (ppm)', fontsize=6.0, labelpad=1.5)
        ax_c.tick_params(labelsize=5.4, length=1.8)
        ax_c.axhline(0, **ZERO, zorder=0)
        ax_c.axvline(0, **ZERO, zorder=0)
        if not is_last:
            ax_c.tick_params(labelbottom=False)
        else:
            ax_c.set_xlabel('offset (ms, symlog)', fontsize=6.2, labelpad=1.8)
        _style_ax(ax_c)

    _place_titles(fig, [
        (col_axes['a'], '(a) Fit-pair alignment', col_title_y, 0, {'va': 'bottom', 'fontsize': 7.2}),
        (col_axes['b'], '(b) Newton validation', col_title_y, 0, {'va': 'bottom', 'fontsize': 7.2}),
        (col_axes['c'], '(c) Fitted parameters', col_title_y, 0, {'va': 'bottom', 'fontsize': 7.2}),
    ])
    _save_pdf(fig, out_path)


def render_dataset_figures(audit_dir, out_dir):
    specs = {s['key']: s for s in reference.DATASETS}
    extracted = {k: reference.extract(specs[k], audit_dir) for k in DS_ORDER}

    rms_values = [v for d in extracted.values() for s in ('l', 'r')
                  for p in d[f'rms_{s}'] for v in p[:2]]
    rms_max = float(np.ceil(max(rms_values) / 5.0) * 5.0) if rms_values else 20.0

    all_segs = [seg for d in extracted.values() for seg in d['segments']]
    x_abs = max(abs(s['offset']) for s in all_segs) if all_segs else 1000.0
    y_abs = max(abs(s['rate']) for s in all_segs) if all_segs else 1000.0
    offset_xlim = (-max(30000.0, x_abs * 1.6), max(30000.0, x_abs * 1.6))
    rate_ylim = (-max(12000.0, y_abs * 1.25), max(12000.0, y_abs * 1.25))

    _render_dataset_block(specs, extracted, DS_ORDER[:5], rms_max, offset_xlim, rate_ylim,
                          out_dir / 'fig_ds_part1.pdf', show_header_legend=True)
    _render_dataset_block(specs, extracted, DS_ORDER[5:], rms_max, offset_xlim, rate_ylim,
                          out_dir / 'fig_ds_part2.pdf', show_header_legend=False)


# ---------------------------------------------------------------------------
# Figure 10: Force-device validation
# ---------------------------------------------------------------------------

def render_force_validation(audit_dir, out_dir):
    specs = {s['key']: s for s in reference.DATASETS}
    picks = [
        ('wgpd', [('(a) ', 'rm'), ('WearGait-PD', 'sc'), (' (walkway)', 'rm')],
         ['L walkway', 'R walkway']),
        ('castellaz', [('(b) ', 'rm'), ('ADL', 'sc'), (' (force shoes)', 'rm')],
         ['L force shoe', 'R force shoe']),
        ('kedl', [('(c) ', 'rm'), ('KEDL', 'sc'), (' (treadmill)', 'rm')],
         ['L treadmill', 'R treadmill']),
    ]
    fig_h = 1.96
    fig = plt.figure(figsize=(TEXTWIDTH, fig_h))
    panel_in = 1.36
    w = panel_in / TEXTWIDTH
    h = panel_in / fig_h
    y0 = 0.20
    xs_pos = [0.068, 0.360, 0.652]
    title_items = []

    for i, (key, title, labels) in enumerate(picks):
        ax = fig.add_axes([xs_pos[i], y0, w, h])
        spec = specs[key]
        data = reference.extract(spec, audit_dir)
        fit_after = {
            s: {tk: a for _, a, tk in data[f'ncc_{s}']}
            for s in ('l', 'r')
        }
        xs, ys, cols = [], [], []
        for lab in labels:
            side = 'l' if lab.startswith('L') else 'r'
            for b, a, tk in data['val'].get(lab) or []:
                xs.append(b)
                ys.append(a)
                cols.append(fit_after[side].get(tk, np.nan))
        xs, ys, cols = np.asarray(xs, float), np.asarray(ys, float), np.asarray(cols, float)
        ok = np.isfinite(cols)
        al = 0.30
        if ok.any():
            ax.scatter(xs[ok], ys[ok], s=5.5, c=np.clip(cols[ok], 0, 1),
                       cmap='viridis_r', vmin=0, vmax=1, alpha=al, linewidths=0, zorder=3)
        if (~ok).any():
            ax.scatter(xs[~ok], ys[~ok], s=5.5, color='#9AA3AD',
                       alpha=al, linewidths=0, zorder=3)
        ax.plot([0, 1.01], [0, 1.01], **GUIDE, zorder=1)
        ax.set_xlim(0.0, 1.01)
        ax.set_ylim(0.0, 1.01)
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_xlabel('Force NCC before', labelpad=1.5)
        ax.set_ylabel('Force NCC after', labelpad=1.5)
        _style_ax(ax)
        title_items.append(([ax], title, ax, 3.5, {}))
        imp = int(np.sum(ys > xs))
        _badge(ax,
               f"n={len(xs)}\nmed {np.median(xs):.3f}→{np.median(ys):.3f}\n"
               f"improved {imp}/{len(xs)}",
               loc='br', fontsize=FS_BADGE)

    cax = fig.add_axes([0.902, y0, 0.015, h])
    sm = ScalarMappable(norm=Normalize(0, 1), cmap='viridis_r')
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label('Fit-pair NCC after', fontsize=FS_CBAR, labelpad=2.5)
    cb.set_ticks([0.0, 0.5, 1.0])
    cb.ax.tick_params(labelsize=FS_LEGEND, length=1.6, width=0.45)
    cb.outline.set_linewidth(0.45)
    cb.outline.set_edgecolor(PAL['spine'])

    _place_titles(fig, title_items)
    _save_pdf(fig, out_dir / 'fig_force_validation.pdf')


# ---------------------------------------------------------------------------
# Figure 11: Paired breakpoints
# ---------------------------------------------------------------------------

def render_breakpoints(audit_dir, out_dir):
    specs = {s['key']: s for s in reference.DATASETS}
    rows = []
    for key in ('prism', 'wgpd', 'castellaz'):
        d = reference.extract(specs[key], audit_dir)
        if d['breakpoints']:
            rows.append((DS_DISPLAY[key], d['breakpoints']))

    all_dt = []
    paired = []
    for name, bps in rows:
        by_take = {}
        for b in bps:
            by_take.setdefault(b['take'], {})[b['side']] = b
        for tk, feet in by_take.items():
            if 'l' in feet and 'r' in feet:
                dt = abs(feet['r']['time_s'] - feet['l']['time_s'])
                all_dt.append(dt)
                ra = bool(feet['l'].get('reaccepted') or feet['r'].get('reaccepted'))
                paired.append((name, tk, feet['l']['step'], feet['r']['step'], dt, ra))

    cmap = LinearSegmentedColormap.from_list('dt_cmap', ['#162636', '#4A7C9B', '#B8CBD8'])
    norm = Normalize(0.0, max(all_dt) if all_dt else 1.0)

    fig_h = 1.96
    y0, h = 0.195, 0.675
    fig = plt.figure(figsize=(TEXTWIDTH, fig_h))
    ax_a = fig.add_axes([0.1358, y0, 0.4572, h])
    ax_b = fig.add_axes([0.6658, y0, h * fig_h / TEXTWIDTH, h])
    cax = fig.add_axes([0.9099, y0, 0.015, h])

    dy = 0.18
    for y, (name, bps) in enumerate(rows):
        by_take = {}
        for b in bps:
            by_take.setdefault(b['take'], {})[b['side']] = b
        for feet in by_take.values():
            if 'l' in feet and 'r' in feet:
                dt = abs(feet['r']['time_s'] - feet['l']['time_s'])
                ax_a.plot([abs(feet['l']['step']), abs(feet['r']['step'])],
                          [y + dy, y - dy], color=cmap(norm(dt)), lw=0.85,
                          zorder=2)
        for side, col, marker, off in (
                ('l', PAL['left'], 'o', dy),
                ('r', PAL['right'], 's', -dy)):
            pts = [b for b in bps if b['side'] == side]
            ax_a.scatter([abs(b['step']) for b in pts], [y + off] * len(pts),
                         s=14, marker=marker, color=col, linewidths=0,
                         alpha=0.45, zorder=3)
            ra = [b for b in pts if b.get('reaccepted')]
            if ra:
                ax_a.scatter([abs(b['step']) for b in ra], [y + off] * len(ra),
                             s=14, marker=marker, facecolors='none', edgecolors='black',
                             linewidths=0.52, alpha=1.0, zorder=4)

    ax_a.set_yticks(range(len(rows)))
    ax_a.set_yticklabels([''] * len(rows))
    ax_a.set_xlim(0, 335)
    ax_a.set_xticks([0, 50, 100, 150, 200, 250, 300])
    ax_a.set_ylim(-0.55, len(rows) - 0.45)
    ax_a.grid(axis='y', visible=False)
    ax_a.set_xlabel('|breakpoint step| (ms)', labelpad=1.5)
    _style_ax(ax_a)

    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    tick_x_px = ax_a.get_window_extent(ren).x0 - 4.0 * fig.dpi / 72.0
    line_step_px = 7.0 * fig.dpi / 72.0
    bp_ytick_artists = []
    for y, (name, bps) in enumerate(rows):
        if name == 'ADL (Castellaz et al.)':
            lines_spec = [[('ADL', 'sc')], [('(Castellaz et al.)', 'rm')], [(f'(n={len(bps)})', 'rm')]]
        else:
            lines_spec = [[(name, 'sc')], [(f'(n={len(bps)})', 'rm')]]
        yc_px = ax_a.get_yaxis_transform().transform((0.0, float(y)))[1]
        n_ln = len(lines_spec)
        for li, segs in enumerate(lines_spec):
            lw_px = sum(
                ren.get_text_width_height_descent(t, _font_for_style(st, FS_TICK), False)[0]
                for t, st in segs if t
            )
            y_ln_px = yc_px + ((n_ln - 1) * 0.5 - li) * line_step_px - 2.0 * fig.dpi / 72.0
            bp_ytick_artists.extend(
                _draw_rich_line(fig, ren, tick_x_px - lw_px, y_ln_px, segs,
                                fontsize=FS_TICK, color=PAL['ink']))
    h_a = [
        Line2D([], [], marker='o', ls='', ms=3.4, markerfacecolor=PAL['left'],
               markeredgecolor='none', markeredgewidth=0, alpha=0.75, label='Left foot'),
        Line2D([], [], marker='s', ls='', ms=3.4, markerfacecolor=PAL['right'],
               markeredgecolor='none', markeredgewidth=0, alpha=0.75, label='Right foot'),
        Line2D([], [], marker='o', ls='', ms=3.4, markerfacecolor='none',
               markeredgecolor='black', markeredgewidth=0.52, label='Re-accepted'),
    ]
    ax_a.legend(handles=h_a, loc='upper right', frameon=True, facecolor='white',
                edgecolor='#D5DBE0', borderpad=0.20, fontsize=FS_LEGEND)

    # Panel (b): step_L vs step_R along diagonal
    sl = np.array([abs(p[2]) for p in paired], float)
    sr = np.array([abs(p[3]) for p in paired], float)
    dts = np.array([p[4] for p in paired], float)
    ra_pair = np.array([p[5] for p in paired], bool)
    ax_b.plot([0, 335], [0, 335], **GUIDE, zorder=1)
    ax_b.scatter(sl, sr, s=15, c=dts, cmap=cmap, norm=norm, alpha=0.60,
                 edgecolors='none', linewidths=0, zorder=3)
    if ra_pair.any():
        ax_b.scatter(sl[ra_pair], sr[ra_pair], s=15, marker='o', facecolors='none',
                     edgecolors='black', linewidths=0.52, alpha=1.0, zorder=4)
    ax_b.set_xlim(0, 335)
    ax_b.set_ylim(0, 335)
    ax_b.set_xticks([0, 100, 200, 300])
    ax_b.set_yticks([0, 100, 200, 300])
    ax_b.set_xlabel('Left |step| (ms)', labelpad=1.5)
    ax_b.set_ylabel('Right |step| (ms)', labelpad=1.5)
    _style_ax(ax_b)
    n_takes = len({b['take'] for _, bps in rows for b in bps})
    n_bps = sum(len(bps) for _, bps in rows)
    _badge(ax_b,
           f"{n_takes} takes ({n_bps} breakpoints)\n"
           f"all steps negative\n"
           f"max |Δt| = {max(dts):.2f} s\n"
           f"max |Δstep| = {np.max(np.abs(sl - sr)):.1f} ms",
           loc='br', fontsize=FS_BADGE)

    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label('Inter-foot |Δt| (s)', fontsize=FS_CBAR, labelpad=2.5)
    cb.ax.tick_params(labelsize=FS_LEGEND, length=1.6, width=0.45)
    cb.outline.set_linewidth(0.45)
    cb.outline.set_edgecolor(PAL['spine'])

    _place_titles(fig, [
        ([ax_a, *bp_ytick_artists], '(a) Paired step magnitudes by dataset', ax_a, 3.5, {}),
        ([ax_b], '(b) Bilateral step agreement', ax_b, 3.5, {}),
    ])
    _save_pdf(fig, out_dir / 'fig_breakpoints.pdf')


# ---------------------------------------------------------------------------
# Figures 12 & 13: Representative reference takes & 2D search landscapes
# ---------------------------------------------------------------------------

def _plot_search_landscape(ax, block, rate, offset, title, *, legend=False,
                           show_xlabel=True, xticks=None):
    coarse, fine = [t for t in block if t.get('type') == 'heatmap'][:2]
    ellipse = next(t for t in block if str(t.get('name', '')).startswith('peak ellipse'))
    box = next(t for t in block if str(t.get('name', '')).startswith('fine search'))

    def grid(t):
        x = np.asarray(t['x'], float)
        y = np.asarray(t['y'], float)
        z = np.asarray(t['z'], float).reshape(len(y) - 1, len(x) - 1)
        return x, y, z

    gx, gy, gz = grid(coarse)
    fx, fy, fz = grid(fine)

    im = ax.pcolormesh(gx, gy, np.clip(gz, -0.02, 0), shading='flat',
                       cmap='viridis', vmin=-0.02, vmax=0, rasterized=True, zorder=1)
    ax.pcolormesh(fx, fy, np.clip(fz, -0.02, 0), shading='flat',
                  cmap='viridis', vmin=-0.02, vmax=0, rasterized=True, zorder=2)

    xc = 0.5 * (fx[:-1] + fx[1:])
    yc = 0.5 * (fy[:-1] + fy[1:])
    ax.contour(xc, yc, fz, levels=[-0.0005, -0.0001],
               colors=['#2563EB', '#DC2626'], linewidths=[0.45, 0.52], zorder=4)
    ax.plot(np.asarray(ellipse['x'], float), np.asarray(ellipse['y'], float),
            color='#F97316', ls='--', lw=0.55, zorder=5)
    ax.plot(np.asarray(box['x'], float), np.asarray(box['y'], float),
            color='#F8FAFC', ls=':', lw=0.55, zorder=6)
    ax.axvline(rate, color='white', lw=0.45, alpha=0.80, zorder=7)
    ax.axhline(offset, color='white', lw=0.45, alpha=0.80, zorder=7)
    ax.plot(rate, offset, marker='o', ms=2.4, mfc='#DC2626', mec='white', mew=0.35, zorder=8)

    rx_step = float(np.median(np.diff(gx)))
    oy_step = float(np.median(np.diff(gy)))
    gxc = 0.5 * (gx[:-1] + gx[1:])
    gyc = 0.5 * (gy[:-1] + gy[1:])
    rows, cols = np.where(np.isfinite(gz) & (gz >= -0.02))
    xlo = min(gxc[cols].min(), xc[0]) - rx_step
    xhi = max(gxc[cols].max(), xc[-1]) + rx_step
    ylo = min(gyc[rows].min(), yc[0]) - oy_step
    yhi = max(gyc[rows].max(), yc[-1]) + oy_step
    ax.set_xlim(max(xlo, gx[0]), min(xhi, gx[-1]))
    ax.set_ylim(max(ylo, gy[0]), min(yhi, gy[-1]))
    if xticks is not None:
        ax.set_xticks(xticks)
    ax.grid(False)
    ax.set_ylabel('offset (ms)', labelpad=1.5)
    if show_xlabel:
        ax.set_xlabel('rate (ppm)', labelpad=1.5)
    _style_ax(ax)

    if legend:
        handles = [
            Line2D([], [], color='#DC2626', lw=0.55, label='ΔNCC −0.0001'),
            Line2D([], [], color='#2563EB', lw=0.50, label='ΔNCC −0.0005'),
            Line2D([], [], color='#F97316', lw=0.55, ls='--', label='Peak ellipse'),
            Line2D([], [], color='#94A3B8', lw=0.60, ls=':', label='Fine box'),
        ]
        leg = ax.legend(handles=handles, loc='lower left', frameon=True, facecolor='white',
                        framealpha=0.92, edgecolor='#D5DBE0', labelcolor=PAL['ink'],
                        fontsize=FS_BADGE, ncol=2, borderpad=0.22, columnspacing=0.5,
                        handlelength=1.1)
        leg.set_zorder(10)
    return im


def render_prism_take(audit_dir, out_dir):
    doc = json.loads((audit_dir / 'prism/prism_alignment.json').read_text())
    take = 'subj003/take007'
    pair = doc['takes'][take]['pairs']['L_Foot']
    segs = pair['segments']
    bp = pair['breakpoints'][0]
    bp_time = float(bp['time_s'])
    data = common.first_plot(audit_dir / f'prism/{take}.html')
    search = common.first_plot(audit_dir / f'prism/{take}_search.html')
    curves = takes.take_curves(data)
    blocks = takes.search_blocks(search)

    cx = np.asarray(curves['acc_after']['x'], float)
    near = np.flatnonzero((cx > bp_time - 0.5) & (cx < bp_time + 0.5))
    jump = int(near[np.argmax(np.abs(np.diff(cx[near])))])
    after = jump + 1
    while after < len(cx) and not np.isfinite(cx[after]):
        after += 1
    gap = tuple(sorted((cx[jump], cx[after])))
    win = (bp_time - 1.5, bp_time + 1.5)

    fig = plt.figure(figsize=(TEXTWIDTH, 4.12))
    outer = fig.add_gridspec(1, 3, width_ratios=[1.38, 1.0, 0.042],
                             left=0.068, right=0.922, top=0.885, bottom=0.085,
                             wspace=0.28)
    left = outer[0, 0].subgridspec(3, 2, hspace=0.16, wspace=0.10)
    right = outer[0, 1].subgridspec(2, 1, hspace=0.46)
    cax = fig.add_subplot(outer[0, 2])

    rows_cfg = [
        (curves['acc_before'], curves['acc_after'], curves['acc_reference'], '|acc| (m/s²)'),
        (curves['ang_before'], curves['ang_after'], curves['ang_reference'], '|ω| (rad/s)'),
        (curves['force_before'], curves['force_after'], curves['force_reference'], 'N/kg · m/s²'),
    ]
    ax_prev = None
    left_b_axes = []
    left_a_axes = []
    for r, (cb, ca, cref, ylab) in enumerate(rows_cfg):
        ax_b = fig.add_subplot(left[r, 0], sharex=ax_prev)
        ax_a = fig.add_subplot(left[r, 1], sharex=ax_b, sharey=ax_b)
        left_b_axes.append(ax_b)
        left_a_axes.append(ax_a)
        if ax_prev is None:
            ax_prev = ax_b
        for ax, sig in ((ax_b, cb), (ax_a, ca)):
            ax.plot(np.asarray(sig['x'], float), np.asarray(sig['y'], float),
                    color=PAL['left'], lw=0.80)
            ax.plot(np.asarray(cref['x'], float), np.asarray(cref['y'], float),
                    color=PAL['right'], lw=0.80)
            ax.set_xlim(*win)
            _style_ax(ax)
        ax_a.axvspan(*gap, color=PAL['gap'], lw=0, zorder=0)
        ax_b.set_ylabel(ylab, labelpad=1.5)
        ax_a.tick_params(labelleft=False)
        if r < 2:
            ax_b.tick_params(labelbottom=False)
            ax_a.tick_params(labelbottom=False)
        else:
            ax_b.set_xlabel('time (s)', labelpad=1.5)
            ax_a.set_xlabel('time (s)', labelpad=1.5)

    im = None
    title_items = [
        (left_b_axes,
         [('PRISM', 'sc'), (' ', 'rm'), ('subj003/take007', 'tt'),
          (' · breakpoint at 26.7 s (−190 ms)', 'rm')],
         0.955, 0, {'fontsize': FS_TITLE}),
        (left_b_axes, '(a) Before correction', left_b_axes[0], 3.5, {'fontsize': FS_TITLE}),
        (left_a_axes, '(b) After correction', left_a_axes[0], 3.5, {'fontsize': FS_TITLE}),
    ]
    for j, seg in enumerate(segs):
        ax_s = fig.add_subplot(right[j, 0])
        lbl = f"({'c' if j == 0 else 'd'}) Segment {j + 1} (δ={seg['offset_ms']:+.1f} ms, ρ={seg['rate_ppm']:+.0f} ppm)"
        im = _plot_search_landscape(
            ax_s, blocks[j], float(seg['rate_ppm']), float(seg['offset_ms']),
            lbl, legend=(j == 0), show_xlabel=(j == 1))
        title_items.append(([ax_s], lbl, ax_s, 2.5, {}))

    cb = fig.colorbar(im, cax=cax)
    cb.set_label('ΔNCC from segment peak', fontsize=FS_CBAR, labelpad=2.5)
    cb.ax.tick_params(labelsize=FS_LEGEND, length=1.8, width=0.45)
    cb.outline.set_linewidth(0.45)
    cb.outline.set_edgecolor(PAL['spine'])

    top_handles = [
        Line2D([], [], color=PAL['left'], lw=1.0, label='Insole / force sum'),
        Line2D([], [], color=PAL['right'], lw=1.0, label='OMC / CoM reference'),
    ]
    fig.legend(handles=top_handles, loc='upper right',
               bbox_to_anchor=(0.952, 0.985), frameon=False, ncol=2,
               fontsize=FS_LEGEND, handletextpad=0.35, columnspacing=0.9)

    _place_titles(fig, title_items)
    _save_pdf(fig, out_dir / 'fig_take_prism.pdf')


def render_whip_modes(audit_dir, out_dir):
    doc = json.loads((audit_dir / 'whip/whip_alignment.json').read_text())
    cases = [
        ('actor04_seq1/push-ups',
         [('(a) ', 'rm'), ('push-ups', 'tt'), (': rate at search-grid boundary (+10,000 ppm)', 'rm')],
         '(b) 2D search (boundary ridge)',
         [0, 5000, 10000]),
        ('actor03_seq2/type_on_the_desk',
         [('(c) ', 'rm'), ('type_on_the_desk', 'tt'), (': weak motion (0.93 s active)', 'rm')],
         '(d) 2D search (multi-peak ridge)',
         [-2000, 0, 2000, 4000, 6000]),
    ]

    fig = plt.figure(figsize=(TEXTWIDTH, 4.42))
    outer = fig.add_gridspec(2, 3, width_ratios=[1.38, 1.0, 0.042],
                             left=0.068, right=0.922, top=0.885, bottom=0.082,
                             hspace=0.48, wspace=0.28)
    cax = fig.add_subplot(outer[:, 2])
    im = None
    left_all_axes = []
    title_items = []

    for row_idx, (take, row_title, right_title, xticks) in enumerate(cases):
        foot = doc['takes'][take]['pairs']['L_Foot']
        seg = foot['segments'][0]
        ncc = foot['ncc']
        data = common.first_plot(audit_dir / f'whip/{take}.html')
        search = common.first_plot(audit_dir / f'whip/{take}_search.html')
        curves = takes.take_curves(data)
        blocks = takes.search_blocks(search)
        tx = np.asarray(curves['acc_before']['x'], float)
        win = (float(np.nanmin(tx)), float(np.nanmax(tx)))

        sub = outer[row_idx, 0].subgridspec(2, 2, hspace=0.14, wspace=0.10)
        ax_acc_b = fig.add_subplot(sub[0, 0])
        ax_acc_a = fig.add_subplot(sub[0, 1], sharex=ax_acc_b, sharey=ax_acc_b)
        ax_ang_b = fig.add_subplot(sub[1, 0], sharex=ax_acc_b)
        ax_ang_a = fig.add_subplot(sub[1, 1], sharex=ax_acc_b, sharey=ax_ang_b)
        left_all_axes.extend([ax_acc_b, ax_ang_b])

        for ax, sig, ref in (
                (ax_acc_b, curves['acc_before'], curves['acc_reference']),
                (ax_acc_a, curves['acc_after'], curves['acc_reference']),
                (ax_ang_b, curves['ang_before'], curves['ang_reference']),
                (ax_ang_a, curves['ang_after'], curves['ang_reference'])):
            ax.plot(np.asarray(sig['x'], float), np.asarray(sig['y'], float),
                    color=PAL['left'], lw=0.78)
            ax.plot(np.asarray(ref['x'], float), np.asarray(ref['y'], float),
                    color=PAL['right'], lw=0.78)
            ax.set_xlim(*win)
            _style_ax(ax)
        ax_acc_b.set_ylabel('|acc| (m/s²)', labelpad=1.5)
        ax_ang_b.set_ylabel('|ω| (rad/s)', labelpad=1.5)
        ax_acc_a.tick_params(labelleft=False)
        ax_ang_a.tick_params(labelleft=False)
        ax_acc_b.tick_params(labelbottom=False)
        ax_acc_a.tick_params(labelbottom=False)
        ax_ang_b.set_xlabel('time (s)', labelpad=1.5)
        ax_ang_a.set_xlabel('time (s)', labelpad=1.5)
        title_items.append(([ax_acc_b, ax_ang_b], row_title, ax_acc_b, 12.0, {'fontsize': FS_TITLE}))
        title_items.append(([ax_acc_b, ax_ang_b], 'Before', ax_acc_b, 2.5,
                            {'fontsize': FS_TICK, 'color': PAL['muted']}))
        title_items.append(([ax_acc_a], f"After (NCC {float(ncc['released']):.3f}→{float(ncc['corrected']):.3f})",
                            ax_acc_a, 2.5, {'fontsize': FS_TICK, 'color': PAL['muted']}))

        ax_s = fig.add_subplot(outer[row_idx, 1])
        im = _plot_search_landscape(
            ax_s, blocks[0], float(seg['rate_ppm']), float(seg['offset_ms']),
            right_title, legend=(row_idx == 0), show_xlabel=(row_idx == 1),
            xticks=xticks)
        title_items.append(([ax_s], right_title, ax_s, 2.5, {}))

    cb = fig.colorbar(im, cax=cax)
    cb.set_label('ΔNCC from peak', fontsize=FS_CBAR, labelpad=2.5)
    cb.ax.tick_params(labelsize=FS_LEGEND, length=1.8, width=0.45)
    cb.outline.set_linewidth(0.45)
    cb.outline.set_edgecolor(PAL['spine'])

    top_handles = [
        Line2D([], [], color=PAL['left'], lw=1.0, label='Insole'),
        Line2D([], [], color=PAL['right'], lw=1.0, label='3-point reference'),
    ]
    fig.legend(handles=top_handles, loc='upper right',
               bbox_to_anchor=(0.952, 0.985), frameon=False, ncol=2,
               fontsize=FS_LEGEND, handletextpad=0.35, columnspacing=0.9)

    title_items.insert(0, (left_all_axes,
                           [('WHIP', 'sc'), (' diagnostic search-landscape modes', 'rm')],
                           0.966, 0, {'fontsize': FS_TITLE}))
    _place_titles(fig, title_items)
    _save_pdf(fig, out_dir / 'fig_takes_whip_modes.pdf')


# ---------------------------------------------------------------------------
# Figures 14 & 15: L/R model training and held-out evaluation
# ---------------------------------------------------------------------------

def render_lr_training(audit_dir, out_dir):
    split = {}
    with (audit_dir / 'lr_model/split.csv').open() as fh:
        for r in csv.DictReader(fh):
            split[(r['dataset'], r['subject'])] = r['split']

    corpus = {}
    for p in sorted((audit_dir / 'lr_model/corpus').glob('*.csv')):
        ds = p.stem
        hrs = {'train': 0.0, 'val': 0.0, 'test': 0.0}
        takes_s = set()
        with p.open() as fh:
            for r in csv.DictReader(fh):
                part = split[(ds, r['subject'])]
                hrs[part] += float(r['length']) / 100.0 / 3600.0
                takes_s.add(r['take'])
        corpus[ds] = dict(hours=hrs, takes=len(takes_s))

    metrics = list(csv.DictReader((audit_dir / 'lr_model/metrics.csv').open()))

    fig = plt.figure(figsize=(TEXTWIDTH, 2.22))
    y0, h = 0.20, 0.67
    # Panel (a): Corpus
    ax_a = fig.add_axes([0.106, y0, 0.208, h])
    order = sorted(corpus, key=lambda d: -sum(corpus[d]['hours'].values()))
    ds_short = {'wgpd': 'WearGait-PD', 'humaps': 'HUMAPS-4D', 'hgom': 'HGOM',
                'underpressure': 'UnderPressure', 'prism': 'PRISM',
                'step2motion': 'Step2Motion', 'kedl': 'KEDL'}
    cols = {'train': PAL['left'], 'val': PAL['right'], 'test': PAL['test']}
    left = np.zeros(len(order))
    for part in ('train', 'val', 'test'):
        vals = np.array([corpus[d]['hours'][part] for d in order])
        ax_a.barh(range(len(order)), vals, left=left, color=cols[part],
                  height=0.62, label=part)
        left += vals
    for i, d in enumerate(order):
        tot = sum(corpus[d]['hours'].values())
        ax_a.text(tot + 0.4, i, f"{tot:.1f} h", va='center', fontsize=FS_BADGE, color=PAL['muted'])
    ax_a.set_yticks(range(len(order)))
    ax_a.set_yticklabels([ds_short[d] for d in order], fontsize=FS_TICK)
    for lbl in ax_a.get_yticklabels():
        lbl.set_fontproperties(_font_for_style('sc', FS_TICK))
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, max(left) * 1.24)
    ax_a.set_xlabel('duration (h)', labelpad=1.5)
    ax_a.grid(axis='y', visible=False)
    ax_a.legend(loc='lower right', frameon=True, facecolor='white', edgecolor='#D5DBE0',
                fontsize=FS_LEGEND, borderpad=0.18, handlelength=0.9)
    _style_ax(ax_a)

    # Panel (b): Training curves
    ax_b = fig.add_axes([0.395, y0, 0.204, h])
    epoch = np.array([float(r['epoch']) for r in metrics])
    loss = np.array([float(r['train_loss']) for r in metrics])
    auc = np.array([float(r['val_auc']) for r in metrics])
    best = int(np.argmax(auc))
    ax_b.plot(epoch, loss, color=PAL['left'], lw=1.10, label='Train loss')
    ax_b.set_xlabel('epoch', labelpad=1.5)
    ax_b.set_ylabel('InfoNCE loss', color=PAL['left'], labelpad=1.5)
    ax_b.tick_params(axis='y', colors=PAL['left'])
    ax_b2 = ax_b.twinx()
    ax_b2.plot(epoch, auc, color=PAL['right'], lw=1.10, label='Val AUROC')
    ax_b2.set_ylabel('validation AUROC', color=PAL['right'], labelpad=1.5)
    ax_b2.tick_params(axis='y', colors=PAL['right'], labelsize=FS_TICK)
    ax_b2.spines['top'].set_visible(False)
    ax_b2.spines['left'].set_visible(False)
    ax_b2.spines['right'].set_linewidth(0.55)
    ax_b2.spines['right'].set_color(PAL['spine'])
    ax_b2.set_ylim(min(0.88, float(np.min(auc))), 1.0)
    ax_b2.grid(False)
    ax_b2.axvline(epoch[best], **GUIDE)
    ax_b2.plot(epoch[best], auc[best], 'o', ms=3.0, color=PAL['right'])
    ax_b2.annotate(f"{auc[best]:.3f} @ ep {int(epoch[best])}",
                   xy=(epoch[best], auc[best]), xytext=(-44, 6),
                   textcoords='offset points', fontsize=FS_BADGE, color=PAL['right'])
    lines = [Line2D([], [], color=PAL['left'], lw=1.10, label='Train loss'),
             Line2D([], [], color=PAL['right'], lw=1.10, label='Val AUROC')]
    leg_b = ax_b2.legend(handles=lines, loc='center', bbox_to_anchor=(0.45, 0.48),
                         frameon=True, facecolor='white', edgecolor='#D5DBE0',
                         fontsize=FS_LEGEND, borderpad=0.22)
    leg_b.set_zorder(10)
    _style_ax(ax_b)

    # Panel (c): Raw score vs shift
    ax_c = fig.add_axes([0.752, y0, 0.214, h])
    with np.load(audit_dir / 'lr_model/curves_test.npz') as npz:
        curves = npz['curve_ours']
    half = curves.shape[1] // 2
    grid = (np.arange(curves.shape[1]) - half) * 10.0
    mean_c = np.nanmean(curves, axis=0)
    lo = np.nanpercentile(curves, 5, axis=0)
    hi = np.nanpercentile(curves, 95, axis=0)
    ax_c.fill_between(grid, lo, hi, color=PAL['left'], alpha=0.16, lw=0)
    ax_c.plot(grid, mean_c, color=PAL['left'], lw=0.95)
    ax_c.axvline(0, **ZERO)
    ax_c.axvline(-30, **GUIDE)
    ax_c.axvline(30, **GUIDE)
    ax_c.set_xscale('symlog', linthresh=25)
    ax_c.set_xlim(-2500, 2500)
    ax_c.set_ylim(-0.42, 1.06)
    ax_c.set_xticks([-2000, -100, 0, 100, 2000])
    ax_c.set_xticklabels(['−2000', '−100', '0', '100', '2000'], fontsize=FS_TICK)
    ax_c.grid(which='minor', visible=False)
    ax_c.tick_params(axis='x', which='minor', bottom=False)
    ax_c.set_xlabel('injected shift (ms, symlog)', labelpad=1.5)
    ax_c.set_ylabel('alignment score', labelpad=1.5)
    _style_ax(ax_c)
    for xline, txt in ((-30, '−30 ms'), (30, '30 ms')):
        ax_c.text(xline, 0.025, txt, transform=ax_c.get_xaxis_transform(),
                  ha='center', va='bottom', fontsize=FS_BADGE, color=PAL['muted'])

    _place_titles(fig, [
        ([ax_a], '(a) Training corpus (62.9 h)', ax_a, 3.5, {}),
        ([ax_b], '(b) Training convergence', ax_b, 3.5, {}),
        ([ax_c], '(c) Held-out alignment score', ax_c, 3.5, {}),
    ])
    _save_pdf(fig, out_dir / 'fig_lr_training.pdf')


def render_lr_heldout(audit_dir, out_dir):
    rates = list(csv.DictReader((audit_dir / 'lr_model/rates_by_shift.csv').open()))
    eval_rows = list(csv.DictReader((audit_dir / 'lr_model/evaluation.csv').open()))
    head = json.loads((audit_dir / 'lr_model/heads.json').read_text())['ours']['logit']

    feat_test = []
    with (audit_dir / 'lr_model/features_test.csv').open() as fh:
        for r in csv.DictReader(fh):
            lab = int(float(r['label']))
            if lab in (0, 1):
                feat_test.append((r, lab))

    fig = plt.figure(figsize=(TEXTWIDTH, 2.18))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1],
                          left=0.062, right=0.992, top=0.865, bottom=0.185, wspace=0.31)

    ax_a = fig.add_subplot(gs[0, 0])
    rows = [r for r in rates if r['head'] == 'logit' and float(r['abs_shift_ms']) <= 200.0]
    x = np.array([float(r['abs_shift_ms']) for r in rows])
    y = np.array([float(r['flagged']) for r in rows])
    ax_a.plot(x, y, color=PAL['left'], marker='s', ms=2.4, lw=1.05)
    ax_a.axvline(30, **THRESH)
    ax_a.text(35, 0.06, '30 ms', fontsize=FS_BADGE, color=PAL['muted'])
    ax_a.set_xlim(0, 200)
    ax_a.set_ylim(0, 1.03)
    ax_a.set_xlabel('injected |shift| (ms)', labelpad=1.5)
    ax_a.set_ylabel('flagged fraction', labelpad=1.5)
    _style_ax(ax_a)

    row = next(r for r in eval_rows
               if r['model'] == 'ours' and r['head'] == 'logit' and r['dataset'] == 'all')
    p, y_true = lr._predict(head, feat_test)
    order = np.argsort(-p)
    hits = (y_true[order] == 1).astype(float)
    tpr = np.r_[0.0, np.cumsum(hits) / hits.sum()]
    fpr = np.r_[0.0, np.cumsum(1.0 - hits) / (1.0 - hits).sum()]
    ax_b = fig.add_subplot(gs[0, 1])
    chance = np.logspace(-4, 0, 100)
    ax_b.plot(chance, chance, **GUIDE, label='Chance')
    keep = fpr > 0
    ax_b.plot(fpr[keep], tpr[keep], color=PAL['left'], lw=1.15)
    op_fpr, op_tpr = float(row['fpr']), float(row['tpr'])
    ax_b.plot(op_fpr, op_tpr, 'o', ms=4.0, mfc='white', mec=PAL['right'], mew=1.15, zorder=5)
    ax_b.annotate(
        f"Operating point\nP(desync) ≥ 0.5\nTPR {op_tpr:.1%}, FPR {op_fpr:.1%}",
        xy=(op_fpr, op_tpr), xytext=(0.0015, 0.78),
        ha='left', va='top', fontsize=FS_LEGEND, color=PAL['ink'],
        linespacing=1.2,
        arrowprops=dict(arrowstyle='-|>', color=PAL['muted'], lw=0.6,
                        shrinkA=2.0, shrinkB=2.5),
        zorder=8,
    )
    ax_b.set_xscale('log')
    ax_b.set_xlim(1e-4, 1)
    ax_b.set_ylim(0, 1.03)
    ax_b.set_xticks([1e-4, 1e-3, 1e-2, 0.1, 1])
    ax_b.set_xticklabels([r'$10^{-4}$', r'$10^{-3}$', r'$10^{-2}$', '0.1', '1'])
    ax_b.set_xlabel('false-positive rate (log)', labelpad=1.5)
    ax_b.set_ylabel('true-positive rate', labelpad=1.5)
    _style_ax(ax_b)

    ax_c = fig.add_subplot(gs[0, 2])
    ax_c.plot([0, 1], [0, 1], **GUIDE)
    xs, ys, _, lo, hi = lr._reliability_bins(p, y_true, bins=10, balanced=True)
    cal = lr._calibration_metrics(p, y_true, bins=10, balanced=True)
    ax_c.errorbar(xs, ys, yerr=[ys - lo, hi - ys], color=PAL['left'], marker='s',
                  ms=2.7, lw=1.05, elinewidth=0.75, capsize=1.6, capthick=0.65,
                  zorder=4)
    ax_c.set_xlim(0, 1)
    ax_c.set_ylim(0, 1.03)
    ax_c.set_xlabel('predicted P(desync)', labelpad=1.5)
    ax_c.set_ylabel('observed desync fraction', labelpad=1.5)
    _style_ax(ax_c)
    _badge(ax_c,
           f"n = {len(y_true):,} (50% prior)\n"
           f"Brier = {cal['brier']:.3f}\n"
           f"ECE = {cal['ece']:.3f}",
           loc='br', fontsize=5.0)

    _place_titles(fig, [
        ([ax_a], '(a) Desync detection', ax_a, 3.5, {}),
        ([ax_b], f"(b) Test ROC (AUROC {float(row['auroc']):.3f})", ax_b, 3.5, {}),
        ([ax_c], '(c) Calibration reliability', ax_c, 3.5, {}),
    ])
    _save_pdf(fig, out_dir / 'fig_lr_heldout.pdf')


# ---------------------------------------------------------------------------
# Figures 16, 17 & 18: L/R audit application & representative examples
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Combined L/R audit figure: before/after P(desync) + correction histograms
# ---------------------------------------------------------------------------

def render_lr_audit(audit_dir, out_dir):
    fig = plt.figure(figsize=(TEXTWIDTH, 3.48))
    gs = fig.add_gridspec(
        2, 4, width_ratios=[1.0, 1.0, 1.0, 0.040],
        left=0.078, right=0.928, top=0.91, bottom=0.105,
        hspace=0.46, wspace=0.23)
    cax = fig.add_subplot(gs[:, 3])

    ticks_p = [1e-6, 1e-4, 1e-2, 0.5, 0.99, 0.9999, 1 - 1e-6]
    tick_pos = lr.logit10(ticks_p)
    tick_lab = [r'$10^{-6}$', r'$10^{-4}$', '0.01', '0.5', '0.99', '0.9999', '1']

    limit = 1410
    bins = np.arange(-limit, limit + 1, 60)
    hist_axes = []
    hist_max = 0.0
    sc = None
    title_items = []

    for i, ds in enumerate(('imbalansense', 'gaitvibe', 'wipperman')):
        doc = json.loads((audit_dir / ds / f'{ds}_alignment.json').read_text())

        # Top row (a-c): before/after P(desync)
        ax_top = fig.add_subplot(gs[0, i])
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
        before, after, corr = np.asarray(before), np.asarray(after), np.asarray(corr)
        sc = ax_top.scatter(lr.logit10(before), lr.logit10(after),
                            c=np.clip(corr, 0, 1000), cmap=CORR_CMAP,
                            s=5.5, alpha=0.30, linewidths=0,
                            vmin=0, vmax=1000, zorder=3)
        ax_top.plot([-6.6, 6.6], [-6.6, 6.6], **GUIDE, zorder=1)
        ax_top.axvline(0, **THRESH, zorder=2)
        ax_top.axhline(0, **THRESH, zorder=2)
        ax_top.set_xlim(-6.6, 6.6)
        ax_top.set_ylim(-6.6, 6.6)
        ax_top.set_xticks(tick_pos)
        ax_top.set_yticks(tick_pos)
        ax_top.set_xticklabels(tick_lab, rotation=42, ha='right', fontsize=FS_TICK)
        ax_top.set_yticklabels(tick_lab if i == 0 else [], fontsize=FS_TICK)
        ax_top.set_xlabel('P(desync) before', labelpad=1.5)
        if i == 0:
            ax_top.set_ylabel('P(desync) after', labelpad=1.5)
        _style_ax(ax_top)
        title_items.append(([ax_top],
                            [(f"({'abc'[i]}) ", 'rm'), (common.LR_NAMES[ds], 'sc')],
                            ax_top, 3.5, {}))
        fb = float(np.mean(before >= 0.5))
        fa = float(np.mean(after >= 0.5))
        _badge(ax_top,
               f"n={len(before)}\nflagged {fb:.1%}→{fa:.1%}\n"
               f"med {common.fmt_p(float(np.median(before)))}→{common.fmt_p(float(np.median(after)))}",
               loc='tl', fontsize=FS_BADGE)

        # Bottom row (d-f): correction histograms
        ax_bot = fig.add_subplot(gs[1, i])
        hist_axes.append(ax_bot)
        vals = np.array([float(e['correction_ms']) for e in doc['takes'].values()
                         if common.finite(e.get('correction_ms')) is not None])
        counts, edges, patches = ax_bot.hist(vals, bins=bins, alpha=1.0,
                                             edgecolor='white', linewidth=0.18,
                                             zorder=3)
        hist_max = max(hist_max, float(counts.max()) if counts.size else 0.0)
        centers = 0.5 * (edges[:-1] + edges[1:])
        for patch, center in zip(patches, centers):
            patch.set_facecolor(CORR_CMAP(np.clip(abs(center), 0, 1000) / 1000))
        ax_bot.set_axisbelow(True)
        ax_bot.axvline(0, **ZERO, zorder=0)
        ax_bot.set_yscale('log')
        ax_bot.set_xlim(-limit - 30, limit + 30)
        ax_bot.set_xticks([-1000, -500, 0, 500, 1000])
        ax_bot.set_xlabel('correction (ms)', labelpad=1.5)
        if i == 0:
            ax_bot.set_ylabel('recordings (log)', labelpad=1.5)
        else:
            ax_bot.tick_params(labelleft=False)
        _style_ax(ax_bot)
        s30 = float(np.mean(np.abs(vals) >= 30))
        s100 = float(np.mean(np.abs(vals) >= 100))
        beyond = int(np.sum(np.abs(vals) > limit))
        _badge(ax_bot,
               f"n={len(vals)} · med {common.fmt_signed(float(np.median(vals)))} ms\n"
               f"|c|≥30 ms: {s30:.1%} · |c|≥100: {s100:.1%}\n"
               f">|{limit}| ms: {beyond}",
               loc='tr', fontsize=FS_BADGE)

    for ax in hist_axes:
        ax.set_ylim(0.7, max(1.0, hist_max * 25.0))

    sm = ScalarMappable(norm=Normalize(0, 1000), cmap=CORR_CMAP)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label('|correction| (ms), capped at 1000', fontsize=FS_CBAR, labelpad=2.5)
    cb.ax.tick_params(labelsize=FS_LEGEND, length=1.8, width=0.45)
    cb.outline.set_linewidth(0.45)
    cb.outline.set_edgecolor(PAL['spine'])

    _place_titles(fig, title_items)
    _save_pdf(fig, out_dir / 'fig_lr_audit.pdf')


def render_lr_examples(audit_dir, out_dir):
    cases = [
        ('imbalansense', 'user21-heavy2-vr',
         [('(a) ', 'rm'), ('ImbalanSense', 'sc'), (' ', 'rm'), ('user21-heavy2-vr', 'tt')],
         '(b) Score vs shift (−140 ms)'),
        ('gaitvibe', 'P4/toe_walk',
         [('(c) ', 'rm'), ('GaitVibe', 'sc'), (' ', 'rm'), ('P4/toe_walk', 'tt')],
         '(d) Score vs shift (+60 ms)'),
    ]

    fig = plt.figure(figsize=(TEXTWIDTH, 3.15))
    outer = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.0],
                             left=0.072, right=0.992, top=0.885, bottom=0.105,
                             hspace=0.34, wspace=0.26)
    title_items = []

    for row_idx, (ds, take, left_title, right_title) in enumerate(cases):
        doc = json.loads((audit_dir / ds / f'{ds}_alignment.json').read_text())
        entry = doc['takes'][take]
        corr = float(entry['correction_ms'])
        pb = float(entry['p_desync']['before']['logit'])
        pa = float(entry['p_desync']['after']['logit'])
        html_path = (audit_dir / ds / take.split('-')[0] / f'{take}.html'
                     if ds == 'imbalansense'
                     else audit_dir / ds / take.split('/')[0] / f"{take.split('/')[1]}.html")
        data = common.first_plot(html_path)

        lx, ly = lr._xy(lr._trace(data, 'left'))
        rx, ry = lr._xy(lr._trace(data, 'right'))
        mx, my = lr._xy(lr._trace(data, 'right (moved)'))
        score = lr._trace(data, 'diagnostic mean')

        grad = np.gradient(ly, lx)
        onset = np.where(lx > 1.0)[0]
        idx = int(onset[np.nanargmax(grad[onset])])
        t0 = float(lx[idx])
        win = (max(0.0, t0 - 3.0), t0 + 3.0)
        ymax = max(float(np.nanmax(ly)), float(np.nanmax(ry)), float(np.nanmax(my))) * 1.24

        sub = outer[row_idx, 0].subgridspec(2, 1, hspace=0.14)
        ax_b = fig.add_subplot(sub[0, 0])
        ax_a = fig.add_subplot(sub[1, 0], sharex=ax_b, sharey=ax_b)
        for ax, xr, yr in ((ax_b, rx, ry), (ax_a, mx, my)):
            ax.plot(lx, ly, color=PAL['left'], lw=0.85)
            ax.plot(xr, yr, color=PAL['right'], lw=0.85)
            ax.set_xlim(*win)
            ax.set_ylim(0, ymax)
            ax.set_ylabel('force (N)', labelpad=1.5)
            _style_ax(ax)
        ax_b.tick_params(labelbottom=False)
        ax_a.set_xlabel('time (s)', labelpad=1.5)
        title_items.append(([ax_b, ax_a], left_title, ax_b, 3.5, {'fontsize': FS_TITLE}))
        ax_b.text(0.02, 0.93, 'Before', transform=ax_b.transAxes, va='top',
                  fontsize=FS_LEGEND, color=PAL['muted'])
        ax_a.text(0.02, 0.93, f'After ({common.fmt_signed(corr)} ms)',
                  transform=ax_a.transAxes, va='top', fontsize=FS_LEGEND, color=PAL['muted'])

        ax_s = fig.add_subplot(outer[row_idx, 1])
        sx, sy = lr._xy(score)
        ax_s.axhline(0, **ZERO, zorder=0)
        ax_s.axvline(corr, **THRESH, zorder=1)
        ax_s.plot(sx, sy, color=PAL['left'], lw=1.00, zorder=3)
        y_sel = float(np.interp(corr, sx, sy))
        ax_s.plot(corr, y_sel, 'o', ms=3.8, mfc='white', mec=PAL['right'], mew=1.05, zorder=5)
        ax_s.set_xlim(-2200, 2200)
        ax_s.set_xticks([-2000, -1000, 0, 1000, 2000])
        ax_s.set_ylim(min(-0.36, float(sy.min()) - 0.06), max(0.88, float(sy.max()) + 0.12))
        ax_s.set_xlabel('shift (ms)', labelpad=1.5)
        ax_s.set_ylabel('model score', labelpad=1.5)
        _style_ax(ax_s)
        title_items.append(([ax_s], right_title, ax_s, 3.5, {}))
        _badge(ax_s,
               f"selected {common.fmt_signed(corr)} ms\n"
               f"P(desync): {common.fmt_p(pb)} → {common.fmt_p(pa)}",
               loc='tl' if row_idx == 1 else 'tr', fontsize=FS_BADGE)

    top_handles = [
        Line2D([], [], color=PAL['left'], lw=1.0, label='Left insole'),
        Line2D([], [], color=PAL['right'], lw=1.0, label='Right insole'),
    ]
    fig.legend(handles=top_handles, loc='upper right',
               bbox_to_anchor=(0.992, 0.985), frameon=False, ncol=2,
               fontsize=FS_LEGEND, handletextpad=0.35, columnspacing=0.9)

    _place_titles(fig, title_items)
    _save_pdf(fig, out_dir / 'fig_lr_examples.pdf')


def render_all(audit_dir, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    apply_ms_style()
    render_dataset_figures(audit_dir, out_dir)
    render_force_validation(audit_dir, out_dir)
    render_breakpoints(audit_dir, out_dir)
    render_prism_take(audit_dir, out_dir)
    render_whip_modes(audit_dir, out_dir)
    render_lr_training(audit_dir, out_dir)
    render_lr_heldout(audit_dir, out_dir)
    render_lr_audit(audit_dir, out_dir)
    render_lr_examples(audit_dir, out_dir)


def main():
    parser = argparse.ArgumentParser(
        description='Render publication-grade vector PDF figures for the manuscript.')
    parser.add_argument('--audit-dir', type=Path, default=DEFAULT_AUDIT)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    render_all(args.audit_dir.resolve(), args.out.resolve())


if __name__ == '__main__':
    main()
