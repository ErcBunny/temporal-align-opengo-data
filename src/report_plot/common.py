"""Shared plotting style, colours, formatting and data access for the report figures."""

import base64
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

C = {
    'left': '#2E5D7A',
    'right': '#B5651D',
    'val': '#4F6B4F',
    'ref': '#2E5D7A',
    'lr': '#B5651D',
    'ncc': '#2E5D7A',
    'rms': '#B5651D',
    'ink': '#1E1C19',
    'muted': '#6E675D',
    'grid': '#CFC6B7',
    'test': '#6A5A7A',
}

# One style per role: guides (identity, chance), zero lines, decision thresholds.
GUIDE = dict(color='#B9AFA0', lw=0.8, ls=(0, (4, 3)))
ZERO = dict(color=C['grid'], lw=0.8)
THRESH = dict(color=C['ink'], lw=0.9, ls=(0, (4, 3)))
# White reads on the viridis field but disappears on the legend's white frame;
# the legend swatch alone gets a thin dark outline.
BOX_EFFECT = [pe.Stroke(linewidth=2.2, foreground=(0, 0, 0, 0.7)), pe.Normal()]

CORR_CMAP = LinearSegmentedColormap.from_list(
    'viridis_green', plt.cm.viridis(np.linspace(0.0, 0.82, 256)))

LR_NAMES = {
    'imbalansense': 'ImbalanSense',
    'gaitvibe': 'GaitVibe',
    'wipperman': 'Wipperman',
}

POINT_ALPHA = 0.33


def apply_style():
    """Install the shared matplotlib style used by every report figure."""
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 8.5,
        'axes.titlesize': 9.5,
        'axes.labelsize': 8.8,
        'xtick.labelsize': 7.4,
        'ytick.labelsize': 7.4,
        'legend.fontsize': 7.4,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': True,
        'grid.color': '#e8e4dc',
        'grid.linewidth': 0.55,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'savefig.facecolor': 'white',
        'savefig.dpi': 200,
    })


def finite(value):
    """``value`` as a finite float, or None when missing, non-numeric or non-finite."""
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def fmt_signed(value, spec='+.0f'):
    return f'{value:{spec}}'.replace('-', '−')


def fmt_p(p):
    if p is None:
        return '—'
    if p < 1e-3:
        return f'{p:.1e}'
    if p < 0.1:
        return f'{p:.3f}'
    return f'{p:.2f}'


def marker_style(n):
    """Marker size and alpha for a scatter panel with ``n`` points."""
    if n >= 1500:
        return 4.0, POINT_ALPHA
    if n >= 250:
        return 6.5, POINT_ALPHA
    if n >= 50:
        return 10.0, POINT_ALPHA
    return 18.0, POINT_ALPHA


def style_panel(ax, title):
    if len(title) > 34 and ' · ' in title:
        head, tail = title.split(' · ', 1)
        title = f'{head}\n{tail}'
    ax.set_title(title, loc='left', pad=3)
    ax.tick_params(length=2.5, width=0.6)
    for spine in ax.spines.values():
        spine.set_linewidth(0.7)
        spine.set_color('#B9AFA0')


def add_stats(ax, text, fontsize=6.4):
    ax.text(0.035, 0.965, text, transform=ax.transAxes, va='top', ha='left',
            fontsize=fontsize, color=C['ink'],
            bbox=dict(boxstyle='round,pad=0.22', fc='white', ec='#ded7ca',
                      alpha=0.92, linewidth=0.6))


def compact_stats(pairs, ndigits, lower_is_better=False):
    arr = np.asarray([p[:2] for p in pairs], float)
    if len(arr) == 0:
        return 'n=0'
    med = np.median(arr, axis=0)
    if lower_is_better:
        improved = int(np.sum(arr[:, 1] < arr[:, 0]))
    else:
        improved = int(np.sum(arr[:, 1] > arr[:, 0]))
    return (f'n={len(arr)}  median {med[0]:.{ndigits}f}→{med[1]:.{ndigits}f}  '
            f'improved {improved}/{len(arr)}')


def save(fig, path, tight=True):
    """Save ``fig`` to ``path`` and close it."""
    if tight:
        fig.savefig(path, bbox_inches='tight')
    else:
        fig.savefig(path)
    plt.close(fig)
    print('wrote', path, flush=True)


def decode_plotly(obj):
    """Decode plotly's base64 binary arrays inside a serialized figure."""
    if isinstance(obj, dict):
        if 'bdata' in obj and 'dtype' in obj:
            raw = base64.b64decode(obj['bdata'])
            dtype = {'f4': '<f4', 'f8': '<f8', 'i1': 'i1', 'i2': '<i2',
                     'i4': '<i4', 'u1': 'u1', 'u2': '<u2', 'u4': '<u4'}[obj['dtype']]
            return np.frombuffer(raw, dtype=dtype)
        return {k: decode_plotly(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [decode_plotly(v) for v in obj]
    return obj


def first_plot(path):
    """The first plotly figure's data array in an audit HTML page."""
    text = Path(path).read_text(errors='ignore')
    i = text.find('Plotly.newPlot(')
    if i < 0:
        raise ValueError(f'no Plotly plot in {path}')
    j = text.find('[', i)
    if j < 0:
        raise ValueError(f'malformed Plotly plot in {path}')
    decoder = json.JSONDecoder()
    data, _ = decoder.raw_decode(text, j)
    return decode_plotly(data)