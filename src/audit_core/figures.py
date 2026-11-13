"""The take pages' figures: colors and labels, curves (line()), the notes and subtitles of the shared
subplots, and render_plotly(), which draws the panels an audit's build_panels() returns (subplot groups
on one time axis, the wide correction-search rows with their heatmaps)."""

import json
import re

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from . import params as P
from .inertial import acceleration_description
from .sigproc import FOOT_CHANNEL_SYMBOLS

# The views of a page's view toggle (off, on): the sensor curves as released, or as the breakpoint search,
# the correction, NCC and residual use them (line(view=...), toolbar(view_toggle=...); display.curves).
VIEWS = ('released', 'aligned')

# The plotly default colorway; INK is the default template's text color.
C0, C1, C2, C3, C4, C5 = '#636EFA', '#EF553B', '#00CC96', '#AB63FA', '#FFA15A', '#19D3F3'
INK, GRAY = '#2A3F5F', '#808080'
# Per pair (and the force sum) its label and color; each audit adds its own sites (and the colors of its
# other curves) to these.
PAIR_LABELS = {'L_Foot': 'L foot', 'R_Foot': 'R foot'}
PAIR_COLORS = {'L_Foot': C0, 'R_Foot': C1, 'Force': C2}
# Comparison subplots: the sensor under test, the reference, and the sensor after the correction.
# Difference and NCC delta subplots: a pair as released in the light version of its color
# (released()), corrected in the color itself.
SENSOR_COLOR, REFERENCE_COLOR, CORRECTED_COLOR = C0, C1, C2
# The Newton check's references, in the order of NEWTON_REFS.
NEWTON_COLORS = [REFERENCE_COLOR, C3]
# Breakpoint search curves, by depth: the pair color mixed with white, lighter = later split test.
DEPTH_WEIGHTS = [1, 0.6, 0.35, 0.2]
# Correction search heatmap (NCC minus its maximum) and its contours, from the highest level down.
NCC_COLORSCALE = 'Viridis'
HEATMAP_GRID_COLOR = 'rgba(255,255,255,0.35)'
CONTOUR_COLORS = ['red', 'orange', 'white', 'lightgray']
CONTOUR_NAMES = ['red', 'orange', 'white', 'light gray']
ELLIPSE_COLOR = 'cyan'
FINE_WINDOW_COLOR = 'magenta'
# The short label of each Newton check reference (NEWTON_REFS); each audit adds its own.
NEWTON_LABELS = {}


def channel_note(nccs):
    """The per-channel NCCs of a foot (channel_nccs()) for its correction note."""
    return ' · ' + ', '.join(f'{FOOT_CHANNEL_SYMBOLS[c]} {a:.3f} → {b:.3f}' for c, (a, b) in nccs.items())


def with_breaks(x, y, segs):
    """x and y (per sensor frame) with a NaN between segments, so a line through them breaks there."""
    xs, ys = [], []
    for k, (a, b) in enumerate(segs):
        if k:
            xs.append(np.full(1, np.nan))
            ys.append(np.full((1,) + y.shape[1:], np.nan))
        xs.append(x[a:b])
        ys.append(y[a:b])
    return np.concatenate(xs), np.concatenate(ys)


def coarse_steps_text(step='coarse_step', sites='Xsens sites'):
    """'rates every R ppm (Xsens sites S) and offsets every O ms': the coarse steps of the search grids
    (``step``: or their fine_step); ``sites``: what the audit's sites are called."""
    feet, site_step = getattr(P.CORR_RATES_PPM, step), getattr(P.SITE_RATES_PPM, step) if P.XSENS_SITES else None
    site = f' ({sites} {site_step:g})' if site_step is not None and site_step != feet else ''
    return f'rates every {feet:g} ppm{site} and offsets every {getattr(P.CORR_OFFSETS_MS, step):g} ms'


def fine_steps_text(sites='Xsens sites'):
    """coarse_steps_text() of the fine steps."""
    text = coarse_steps_text('fine_step', sites)
    if P.RATE_REFINEMENT['enabled']:
        text = 'initial ' + text + '; sparse rate plateaus are adaptively refined'
    return text


def smoothed_like_omc():
    """How the sensor curves the breakpoint search, the correction, the NCC and the residual use are smoothed,
    in an audit against OMC (methods.match_omc: as the OMC acc, sigproc.match_omc())."""
    n = P.OMC_CENTRAL_DIFFS
    smoothing = (f'smoothed like OMC ({P.OMC_LP_HZ:g} Hz filtfilt + central-difference smoothing, x{n} for the acc, '
                 'x1 for the angular velocity)' if P.MATCH_OMC else 'unfiltered')
    return smoothing + '; insole acc: ' + acceleration_description()


def depth_color(name, depth):
    """The pair's color, lighter for deeper split tests."""
    w = DEPTH_WEIGHTS[min(depth, len(DEPTH_WEIGHTS)) - 1]
    rgb = [int(PAIR_COLORS[name][i:i + 2], 16) for i in (1, 3, 5)]
    return '#' + ''.join(f'{round(255 - w * (255 - c)):02X}' for c in rgb)


def released(name):
    """The light version of a pair's color, for its curve as released (the corrected one is dark)."""
    return depth_color(name, 3)


def plot_array(values):
    """A float32 display copy with nonfinite samples represented as gaps.

    Breakpoint costs use -inf for invalid split candidates. Sending infinity
    in Plotly's typed arrays makes a WebGL line disappear, including its finite
    portions. NaN marks a gap instead; never mutate the estimation arrays.
    """
    out = np.array(values, dtype=np.float32, copy=True)
    out[~np.isfinite(out)] = np.nan
    return out


def display_curve(x, y, max_points=None):
    """A display-only decimation of one page curve; never used for fitting, metrics or reports.

    Finite runs are decimated separately (a NaN gap stays a gap). Each run keeps its first and
    last sample and the min/max sample of each bin, so spikes survive; the total stays near
    ``max_points``. Callers embed the result in the page, not in any estimation array.
    """
    x, y = np.asarray(x), np.asarray(y)
    if max_points is None or max_points <= 0 or len(y) <= max_points or y.ndim != 1:
        return x, y
    index = np.flatnonzero(np.isfinite(y))
    if not len(index):
        return x, y
    runs = np.split(index, np.flatnonzero(np.diff(index) > 1) + 1)
    total = sum(len(r) for r in runs)
    out_x, out_y = [], []
    for k, run in enumerate(runs):
        budget = max(2, int(max_points * len(run) / total))
        if len(run) <= budget:
            chosen = run
        else:
            bins = max(1, budget // 2)
            edges = np.linspace(0, len(run), bins + 1).astype(int)
            keep = {int(run[0]), int(run[-1])}
            for a, b in zip(edges[:-1], edges[1:]):
                if b <= a:
                    continue
                part = run[a:b]
                values = y[part]
                keep.add(int(part[np.argmin(values)]))
                keep.add(int(part[np.argmax(values)]))
            chosen = np.array(sorted(keep), dtype=int)
        out_x.extend(x[chosen])
        out_y.extend(y[chosen])
        if k + 1 < len(runs):
            out_x.append((x[run[-1]] + x[runs[k + 1][0]]) / 2)
            out_y.append(np.nan)
    return np.asarray(out_x), np.asarray(out_y)


def line(x, y, label, color, width=1, group=None, showlegend=True, dash=None, hover=True, ends=False, view=None):
    """A curve; curves sharing a legend ``group`` show / hide together (one legend entry). ``hover``: False for
    a curve over a heatmap, whose cells the cursor should report instead. ``ends``: a marker on its first and
    last finite point (where the stream starts and stops). ``view``: one of VIEWS, the curve shown only in
    that view of the page's view toggle (toolbar()); None: in both."""
    return dict(x=x, y=y, label=label, color=color, width=width, group=group, showlegend=showlegend, dash=dash,
                hover=hover, ends=ends, view=view)


def view_lines(x, y, aligned, label, color, aligned_label=None, **kw):
    """A curve as released (``y``) and as used for alignment (``aligned``, on the same x; its legend label
    ``aligned_label``, default ``label``): one line per view of the page's curves toggle (VIEWS). Without the
    toggle the page keeps the one as released (render_plotly())."""
    return [line(x, y, label, color, view=VIEWS[0], **kw),
            line(x, aligned, aligned_label or label, color, view=VIEWS[1], **kw)]


def corrected_views(corr, y, aligned, label, color, **kw):
    """view_lines() of a sensor series (per sensor frame, as released and as used for alignment) at its
    corrected times corr['tau'], broken between the segments corr['segs'] (with_breaks())."""
    x, ys = with_breaks(corr['tau'], np.stack([y, aligned], -1), corr['segs'])
    return view_lines(x, ys[..., 0], ys[..., 1], label, color, **kw)


def correction_note(r):
    """One line on a pair's correction, shown in its subplot: per segment its offset at its centre and its
    rate (* an inactive segment, which has none), NCC as released -> corrected."""
    def segment(d, c, rate):
        return f'{d:.1f} ms @ {c:.1f} s' + (f', {rate:.0f} ppm' if np.isfinite(rate) else '*')
    segs = ' | '.join(segment(*v) for v in zip(r['offsets'], r['centres'], r['rates']))
    return f'{segs} · NCC {r["ncc"][0]:.3f} → {r["ncc"][1]:.3f} · margin {r["margin"]:.2f}'


BREAKPOINT_SUBTITLE = 'one curve per split test, lighter = later; filled dot: breakpoint, hollow: best split rejected'
CHECK_SUBTITLE = 'after correction: the same search at the corrected times; filled dot: a step the correction missed'


def fitted_on():
    """'|acc| + |ω|': the channels a foot is fitted on (FOOT_CHANNELS)."""
    return ' + '.join(FOOT_CHANNEL_SYMBOLS[c] for c in P.FOOT_CHANNELS)


def ncc_delta_subtitle(released='as released'):
    """The NCC delta subplot's subtitle; ``released``: what the light curves are."""
    return (f'light: {released}, dark: corrected; {P.NCC_WIN_S:g} s windows every {P.NCC_STEP_S:g} s, shift search '
            f'±{P.NCC_MAXLAG_S:g} s, {P.NCC_LP_HZ:g} Hz low-pass')


def search_subtitles(levels, steps):
    """The correction search's title: per segment ΔNCC over the rate x offset grid, ``levels`` its contours,
    ``steps`` its coarse steps (coarse_steps_text())."""
    return ('Correction search: NCC of each segment over the rate x offset grid',
            f'color: ΔNCC = NCC minus each layer’s own maximum (clipped at -{P.SEARCH_NCC_RANGE:g}); lines: the segment\'s '
            'offset / rate',
            f'{steps}; dotted magenta box: the fine search',
            'contours at ΔNCC = ' + ', '.join(f'-{v:g} ({c})' for v, c in zip(levels, CONTOUR_NAMES))
            + f'; dashed cyan when available: the peak ellipse at -{P.RATE_PLATEAU_TOL:g}')


GAP_IN_GROUP_PX = 10         # between the subplots of one group (each group starts with a title)
TITLE_LINE_PX = 17           # per subplot-title line
TITLE_WRAP_CHARS = 150       # a subplot-title line longer than this wraps (plotly cuts it off at the page's edge)
TICK_LABELS_PX = 20          # below a subplot with x tick labels
LABEL_ROW_PX = 18            # one row of the labels at the top of a subplot
X_TITLE_PX = 22              # below a subplot with an x axis title
# x domains (fraction of the width) of a panel on the time axis and of a wide one (its own x axis, its
# colorbar right of it), as first drawn; WIDE_JS then keeps COLORBAR_SPACE_PX right of a wide one
COLUMN_DOMAINS = {None: (0, 1), 'wide': (0, 0.92)}
# Background of each subplot group (light tints of the template background, gridlines stay white).
GROUP_BG = ['#E3ECF8', '#FBEFE1', '#E6F4EA', '#F1E8F6', '#F9E6E6', '#EDEDED']

# Dataset styles are installed when a run selects its configuration, never at
# import time. Keep defaults independent of any previously selected dataset.
DEFAULT_GROUP_BG = tuple(GROUP_BG)
_DEFAULT_PAIR_LABELS = dict(PAIR_LABELS)
_DEFAULT_PAIR_COLORS = dict(PAIR_COLORS)


def apply_style(*, pair_labels=None, pair_colors=None, newton_labels=None, groups=None):
    """Select dataset metadata without retaining labels or colors from another run."""
    PAIR_LABELS.clear()
    PAIR_LABELS.update(_DEFAULT_PAIR_LABELS | (pair_labels or {}))
    PAIR_COLORS.clear()
    PAIR_COLORS.update(_DEFAULT_PAIR_COLORS | (pair_colors or {}))
    NEWTON_LABELS.clear()
    NEWTON_LABELS.update(newton_labels or {})
    GROUP_BG[:] = DEFAULT_GROUP_BG if groups is None else [DEFAULT_GROUP_BG[k] for k in groups]


# The cursor: a line with the values of every curve at that time. Each subplot has its own x axis
# (matched to the others), so both stay in the subplot under the cursor.
CURSOR_SPIKES = dict(showspikes=True, spikemode='across', spikesnap='cursor', spikethickness=1,
                     spikedash='solid', spikecolor=GRAY)

# Plotly's autorange (a double-click's autosize) counts shapes, so a reference line such as NCC delta
# = 1 would always stay in range. For the axes with reference lines, an autorange is redone over the
# curves in view only.
AUTORANGE_WITHOUT_REFS_JS = '''
(function () {
  var gd = document.getElementById('{plot_id}'), axes = REF_AXES, busy = false;
  gd.on('plotly_relayout', function (ev) {
    if (busy) return;
    var upd = {};
    axes.forEach(function (k) {
      if (ev[k + '.autorange'] !== true) return;
      var lo = Infinity, hi = -Infinity;
      gd._fullData.forEach(function (tr) {
        if (tr.visible !== true || 'yaxis' + tr.yaxis.slice(1) !== k) return;
        var r = gd._fullLayout['xaxis' + tr.xaxis.slice(1)].range;
        var x0 = Math.min(r[0], r[1]), x1 = Math.max(r[0], r[1]);
        for (var i = 0; i < tr.x.length; i++) {
          var y = tr.y[i];
          if (tr.x[i] >= x0 && tr.x[i] <= x1 && y === y && y !== null) { lo = Math.min(lo, y); hi = Math.max(hi, y); }
        }
      });
      if (lo < hi) upd[k + '.range'] = [lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo)];
    });
    if (!Object.keys(upd).length) return;
    busy = true;
    Plotly.relayout(gd, upd).then(function () { busy = false; }, function () { busy = false; });
  });
})();
'''


def axis_suffix(k):
    """The suffix of the k-th subplot's (from 1, in the order of the panels) axes and legend in plotly's
    names (xaxis2, y2, legend2, ...)."""
    return k if k > 1 else ''


def autorange_script(panels):
    """The page script that keeps reference lines out of the autorange of their y axes."""
    axes = [f'yaxis{axis_suffix(r)}' for r, p in enumerate(panels, 1) if p['hlines']]
    return AUTORANGE_WITHOUT_REFS_JS.replace('REF_AXES', json.dumps(axes))


# Plotly places subplots by fractions of the width, so on a narrow page the space right of a wide panel
# shrinks under its colorbar. After every draw (also on resize) the wide panels end COLORBAR_SPACE_PX
# short of the right edge, the colorbars just right of them.
WIDE_JS = '''
(function () {
  var gd = document.getElementById('{plot_id}'), axes = WIDE_AXES, maps = HEATMAPS, busy = false;
  function fit() {
    var size = gd._fullLayout && gd._fullLayout._size;
    if (busy || !size) return;
    var w = size.w, a = Math.max(0.5, 1 - SPACE_PX / w), upd = {};
    if (Math.abs(gd._fullLayout[axes[0]].domain[1] - a) < 1e-4) return;
    axes.forEach(function (k) { upd[k + '.domain'] = [0, a]; });
    busy = true;
    Plotly.update(gd, {'colorbar.x': a + 8 / w}, upd, maps).then(function () { busy = false; },
                                                                   function () { busy = false; });
  }
  gd.on('plotly_afterplot', fit);
  fit();
})();
'''


def wide_script(panels, fig):
    """The page script (WIDE_JS) of a figure with wide panels: their x axes and the heatmaps (trace indices,
    for their colorbars); empty without wide panels."""
    axes = [f'xaxis{axis_suffix(k + 1)}' for k, p in enumerate(panels) if p['col'] == 'wide']
    if not axes:
        return ''
    maps = [i for i, tr in enumerate(fig.data) if tr.type == 'heatmap']
    return (WIDE_JS.replace('WIDE_AXES', json.dumps(axes)).replace('HEATMAPS', json.dumps(maps))
            .replace('SPACE_PX', str(P.COLORBAR_SPACE_PX)))


def cell_edges(v):
    """The edges of the cells of a heatmap with cell centres ``v`` (increasing, not necessarily even), as
    plotly draws them: halfway between neighbours, the ends half a cell out."""
    v = np.asarray(v, float)
    mid = (v[1:] + v[:-1]) / 2
    return np.concatenate([[2 * v[0] - mid[0]], mid, [2 * v[-1] - mid[-1]]])


def heatmap_items(hm, suffix, top, length, right, group):
    """The traces of a panel's heatmap ``hm`` (search_heatmap()) on the axes with ``suffix``: per layer, bottom
    to top, the heatmap (unsmoothed: a cell per grid point) and a line on every cell edge over it; then the
    contours of the top layer, each with a legend entry. One colorbar, from ``top`` down ``length`` (fractions
    of the plot height), just right of ``right`` (the panel's right edge, a fraction of the width). Hovering a
    cell shows its own rate, offset and NCC: a lower layer is left out (no color, no hover) under the top
    one, as plotly would report the first layer where they overlap."""
    def bricks(g, hole):
        """Layer g as bricks (x, y edges; z, customdata per brick: NCC, rate, offset): its cells, those cut
        by the edges of ``hole`` (x0, x1, y0, y1) split there and the parts inside it NaN."""
        ex, ey = cell_edges(g['x']), cell_edges(g['y'])
        xe, ye = ex, ey
        if hole:
            xe = np.unique(np.concatenate([ex, [v for v in hole[:2] if ex[0] < v < ex[-1]]]))
            ye = np.unique(np.concatenate([ey, [v for v in hole[2:] if ey[0] < v < ey[-1]]]))
        xm, ym = (xe[1:] + xe[:-1]) / 2, (ye[1:] + ye[:-1]) / 2
        ci, ri = np.searchsorted(ex, xm) - 1, np.searchsorted(ey, ym) - 1
        z, ncc = g['z'][np.ix_(ri, ci)].astype(float), g['ncc'][np.ix_(ri, ci)].astype(float)
        if hole:
            inside = (((ym > hole[2]) & (ym < hole[3]))[:, None] & ((xm > hole[0]) & (xm < hole[1]))[None, :])
            z[inside] = ncc[inside] = np.nan
        X, Y = np.meshgrid(np.asarray(g['x'])[ci], np.asarray(g['y'])[ri])
        return xe, ye, z, np.dstack([ncc, X, Y])

    def edge_lines(ex, ey, hole):
        """The cell edges ex (vertical lines) and ey (horizontal), each a segment separated by NaN, left out
        inside ``hole`` (x0, x1, y0, y1: the top layer, which plotly draws under every line) if given."""
        x0, x1, y0, y1 = hole if hole else (np.inf, -np.inf, np.inf, -np.inf)
        gx, gy = [], []
        for along, ends, lo, hi, cut0, cut1, xs, ys in ((ex, ey, x0, x1, y0, y1, gx, gy),
                                                        (ey, ex, y0, y1, x0, x1, gy, gx)):
            for v in along:
                spans = ([(ends[0], cut0), (cut1, ends[-1])] if lo < v < hi else [(ends[0], ends[-1])])
                for a, b in spans:
                    if a < b:
                        xs += [v, v, np.nan]
                        ys += [a, b, np.nan]
        return gx, gy

    upper = hm['layers'][-1]
    hole = (*cell_edges(upper['x'])[[0, -1]], *cell_edges(upper['y'])[[0, -1]]) if len(hm['layers']) > 1 else None
    traces = []
    for k, g in enumerate(hm['layers']):
        lower = k < len(hm['layers']) - 1
        xe, ye, z, cd = bricks(g, hole if lower else None)
        traces.append(go.Heatmap(x=xe, y=ye, z=z, customdata=cd, zmin=hm['zmin'], zmax=0, hoverongaps=False,
                                 colorscale=NCC_COLORSCALE, zsmooth=False, showlegend=False, showscale=not lower,
                                 colorbar=dict(x=right + 0.005, xanchor='left', y=top, yanchor='top',
                                               len=length, thickness=10, tickfont=dict(size=9),
                                               tickformat=f'.{P.SEARCH_NCC_DECIMALS}f',
                                               title=dict(text='ΔNCC', side='right', font=dict(size=10))),
                                 hovertemplate=(g['objective'] + '<br>' if g.get('objective') else '') + 'rate %{customdata[1]:.3f} ppm<br>offset %{customdata[2]:.1f} ms<br>'
                                               'NCC %{customdata[0]:.4f}, ΔNCC %{z:.4f}<extra></extra>',
                                 **group, **checks()))
        gx, gy = edge_lines(cell_edges(g['x']), cell_edges(g['y']), hole if lower else None)
        traces.append(go.Scatter(x=gx, y=gy, mode='lines', hoverinfo='skip', showlegend=False,
                                 line=dict(color=HEATMAP_GRID_COLOR, width=0.5), **group, **checks()))
    g = hm['layers'][-1]
    for i, (level, color, name) in enumerate(hm['contours']):
        width, legendgroup = 2 if color == CONTOUR_COLORS[0] else 1, f'contour {i} {suffix}'
        traces.append(go.Contour(x=g['x'], y=g['y'], z=g['z'], showscale=False, showlegend=False, hoverinfo='skip',
                                 contours=dict(start=level, end=level, size=1, coloring='lines'),
                                 line=dict(color=color, width=width, smoothing=0), legendgroup=legendgroup,
                                 colorscale=[[0, color], [1, color]], **group, **checks()))
        # the legend entry (a contour trace has none of its own); a click on it shows / hides the contour. A
        # white line would not show on the legend's white: drawn gray, named white.
        traces.append(go.Scatter(x=[None], y=[None], mode='lines', legendgroup=legendgroup, hoverinfo='skip',
                                 name=name + (' (white)' if color == 'white' else ''),
                                 line=dict(color=GRAY if color == 'white' else color, width=width), **group, **checks()))
    return traces


def search_heatmap(search, j):
    """The heatmap (build_panels()) of segment j's search (correct()), rate across and offset up: its coarse
    grid and, drawn over it, its fine box (an active segment's). Each layer shows NCC minus its own
    maximum (different supports); the
    contours (level, color, legend name) on the top layer (the fine box holds every contour level of an active
    segment, by its construction)."""
    previous = search.get('rate_levels', [[] for _ in search['fine']])[j]
    layers = [search['coarse'][j]] + previous + ([search['fine'][j]] if search['fine'][j] is not None else [])
    levels = [P.RATE_PLATEAU_TOL] + P.SEARCH_CONTOURS
    names = [f'contour: ΔNCC = -{v:g}' + (' (plateau)' if k == 0 else '') for k, v in enumerate(levels)]
    return dict(layers=[dict(x=g['rates'], y=g['offsets'],
                            z=(g['grid'] - np.max(g['grid'][np.isfinite(g['grid'])])).T
                              if np.isfinite(g['grid']).any() else np.full(g['grid'].T.shape, np.nan),
                            ncc=g['grid'].T,
                            objective=('coarse proposal; own maximum' if i == 0 else 'fixed samples; fine maximum'))
                        for i, g in enumerate(layers)],
                zmin=-P.SEARCH_NCC_RANGE, contours=list(zip([-v for v in levels], CONTOUR_COLORS, names)))


def fine_window_marks(search, j):
    """Segment j's search row (correct()): the view its grid opens with (rates, offsets: lowest, highest; None
    for all) and the outline of its fine box (lines, build_panels(): a rectangle around its cells, rate across;
    none without a fine box). The view is each fine window and a coarse step beyond either end, within the
    grid searched, so the boundary to the coarse cells is in view (all of the grid without a fine box).
    Adaptively refined boxes use a local margin instead: 10% of their span or two final rate steps."""
    rv, ov, outline = None, None, []
    (r_step, o_step), box, rates = search['coarse_steps'], search['fine'][j], search['coarse'][j]['rates']
    if box is not None:
        if search.get('rate_levels', [[] for _ in search['fine']])[j]:
            r_step = max(2 * (box['rates'][1] - box['rates'][0]), .1 * np.ptp(box['rates']))
        rv = (max(box['rates'][0] - r_step, rates[0]), min(box['rates'][-1] + r_step, rates[-1]))
    w, offsets = search['offset_windows'][j], search['coarse'][j]['offsets']
    if w is not None:
        ov = (max(w[0] - o_step, offsets[0]), min(w[1] + o_step, offsets[-1]))
    if box is not None:
        (x0, x1), (y0, y1) = cell_edges(box['rates'])[[0, -1]], cell_edges(box['offsets'])[[0, -1]]
        label = (f'fine search [{box["rates"][0]:g}, {box["rates"][-1]:g}] ppm × '
                 f'[{box["offsets"][0]:.1f}, {box["offsets"][-1]:.1f}] ms; '
                 f'rate step {box["rates"][1] - box["rates"][0]:g} ppm')
        outline = [line([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], label, FINE_WINDOW_COLOR, width=1.5, dash='dot',
                        hover=False)]
    return (rv, ov), outline


def fill_search_row(p, r, j):
    """Segment j's search row of the correction ``r`` (correct()) on the wide panel p (build_panels()): the
    grid, rate across and offset up, with the peak ellipse, the fine box and the correction: a horizontal
    line at its offset, a vertical one at its rate (an inactive segment has none; its offset is its search
    shift)."""
    s, e, rate, offset = r['search'], r['ellipses'][j], r['rates'][j], r['offsets'][j]
    p['heatmap'] = search_heatmap(s, j)
    if e:
        p['lines'].append(line(e['y'], e['x'], f'peak ellipse (fitted, at -{P.RATE_PLATEAU_TOL:g})', ELLIPSE_COLOR,
                               width=2, dash='dash', hover=False))
    (p['xlim'], p['ylim']), outline = fine_window_marks(s, j)
    p['lines'] += outline
    # one legend entry for both lines
    label = (f'correction: {rate:.0f} ppm, {offset:.1f} ms' if np.isfinite(rate)
             else f'correction: {offset:.1f} ms (search shift, no rate)')
    p['hlines'].append(dict(y=offset, color=CORRECTED_COLOR, ls='solid', width=1.5, label=label,
                            legendgroup='correction'))
    if np.isfinite(rate):
        p['vlines'].append(dict(x=rate, color=CORRECTED_COLOR, ls='solid', width=1.5, label='',
                                legendgroup='correction'))


def unvalidated(fig):
    """``fig`` rebuilt without plotly's checks of every property set later (layout, traces) unless
    VALIDATE_FIGURES: they cost much of the drawing; the subplot grid (for add_trace(row=, col=)) kept."""
    if P.VALIDATE_FIGURES:
        return fig
    out = go.Figure(fig.to_dict(), _validate=False)
    out._grid_ref, out._grid_str = fig._grid_ref, fig._grid_str
    return out


def checks():
    """The keyword a plotly trace takes to skip its property checks unless VALIDATE_FIGURES."""
    return dict(_validate=P.VALIDATE_FIGURES)


def wrapped(text, width=TITLE_WRAP_CHARS):
    """``text`` (plotly's HTML subset) as lines of at most ``width`` visible characters, broken at spaces outside
    its tags; a tag open at a break (e.g. <i>) is closed there and opened again on the next line."""
    visible = lambda w: len(re.sub(r'<[^>]*>', '', w))
    lines, line = [], []
    for w in re.sub(r'<[^>]*>', lambda t: t[0].replace(' ', '\0'), text).split(' '):
        if line and visible(' '.join(line + [w])) > width:
            lines.append(' '.join(line))
            line = []
        line.append(w)
    lines.append(' '.join(line))
    out, carried = [], []
    for ln in lines:
        ln = ''.join(carried) + ln.replace('\0', ' ')
        stack = []
        for m in re.finditer(r'<(/?)(\w+)[^>]*>', ln):
            if m[1] and stack and stack[-1][0] == m[2]:
                stack.pop()
            elif not m[1] and m[2] != 'br':
                stack.append((m[2], m[0]))
        out.append(ln + ''.join(f'</{name}>' for name, _ in reversed(stack)))
        carried = [tag for _, tag in stack]
    return out


def render_plotly(panels, title=None, view=None, max_points=None):
    """An interactive plotly figure of the panels, a subplot per panel and row: on the shared time axis
    (zoom / pan together; the cursor line and values on), or wide ('col': 'wide': its own x axis, its
    colorbar right of it); each row with its own legend to its right (click an entry to hide it). The
    subplots of one group sit close together on a shared background tint. ``view``: the view (VIEWS) whose
    curves show first, the other's hidden until the toolbar's toggle shows them; None (no toggle): only the
    curves as released (VIEWS[0]) are drawn."""
    heads = panels
    heights = [P.ROW_HEIGHT_PX * h['group_height'] / sum(g['group'] == h['group'] for g in heads) for h in heads]

    def title_lines(p):
        """A title is (code and method, details...): the first line bold, the details smaller and
        grayer; then the row title, bold and smaller, and the panel's note (e.g. its correction), off
        the curves."""
        out = []
        if p['title']:
            out += ([f'<b>{ln}</b>' for ln in wrapped(p['title'][0], TITLE_WRAP_CHARS * 11 // 12)]
                    + [f'<span style="font-size:11px;color:{GRAY}">{ln}</span>' for d in p['title'][1:]
                       for ln in wrapped(d)])
        if p['row_title']:
            out += [f'<span style="font-size:11px"><b>{ln}</b></span>' for ln in wrapped(p['row_title'])]
        if p['note']:
            out += [f'<span style="font-size:11px;color:{INK}">{ln}</span>' for ln in wrapped(p['note'])]
        return out

    titles = ['<br>'.join(title_lines(p)) for p in panels]
    lines = [len(title_lines(h)) for h in heads]
    # a row with x tick labels (and an x title) pushes the next one down
    below = [TICK_LABELS_PX * (h['col'] is not None or bool(h['xlabel'])) + X_TITLE_PX * bool(h['xlabel'])
             for h in heads]
    gaps = [0] + [(TITLE_LINE_PX * k + 12 if k else GAP_IN_GROUP_PX) + below[i] for i, k in enumerate(lines[1:])]
    plot_px = sum(heights) + sum(gaps)
    margin = dict(l=70, r=20, t=(P.FIGURE_TITLE_PX if title else 10) + TITLE_LINE_PX * lines[0], b=50)
    # the subplots, and so the axes, are numbered in the order of the panels
    fig = unvalidated(make_subplots(rows=len(panels), cols=1, vertical_spacing=0, subplot_titles=titles))
    # make_subplots spaces rows evenly; place them by group instead, titles at their row's top.
    tops, bottoms, y = [], [], plot_px
    for h, gap in zip(heights, gaps):
        y -= gap
        tops.append(y / plot_px)
        y -= h
        bottoms.append(max(y / plot_px, 0))
    first_time = next((k for k, p in enumerate(panels) if p['col'] is None), None)
    for k, p in enumerate(panels):
        s = axis_suffix(k + 1)
        fig.layout[f'yaxis{s}'].domain = (bottoms[k], tops[k])
        xaxis, yaxis = fig.layout[f'xaxis{s}'], fig.layout[f'yaxis{s}']
        xaxis.domain = COLUMN_DOMAINS[p['col']]
        # all time axes zoom / pan together; a wide panel has its own
        if p['col'] is None:
            if k != first_time:
                xaxis.matches = f'x{axis_suffix(first_time + 1)}'
            xaxis.update(showticklabels=bool(p['xlabel']), **CURSOR_SPIKES)
        if p['heatmap'] is not None:
            # the heatmap covers the axis grid; heatmap_items() draws its cell edges over it instead
            for axis in (xaxis, yaxis):
                axis.update(showgrid=False, zeroline=False)
        if p['xlabel']:
            xaxis.title.text = p['xlabel']
    titled = iter(tops[k] for k, text in enumerate(titles) if text)
    for ann in fig.layout.annotations:
        if ann.text:
            ann.y = next(titled)
    groups = list(dict.fromkeys(p['group'] for p in panels))
    # Shapes are collected and set once: fig.add_shape / add_vline re-validate the whole layout each time.
    shapes = []
    for r, p in enumerate(panels, 1):
        suffix = axis_suffix(r)
        cell = dict(row=r, col=1)
        shapes.append(dict(type='rect', xref=f'x{suffix} domain', x0=0, x1=1, yref=f'y{suffix} domain', y0=0, y1=1,
                           fillcolor=GROUP_BG[groups.index(p['group']) % len(GROUP_BG)], line=dict(width=0),
                           layer='below'))
        # one legend per row, to its right
        legend = f'legend{suffix}'
        fig.layout[legend] = dict(x=1.01, xanchor='left', y=tops[r - 1], yanchor='top', font=dict(size=10),
                                  bgcolor='rgba(0,0,0,0)', tracegroupgap=0)
        group = dict(legend=legend)
        if p['heatmap'] is not None:
            for tr in heatmap_items(p['heatmap'], suffix, tops[r - 1], heights[r - 1] / plot_px,
                                    COLUMN_DOMAINS[p['col']][1], group):
                fig.add_trace(tr, **cell)
        # WebGL for the long time series, SVG for the short curves over a heatmap
        scatter = go.Scattergl if p['col'] is None else go.Scatter
        for i, ln in enumerate(p['lines']):
            if ln['view'] and view is None and ln['view'] != VIEWS[0]:
                continue
            # the end markers hide with their curve: both in one legend group
            legendgroup = ln['group'] or (f'ends {suffix} {i}' if ln['ends'] else None)
            # a curve of one view: the toolbar's toggle finds it by its meta
            in_view = dict(meta=ln['view'], visible=ln['view'] == view) if ln['view'] and view else {}
            dx, dy = display_curve(ln['x'], ln['y'], max_points) if p['col'] is None else (ln['x'], ln['y'])
            fig.add_trace(scatter(x=plot_array(dx), y=plot_array(dy),
                                  mode='lines', name=ln['label'],
                                  line=dict(color=ln['color'], width=ln['width'], dash=ln['dash']),
                                  legendgroup=legendgroup, showlegend=ln['showlegend'],
                                  hoverinfo=None if ln['hover'] else 'skip',
                                  xhoverformat='.2f', yhoverformat='.3g', **in_view, **group, **checks()),
                          **cell)
            if ln['ends']:
                x, y = np.asarray(ln['x'], float), np.asarray(ln['y'], float)
                ok = np.flatnonzero(np.isfinite(x) & np.isfinite(y))
                if len(ok):
                    fig.add_trace(go.Scatter(x=x[ok[[0, -1]]], y=y[ok[[0, -1]]], mode='markers', showlegend=False,
                                             legendgroup=legendgroup, hoverinfo='skip',
                                             marker=dict(symbol='circle', size=8,
                                                         color=ln['color'], line=dict(width=1, color=INK)),
                                             **in_view, **group, **checks()),
                                  **cell)
        for pt in p['points']:
            symbol = pt.get('symbol') or ('circle' if pt['filled'] else 'circle-open')
            fig.add_trace(go.Scatter(x=[pt['x']], y=[pt['y']], mode='markers', name=pt.get('label'),
                                     showlegend=bool(pt.get('label')), legendgroup=pt.get('group'), hoverinfo='skip',
                                     marker=dict(symbol=symbol, size=pt.get('size', 10), color=pt['color'],
                                                 line=dict(width=2, color=pt.get('edge', pt['color']))),
                                     **group, **checks()),
                          **cell)
        fig.update_yaxes(title_text=p['ylabel'], **cell)
        if p['ylim'] is not None:
            lo, hi = p['ylim']
            if lo is None or hi is None:
                data_y = np.concatenate([np.asarray(ln['y'], float) for ln in p['lines']])
                lo = np.nanmin(data_y) if lo is None else lo
                hi = np.nanmax(data_y) * 1.05 if hi is None else hi
            fig.update_yaxes(range=[lo, hi], **cell)
        if p.get('xlim') is not None:
            fig.update_xaxes(range=list(p['xlim']), **cell)
        if p.get('rangemode'):
            fig.update_yaxes(rangemode=p['rangemode'], **cell)
        # a line's legend group is its panel's (plotly's are figure-wide)
        panel_group = lambda d: {'legendgroup': f'{d["legendgroup"]} {suffix}'} if d.get('legendgroup') else {}
        for hl in p['hlines']:
            entry = dict(showlegend=True, name=hl['label'], **group) if hl.get('label') else {}
            shapes.append(dict(type='line', xref=f'x{suffix} domain', x0=0, x1=1, yref=f'y{suffix}', y0=hl['y'],
                               y1=hl['y'], line=dict(color=hl['color'], dash=hl['ls'], width=hl['width']),
                               **panel_group(hl), **entry))
        # on the light pair color: the stretch a breakpoint's step left without (or with doubled) data, or
        # a segment's rate plateau (across)
        for x0, x1, name in p['bands']:
            shapes.append(dict(type='rect', xref=f'x{suffix}', x0=x0, x1=x1, yref=f'y{suffix} domain', y0=0, y1=1,
                               fillcolor=released(name), opacity=0.7, line=dict(width=0), layer='below'))
        for v in p['vlines']:
            shapes.append(dict(type='line', xref=f'x{suffix}', x0=v['x'], x1=v['x'], yref=f'y{suffix} domain', y0=0,
                               y1=1, line=dict(color=v['color'], dash=v['ls'], width=v['width']),
                               showlegend=bool(v['label']), name=v['label'], **panel_group(v),
                               **group))
    fig.update_layout(shapes=shapes)

    fig.update_annotations(xanchor='left', x=0, align='left', font_size=12)    # the subplot titles
    for r, p in enumerate(panels, 1):
        suffix = axis_suffix(r)
        # at the top, on the light version of the pair's color
        # (x, text, name) or (x, text, name, row, hover): ``row`` 0 at the top, each row a label's height lower;
        # ``hover``: shown when the pointer is on the label
        for x, text, name, *more in p['labels']:
            row, hover = (more + [0, None])[:2]
            fig.add_annotation(xref=f'x{suffix}', yref=f'y{suffix} domain', x=x, y=0.97, yshift=-LABEL_ROW_PX * row,
                               xanchor='left', xshift=4, yanchor='top', text=text, showarrow=False,
                               font=dict(size=10, color=INK), bgcolor=released(name), bordercolor=PAIR_COLORS[name],
                               borderwidth=1, borderpad=2, hovertext=hover)
    # over time: the values of every curve at the cursor; without a time axis (the search): the cell or point
    # under it
    fig.update_layout(hovermode='x unified' if first_time is not None else 'closest', spikedistance=-1,
                      hoverlabel_namelength=-1,
                      height=plot_px + margin['t'] + margin['b'], margin=margin,
                      title=dict(text=title, x=0.5, xanchor='center', yref='container', y=1, yanchor='top',
                                 pad=dict(t=12)))
    return fig
