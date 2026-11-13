"""The pages of a take: the HTML around its figures, the sticky toolbar (navigation, cursor and curves toggles,
plotly's mode bar), and writing the take page and its correction-search page (write_pages())."""

import html
import json
import os

import plotly.graph_objects as go

from . import figures
from . import params as P
from .figures import C0, INK, VIEWS, axis_suffix

# An empty icon, so browsers do not request /favicon.ico (a 404 on the plain file server).
NO_FAVICON = '<link rel="icon" href="data:,">'

# plotly's responsive page sets html, body {height: 100%}: the body (the sticky bar's container) would end
# after one window height and take the bar with it; html body outranks it and lets the body hold the figure.
TOOLBAR_CSS = ('<style>html body{height:auto;min-height:100%}'
               '#toolbar{position:sticky;top:0;z-index:10;display:flex;align-items:center;'
               'background:white;font-family:sans-serif;font-size:13px;padding:4px 10px;'
               'border-bottom:1px solid #DDE3EE;white-space:nowrap}'
               '#toolbar>*{flex-shrink:0}'
               '#toolbar button.tb{font-size:12px;margin-left:6px;padding:2px 8px;border:1px solid #9AA7C7;'
               'border-radius:3px;background:#F5F7FB;color:' + INK + ';cursor:pointer}'
               '#toolbar button.tb.on{background:' + C0 + ';border-color:' + C0 + ';color:white}'
               # plotly's mode bar, moved into the bar: keep its styles, drop its absolute placement
               '#modebar-slot{margin-left:auto}'
               '#modebar-slot .modebar-container,#modebar-slot .plotly .modebar{position:static !important}'
               '</style>')
# The cursor button toggles the cursor line (Plotly.relayout on the page's figure); the view button shows
# the curves of VIEWS[1] (on) or VIEWS[0] (off) and hides the other's (Plotly.restyle, by the traces'
# meta). Plotly's mode bar (zoom, pan, reset, download, ...) is moved from the figure's corner to the
# bar's right.
TOOLBAR_JS = '''<script>
(function () {
  var gd = document.querySelector('.plotly-graph-div'), cursor = document.getElementById('cursor');
  (function moveModeBar() {
    var bar = gd.querySelector('.modebar-container');
    if (!bar) return setTimeout(moveModeBar, 100);
    document.querySelector('#modebar-slot .plotly').appendChild(bar);
  })();
  if (cursor) cursor.onclick = function () {
    var on = !cursor.classList.contains('on');
    cursor.classList.toggle('on', on);
    Plotly.relayout(gd, JSON.parse(cursor.dataset[on ? 'on' : 'off']));
  };
  var view = document.getElementById('view');
  if (view) view.onclick = function () {
    var on = !view.classList.contains('on'), shown = VIEWS[on ? 1 : 0], idx = [], vis = [];
    view.classList.toggle('on', on);
    gd.data.forEach(function (tr, i) {
      if (VIEWS.indexOf(tr.meta) >= 0) { idx.push(i); vis.push(tr.meta === shown); }
    });
    Plotly.restyle(gd, {visible: vis}, idx);
  };
})();
</script>'''.replace('VIEWS', json.dumps(VIEWS))


# Where TOOLBAR_JS puts plotly's mode bar, at the bar's right; the classes let plotly's own mode bar
# styles apply there.
# The toolbar's link separator (non-breaking spaces around a bar).
SEP = ' \u00a0|\u00a0 '
MODEBAR_SLOT = '<span id="modebar-slot" class="js-plotly-plot"><span class="plotly"></span></span>'
PENDING_BANNER = '<!--audit-page-banner-->'
PENDING_REPORTING = '<!--audit-page-reporting-->'


def curve_toggle(aligned_how, lp='', filtered=False):
    """The take page's curves toggle button (label, tooltip) for toolbar(): on, the sensor curves used for
    alignment (``aligned_how``: their smoothing; ``filtered``: the feet's OMC references too, glitches filtered
    out, hampel_steps()); off, as released (``lp``: the display low-pass)."""
    refs = ' and the feet\'s OMC references with their glitches filtered out' if filtered else ''
    return ('curves used for alignment', f'on: the sensor curves {aligned_how}{refs}, what the breakpoint search, '
                                         f'the correction, the NCC and the residual use; off: as released{lp}')


def page_curve_toggle(aligned_how, filtered=False):
    """The take page's curves toggle (curve_toggle()), the display low-pass signals.imu_lowpass_hz."""
    return curve_toggle(aligned_how, f' (LP {P.IMU_LOWPASS_HZ:g} Hz)' if P.IMU_LOWPASS_HZ > 0 else '', filtered)


def toolbar(take, n_axes, prev_name, next_name, view_toggle=None, view=None, search=True):
    """The sticky bar above the figure: links to the previous / next take, the index and (``search``) the
    take's correction-search page, the cursor toggle (on) and, with ``view_toggle`` ((label, tooltip)), the
    view toggle: on shows the curves of VIEWS[1], off those of VIEWS[0]; ``view``: the view shown first.
    ``n_axes``: the subplots of the page's first figure (the time axes)."""
    xaxes = [f'xaxis{axis_suffix(r)}' for r in range(1, n_axes + 1)]
    attr = lambda d: html.escape(json.dumps(d), quote=True)
    cursor_on = {'hovermode': 'x unified', **{f'{a}.showspikes': True for a in xaxes}}
    cursor_off = {'hovermode': 'closest', **{f'{a}.showspikes': False for a in xaxes}}
    link = lambda name, text: f'<a href="../{name}.html">{text}</a>' if name else f'<span>{text}</span>'
    search_link = f'<a href="{take}_search.html">search</a>{SEP}' if search else ''
    parts = [f'{link(prev_name, "← " + (prev_name or "first take"))}{SEP}'
             f'<a href="../index.html">index</a>{SEP}{search_link}'
             f'{link(next_name, (next_name or "last take") + " →")} \u00a0\u00a0',
             f'<button id="cursor" class="tb on" data-on="{attr(cursor_on)}" data-off="{attr(cursor_off)}" '
             f'title="a line with the values of every curve at the cursor, in the subplot under it">'
             f'cursor line + values</button>']
    if view_toggle:
        label, tip = view_toggle
        parts.append(f'<button id="view" class="tb{" on" if view == VIEWS[1] else ""}" '
                     f'title="{html.escape(tip)}">{label}</button>')
    parts.append(MODEBAR_SLOT)
    return f'<div id="toolbar">{"".join(parts)}</div>'


def search_bar(take, prev_name, next_name):
    """The bar above a correction-search page: links to its take's page, the index and the previous /
    next take's search page, and plotly's mode bar on its right (moved there by TOOLBAR_JS)."""
    link = lambda name, text: f'<a href="../{name}_search.html">{text}</a>' if name else f'<span>{text}</span>'
    return (f'<div id="toolbar">{link(prev_name, "← " + (prev_name or "first take"))}{SEP}'
            f'<a href="{take}.html">take</a>{SEP}<a href="../index.html">index</a>{SEP}'
            f'{link(next_name, (next_name or "last take") + " →")}{MODEBAR_SLOT}</div>')


def head_html():
    """The <head> opening of a page: no favicon request, the toolbar styles, and the width below which the
    page scrolls sideways (the figures follow the width of the page)."""
    return f'<head>{NO_FAVICON}{TOOLBAR_CSS}<style>body{{min-width:{P.MIN_WIDTH_PX}px}}</style>'


def plotlyjs_src(page, root):
    """plotly.min.js in ``root`` (the output directory), written there once and shared by every page under it: its
    path as the page at ``page`` refers to it. Written to a temporary file first, as the pages are written by
    parallel processes."""
    js = root / 'plotly.min.js'
    if not js.exists():
        from plotly.offline import get_plotlyjs
        root.mkdir(parents=True, exist_ok=True)
        tmp = js.with_name(f'plotly.min.js.{os.getpid()}.tmp')
        tmp.write_text(get_plotlyjs(), encoding='utf-8')
        tmp.replace(js)
    return os.path.relpath(js, page.parent).replace(os.sep, '/')


def write_figure(fig, path, post_script, head, bar, root=None):
    """``fig`` as a page at ``path`` (plotly.min.js shared by every page under ``root``, default the directory
    above the page's: plotlyjs_src()), with ``head`` and the bar ``bar`` above the figure; plotly's mode bar always
    shown (it sits in the bar)."""
    fig.write_html(path, include_plotlyjs=plotlyjs_src(path, root or path.parent.parent),
                   validate=P.VALIDATE_FIGURES, post_script=post_script,
                   config={'responsive': True, 'scrollZoom': True, 'displayModeBar': True})
    path.write_text(path.read_text().replace('<head>', head, 1).replace('<body>', '<body>' + bar, 1)
                    .replace('</body>', TOOLBAR_JS + '</body>', 1))


def write_pages(out_dir, subj, take, panels, title, search_title, prev_name, next_name, view_toggle, banner='',
                svg_max_points=None, pending_metadata=False, max_points=None):
    """A take's page (<out_dir>/<subj>/<take>.html: the panels on the time axis under the toolbar, ``title``)
    and its correction-search page (<take>_search.html: the wide panels, ``search_title``; none when that is
    None). ``panels``: a takefigure.Panels; ``view_toggle``: the curves toggle (curve_toggle()); ``banner``:
    HTML above both bars; curves with at most ``svg_max_points`` points are drawn as SVG instead of WebGL
    (whatever the browser's WebGL does). ``max_points`` decimates long time curves for display only
    (figures.display_curve); the search page keeps its full heatmap. Returns the take page's path."""
    from .reporting import summary_html
    reporting_banner = (PENDING_REPORTING if pending_metadata else
                        summary_html(getattr(panels, 'reporting', {}), getattr(panels, 'withheld', {})))
    pending_banner = PENDING_BANNER if pending_metadata else ''
    out = out_dir / subj / f'{take}.html'
    out.parent.mkdir(parents=True, exist_ok=True)
    timed, wide = panels.timed(), panels.wide()
    fig = figures.render_plotly(timed, title, P.CURVES, max_points=max_points)
    if svg_max_points:
        fig = go.Figure([go.Scatter({k: v for k, v in tr.to_plotly_json().items() if k != 'type'},
                                    **figures.checks())
                         if tr.type == 'scattergl' and len(tr.x) <= svg_max_points else tr for tr in fig.data],
                        fig.layout, _validate=P.VALIDATE_FIGURES)
    bar = toolbar(take, len(timed), prev_name, next_name, view_toggle, P.CURVES, search=search_title is not None)
    write_figure(fig, out, figures.autorange_script(timed), head_html(),
                 banner + reporting_banner + pending_banner + bar)
    if search_title is None:
        return out
    fig = figures.render_plotly(wide, search_title)
    write_figure(fig, out_dir / subj / f'{take}_search.html', figures.wide_script(wide, fig), head_html(),
                 banner + pending_banner + search_bar(take, prev_name, next_name))
    return out


def finalize_metadata(source, destination, *, banner='', comparisons=None, withheld=None):
    """Finish a staged page after cross-take checks, using explicit template slots."""
    from .reporting import summary_html
    content = source.read_text(encoding='utf-8')
    if content.count(PENDING_BANNER) != 1:
        raise ValueError('A staged page must contain exactly one banner slot')
    content = content.replace(PENDING_BANNER, banner)
    if PENDING_REPORTING in content:
        content = content.replace(PENDING_REPORTING, summary_html(comparisons or {}, withheld or {}))
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(content, encoding='utf-8')
