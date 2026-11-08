"""The index page: column groups and cells per pair, the sortable table's CSS and scripts, the column
histograms, and write_index() (the notes above the table: indexnotes)."""

import html
import json
import re

import numpy as np

from . import params as P
from .figures import GRAY, INK, NEWTON_LABELS, PAIR_LABELS
from .fitting import breakpoint_steps
from .pageshell import NO_FAVICON
from .sigproc import FEET

# Units and the arrows (gain, drop) are explained in index_notes(), not in the headers.
# The correction with the area of each segment's peak (the plateaus are in the alignment file).
CORRECTION_COLUMNS = ['Break', 'Step', 'Offset', 'Rate']
NCC_COLUMNS = ['NCC before', 'NCC after', 'NCC Δ']
MARGIN_COLUMNS = ['NCC margin']
RMS_COLUMNS = ['RMS before', 'RMS after', 'RMS ↓']


class NumericCell(str):
    """Formatted number carrying its full-precision sort/histogram value."""

    def __new__(cls, value, fmt='.3f', tip=''):
        value = float(value) if value is not None else float('nan')
        label = format(value, fmt) if np.isfinite(value) else '—'
        markup = f'<span data-tip="{html.escape(tip, quote=True)}">{label}</span>' if tip else label
        cell = super().__new__(cls, markup)
        cell.raw = value
        cell.hist_raw = value * 100 if fmt.endswith('%') else value
        return cell


def rms_cells(before, after):
    cells = [NumericCell(before), NumericCell(after), RMSDropCell(before, after)]
    paired = before is not None and after is not None and np.isfinite([before, after]).all()
    for cell in cells[:2]:
        cell.hist_valid = paired
    return cells


class GainCell(str):
    """Independent absolute/relative NCC views; the default is absolute delta."""

    def __new__(cls, before, after, tip=''):
        valid = before is not None and after is not None and np.isfinite([before, after]).all()
        delta = after - before if valid else float('nan')
        relative = delta / abs(before) if valid and before != 0 else float('nan')
        absolute_cell = NumericCell(delta)
        relative_cell = NumericCell(relative, '.1%')
        cell = super().__new__(cls, absolute_cell)
        cell.delta = absolute_cell
        cell.relative = relative_cell
        cell.tip = tip
        return cell


class RMSDropCell(str):
    """Absolute/percentage residual reduction; the default remains percentage."""

    def __new__(cls, before, after):
        valid = before is not None and after is not None and np.isfinite([before, after]).all()
        delta = before - after if valid else float('nan')
        relative = 1 - after / before if valid and before != 0 else float('nan')
        cell = super().__new__(cls, NumericCell(relative, '.1%'))
        cell.delta = NumericCell(delta)
        cell.relative = NumericCell(relative, '.1%')
        cell.tip = ''
        return cell


def change_cell_html(cell):
    """Sort keys and both labels for an independently switchable metric change."""
    kind = 'rms' if isinstance(cell, RMSDropCell) else 'gain'
    default = cell.relative if kind == 'rms' else cell.delta
    key = lambda value: repr(value.raw) if np.isfinite(value.raw) else ''
    attrs = (f' data-key="{key(default)}" data-{kind}-key-delta="{key(cell.delta)}" '
             f'data-{kind}-key-relative="{key(cell.relative)}"')
    if cell.tip:
        attrs += f' data-tip="{html.escape(cell.tip, quote=True)}"'
    markup = (f'<span data-{kind}-delta="{html.escape(str(cell.delta), quote=True)}" '
              f'data-{kind}-relative="{html.escape(str(cell.relative), quote=True)}">{cell}</span>')
    return attrs, markup


def ncc_cells(before, after, metric=None):
    from .reporting import support_text
    tip = support_text(metric) if metric is not None else ''
    cells = [NumericCell(before, tip=tip), NumericCell(after, tip=tip), GainCell(before, after, tip)]
    paired = before is not None and after is not None and np.isfinite([before, after]).all()
    for cell in cells[:2]:
        cell.hist_valid = paired
    return cells


class OffsetCell(str):
    """An offset displayed at the segment midpoint, with its fitted-anchor view kept for the toggle."""

    def __new__(cls, fit, midpoint):
        cell = super().__new__(cls, midpoint)
        cell.fit = fit
        return cell


def offset_cell(offset, rate, centre, midpoint, active=True, inactive=''):
    """One offset (ms), at fitted ``centre`` and segment ``midpoint`` (s on the same clock).

    Missing rates hold the offset, as in corrected_times(); the asterisk and any inactive note survive
    both views. Only the reporting anchor changes, never the correction or the fit's uncertainty.
    """
    rate = rate if rate is not None and np.isfinite(rate) else 0.0

    def view(d, t, label):
        tip = f'Offset at {t:.3f} s ({label})' + (f'. {inactive}' if not active and inactive else '')
        return (f'<span class="offset-value" data-tip="{html.escape(tip, quote=True)}">'
                f'{d:.1f}{"" if active else "*"}</span>')

    return OffsetCell(view(offset, centre, 'fitted anchor: excitation centre'),
                      view(offset + rate * 1e-3 * (midpoint - centre), midpoint, 'segment midpoint'))


def offset_cells(s, inactive=''):
    """Offsets at both anchors; explicit midpoints need no segs or fps, otherwise use the pair's grid."""
    midpoints = s.get('midpoints')
    if midpoints is None:
        midpoints = [(a + b - 1) / (2 * s['fps']) for a, b in s['segs']]
    lengths = {key: len(s[key]) for key in ('offsets', 'rates', 'centres', 'active')}
    if 'segs' in s:
        lengths['segs'] = len(s['segs'])
    lengths['midpoints'] = len(midpoints)
    if len(set(lengths.values())) != 1:
        raise ValueError(f'Offset segment arrays must have matching lengths: {lengths}')
    return [offset_cell(d, r, c, m, on, inactive)
            for m, d, r, c, on in zip(midpoints, s['offsets'], s['rates'], s['centres'], s['active'])]


def cell_view(cell, anchor):
    """A cell's active view; numeric cells retain their raw value."""
    if isinstance(cell, (GainCell, RMSDropCell)):
        return cell.relative if anchor == 'relative' else cell.delta
    return cell.fit if isinstance(cell, OffsetCell) and anchor == 'fit' else cell


def index_columns():
    """(group header, columns); the per-take cells follow the same order (index_cells)."""
    return ([('', ['Take', 'Trial'])]
            + [(group_heading(foot), CORRECTION_COLUMNS + NCC_COLUMNS + MARGIN_COLUMNS + RMS_COLUMNS) for foot in FEET]
            + [(newton_heading(ref), NCC_COLUMNS) for ref in P.NEWTON_REFS]
            + [(group_heading(site), CORRECTION_COLUMNS + NCC_COLUMNS + MARGIN_COLUMNS) for site in P.XSENS_SITES])


def newton_heading(ref):
    """A Newton reference's column group heading in the index."""
    return f'Newton ({NEWTON_LABELS[ref]})'


def group_heading(name):
    """A pair's column group heading in the index: what it compares ('L foot' -> 'L Foot Acc + Ang Vel', the
    foot's FOOT_CHANNELS; 'Pelvis' -> 'Pelvis Acc')."""
    channels = P.FOOT_CHANNELS if name in ('L_Foot', 'R_Foot') else ['acc']
    return PAIR_LABELS[name].title() + ' ' + ' + '.join({'acc': 'Acc', 'angvel': 'Ang Vel'}[c] for c in channels)


def fitted_difference_html(ref):
    """The index notes' words for what a foot's residual RMS compares (``ref``: the reference system)."""
    m = lambda x: f'<span class="m">{x}</span>'
    acc = f"insole {m('|<i>a</i>|·<i>g</i>')} minus {ref} {m('|<i>a</i> + <i>g</i><i>ẑ</i>|')}"
    if P.FOOT_CHANNELS == ['acc']:
        return acc
    return (f"the fitted channels' difference ({acc} and insole minus {ref} {m('|<i>ω</i>|')}, each "
            f'standardized and scaled to the {ref} acc’s standard deviation)')


# The page's own tooltip for elements with data-tip (the histograms): it shows at once and also where
# native title tooltips do not (e.g. an editor's built-in browser). The innermost data-tip wins (a bar
# over its column's summary).
INDEX_TIP_JS = '''
var tip = document.getElementById('tip');
document.addEventListener('mousemove', function (e) {
  var el = e.target.closest ? e.target.closest('[data-tip]') : null;
  if (!el || !el.getAttribute('data-tip')) { tip.style.display = 'none'; return; }
  tip.textContent = el.getAttribute('data-tip');
  tip.style.display = 'block';
  // kept inside the window: a long note near the right or bottom edge opens to the cursor's left / above it
  var x = e.clientX + 12, y = e.clientY + 14;
  if (x + tip.offsetWidth > window.innerWidth - 8) x = Math.max(8, e.clientX - 12 - tip.offsetWidth);
  if (y + tip.offsetHeight > window.innerHeight - 8) y = Math.max(8, e.clientY - 14 - tip.offsetHeight);
  tip.style.left = x + 'px';
  tip.style.top = y + 'px';
});
'''
# The notes' sections open and close on their triangle only (a click on the text does nothing, so it can be
# selected), but a link inside the line (training, calibration, the summary page) navigates; from the keyboard
# (a click with detail 0) the summary retains its native activation behavior.
INDEX_NOTES_JS = '''
document.querySelectorAll('.notes summary').forEach(function (s) {
  var tri = document.createElement('span');
  tri.className = 'tri';
  s.insertBefore(tri, s.firstChild);
  s.addEventListener('click', function (e) {
    var link = e.target.closest ? e.target.closest('a') : null;
    if (e.detail && e.target !== tri && !link) e.preventDefault();
  });
});
'''
# Click a column header to sort by it (again to reverse); numbers sort numerically, blanks last; a
# column with a value per segment by the take's minimum (ascending) or maximum (descending).
INDEX_SORT_JS = '''
function sortIndex(th, dir) {
    var col = +th.dataset.col;
    var table = document.querySelector('table');
    document.querySelectorAll('th[data-col]').forEach(function (h) { delete h.dataset.dir; });
    th.dataset.dir = dir > 0 ? 'asc' : 'desc';
    var key = function (tb) {
      var td = tb.rows[0].children[col];
      if (td.dataset.key === undefined) { var t = td.textContent.trim(); return t === '' ? null : t; }
      var vals = td.dataset.key.split('|').filter(function (v) { return v !== ''; });
      if (!vals.length) return null;
      var nums = vals.map(parseFloat);
      if (nums.some(isNaN)) return vals[0];
      return String(dir > 0 ? Math.min.apply(null, nums) : Math.max.apply(null, nums));
    };
    Array.from(table.tBodies).sort(function (a, b) {
      var x = key(a), y = key(b);
      if (x === null || y === null) return (x === null) - (y === null);
      var nx = parseFloat(x), ny = parseFloat(y);
      return dir * (!isNaN(nx) && !isNaN(ny) ? nx - ny : x.localeCompare(y));
    }).forEach(function (tb) { table.appendChild(tb); });
}
document.querySelectorAll('th[data-col]').forEach(function (th) {
  th.addEventListener('click', function () {
    // a take's rows (its tbody) move together, sorted by its first row, which has every column; a
    // segment column's cell there holds the values of all segments: ascending sorts by their minimum,
    // descending by their maximum (text by its first value)
    sortIndex(th, th.dataset.dir === 'asc' ? -1 : 1);
  });
});
'''

INDEX_ANCHOR_JS = '''
// The initial view is already the midpoint: cache it once, without duplicating its HTML in the file.
document.querySelectorAll('[data-offset-fit]').forEach(function (cell) {
  cell.dataset.offsetMidpoint = cell.innerHTML;
});
document.querySelectorAll('input[name="offset-anchor"]').forEach(function (input) {
  input.addEventListener('change', function () {
    if (!input.checked) return;
    var fit = input.value === 'fit';
    document.querySelectorAll('[data-offset-fit]').forEach(function (cell) {
      cell.innerHTML = fit ? cell.dataset.offsetFit : cell.dataset.offsetMidpoint;
    });
    document.querySelectorAll('td[data-key-fit]').forEach(function (cell) {
      cell.dataset.key = fit ? cell.dataset.keyFit : cell.dataset.keyMidpoint;
    });
    document.querySelectorAll('[data-offset-view]').forEach(function (view) {
      view.hidden = view.dataset.offsetView !== input.value;
      if (!view.hidden) view.closest('th').dataset.tip = view.dataset.tip || '';
    });
    var sorted = document.querySelector('th[data-dir]');
    if (sorted) sortIndex(sorted, sorted.dataset.dir === 'asc' ? 1 : -1);
    document.getElementById('tip').style.display = 'none';
  });
});
'''

INDEX_ANCHOR_CONTROL = (
    '<fieldset class="offset-anchor"><legend>Segment offset anchor</legend>'
    '<label><input type="radio" name="offset-anchor" value="midpoint" checked> Segment midpoint</label>'
    '<label><input type="radio" name="offset-anchor" value="fit"> Fitted (excitation centre)</label>'
    '</fieldset>')


def index_cells(name, trial, summary):
    """One take's index cells, in the order of index_columns(): a string for a cell of the whole take,
    a list (one entry per segment) for Step, Offset and Rate and for the take column; the step
    at a breakpoint is on the segment it leads into. The take has as many rows as its pair with the
    most segments."""
    ncc = ncc_cells

    residual = rms_cells

    def correction(s):
        """Breakpoints, steps, and per segment its offset and rate."""
        offsets = offset_cells(s)
        rates = [f'{r:.0f}' if np.isfinite(r) else '' for r in s['rates']]
        steps = [''] + [f'{x:.1f}' for x in breakpoint_steps(s)]
        return [str(len(s['breakpoints'])), steps, offsets, rates]

    cells = [None, trial]
    for foot in FEET:
        s = summary[foot]
        cells += correction(s) + ncc(*s['ncc'], metric=s.get('reporting', {}).get('pair')) + [f'{s["margin"]:.2f}'] + residual(*s['rms'])
    for ref in P.NEWTON_REFS:
        metric = next((m for key, m in summary.get('reporting', {}).items()
                       if m.get('role') == 'validation' and m.get('name') == ref), None)
        cells += ncc(*summary['Newton'][ref], metric=metric)
    for site in P.XSENS_SITES:
        cells += correction(summary[site]) + ncc(*summary[site]['ncc'], metric=summary[site].get('reporting', {}).get('pair')) + [f'{summary[site]["margin"]:.2f}']
    n = max(len(c) for c in cells if isinstance(c, list))
    cells[0] = ([f'<a href="{name}.html">{name}</a> <a class="aux" href="{name}_search.html">search</a>']
                + [f'<span class="seg">↳ segment {k + 1}</span>' for k in range(1, n)])
    return cells


INDEX_GAIN_JS = '''
[['ncc-gain', 'gain'], ['rms-drop', 'rms']].forEach(function(control) {
var prefix = 'data-' + control[1] + '-';
document.querySelectorAll('input[name="' + control[0] + '"]').forEach(function(input) {
  input.addEventListener('change', function() {
    if (!input.checked) return;
    var relative = input.value === 'relative';
    document.querySelectorAll('[' + prefix + 'relative]').forEach(function(cell) {
      cell.innerHTML = cell.dataset[control[1] + (relative ? 'Relative' : 'Delta')];
    });
    document.querySelectorAll('td[' + prefix + 'key-relative]').forEach(function(cell) {
      cell.dataset.key = cell.dataset[control[1] + (relative ? 'KeyRelative' : 'KeyDelta')];
    });
    document.querySelectorAll('[' + prefix + 'view]').forEach(function(view) {
      view.hidden = view.dataset[control[1] + 'View'] !== input.value;
      if (!view.hidden) view.closest('th').dataset.tip = view.dataset.tip || '';
    });
    document.querySelectorAll('th[' + prefix + 'header]').forEach(function(header) {
      header.textContent = header.dataset[control[1] + (relative ? 'RelativeLabel' : 'DeltaLabel')];
    });
    var sorted = document.querySelector('th[data-dir]');
    if (sorted) sortIndex(sorted, sorted.dataset.dir === 'asc' ? 1 : -1);
    document.getElementById('tip').style.display = 'none';
  });
});
});
'''
INDEX_GAIN_CONTROL = (
    '<fieldset class="offset-anchor"><legend>NCC gain</legend>'
    '<label><input type="radio" name="ncc-gain" value="delta" checked> ΔNCC</label>'
    '<label><input type="radio" name="ncc-gain" value="relative"> Relative gain (%)</label>'
    '</fieldset>')

INDEX_RMS_CONTROL = (
    '<fieldset class="offset-anchor"><legend>RMS reduction</legend>'
    '<label><input type="radio" name="rms-drop" value="delta"> Absolute reduction</label>'
    '<label><input type="radio" name="rms-drop" value="relative" checked> Relative reduction (%)</label>'
    '</fieldset>')


INDEX_JS = INDEX_SORT_JS + INDEX_TIP_JS + INDEX_NOTES_JS + INDEX_ANCHOR_JS + INDEX_GAIN_JS
INDEX_CSS = (
    'body{font-family:sans-serif;font-size:13px;margin:12px 16px;color:' + INK + '}'
    'h3{margin:4px 0 6px}h3 .sub{font-size:12px;font-weight:normal;color:' + GRAY + '}'
    '.notes{max-width:1200px;margin-bottom:8px;line-height:1.4}.notes b{color:#1F2A44}'
    # a section opens on its triangle only (INDEX_NOTES_JS), so its text can be selected
    '.notes summary{padding:1px 0;list-style:none}.notes summary::-webkit-details-marker{display:none}'
    '.notes .tri{cursor:pointer;display:inline-block;width:1.1em}.notes .tri::before{content:"\\25B8"}'
    '.notes details[open]>summary .tri::before{content:"\\25BE"}'
    '.notes ul{margin:0 0 3px;padding-left:36px;color:#4A5875}'
    '.notes li{margin:0}'
    '.offset-anchor{display:flex;gap:18px;align-items:center;width:fit-content;margin:8px 0;padding:5px 10px;'
    'border:1px solid #DDE3EE;border-radius:4px}.offset-anchor legend{color:#4A5875;padding:0 4px}'
    '.offset-anchor label{cursor:pointer}.offset-anchor input{accent-color:#4A5875;vertical-align:middle}'
    '.offset-value{cursor:help;border-bottom:1px dotted}'
    '.m{font-family:"Times New Roman",Times,serif;font-size:14.5px;white-space:nowrap}'
    'a.aux{font-size:11px;margin-left:4px;color:#4A5875}'
    # The table scrolls inside its own box (both ways), so the notes above stay in place; the header rows
    # and the take column stay in view.
    '.tablebox{overflow:auto;max-height:calc(100vh - 24px);border:1px solid #DDE3EE}'
    'table{border-collapse:separate;border-spacing:0;font-size:12px}'
    # separate borders (sticky cells keep theirs): a light grid, a dark line under the header and before
    # each column group (.gs = the group's first column)
    'td,th{padding:2px 10px;text-align:left;white-space:nowrap;background:white;'
    'border-right:1px solid #D5DCE8;border-bottom:1px solid #E3E8F0}'
    # Stick the header as one block: fixed per-row offsets leave gaps at fractional zoom levels.
    'thead{position:sticky;top:0;z-index:3;background:#E5ECF6}'
    'th{background:#E5ECF6;border-bottom-color:#B8C4D8}'
    'th.grp{height:17px}th[data-col]{position:relative;cursor:pointer;height:17px}'
    'th.hist{height:30px;padding:1px 6px;border-bottom:2px solid #7F8FAD;font-weight:normal;'
    'font-size:11px;color:#4A5875;vertical-align:bottom}th.hist svg{display:block}'
    '#tip{position:fixed;z-index:20;display:none;pointer-events:none;background:#1F2A44;color:white;'
    'font-size:11px;padding:3px 7px;border-radius:3px;max-width:420px;line-height:1.35}'
    # a take's rows (one tbody, its merged cells at the top) shaded together; its segment rows apart by a
    # fainter line
    '.gs{border-left:2px solid #7F8FAD}tbody:nth-of-type(even) td{background:#F6F8FB}td{vertical-align:top}'
    'tbody tr:not(:last-child) td:not([rowspan]){border-bottom-color:#EEF1F6}.seg{color:' + GRAY + ';font-size:12px}'
    # the take column (.pin: a row of a merged take cell starts with another column's cell)
    'td.pin,th:first-child{position:sticky;left:0;z-index:2}th:first-child{z-index:3}'
    # Put sort arrows in the existing right padding without changing line height or column width.
    'th[data-col]::after{position:absolute;right:2px;top:50%;transform:translateY(-50%);font-size:8px;line-height:1}'
    'th[data-dir=asc]::after{content:"\\25B2"}th[data-dir=desc]::after{content:"\\25BC"}')


def foot_channels_html(ref):
    """The index notes' sentence on what a foot is fitted on (methods.foot_channels); ``ref``: the reference
    system's name."""
    m = lambda x: f'<span class="m">{x}</span>'
    gyro = (f"the insole gyro {m('|<i>ω</i>|')} vs the {ref} foot’s, from its orientation (rotation central "
            'difference, low-passed like one differentiation of the acc)')
    if P.FOOT_CHANNELS == ['acc']:
        return f' Fitted on the acc only; {gyro} is drawn and its NCC is in the alignment file (ncc_channels).'
    names = ' and '.join({'acc': 'the acc', 'angvel': gyro}[c] for c in P.FOOT_CHANNELS)
    return (f' Fitted on {names}: each channel standardized on each side and scaled to the {ref} acc’s standard '
            'deviation, the NCC (columns) and the residual multichannel; each channel’s own NCC is in the '
            'alignment file (ncc_channels) and the take’s page.')


HIST_BINS = 16
HIST_W, HIST_H = 84, 26


def column_histogram(cells):
    """A small inline SVG histogram of a column's cells, as in a data viewer's column header. Numbers
    are read from the cells (markup, *, % and the daggers dropped; a list of values counts every value).
    A few distinct integers get a bar each; otherwise about HIST_BINS bins of equal width over the
    2nd-98th percentile, the values beyond counted in the end bins. A red line marks 0, always between
    two bars: when the values straddle 0 the bins are laid out from 0 (at least one on either side), so
    no bar mixes signs; when all are on one side, it is the edge on that side. Returns the cell content
    and its tooltip (n, min, median, max); each bar has its own tooltip (its range and count). A column
    without numbers shows how many distinct entries it has."""
    values = []
    for c in cells:
        if isinstance(c, NumericCell):
            if np.isfinite(c.raw) and getattr(c, 'hist_valid', True):
                values.append(c.hist_raw)
            continue
        text = (re.sub(r'<[^>]+>', '', html.unescape(str(c))).replace('\u2020', '').replace('\u2021', '')
                .replace('*', '').replace('%', ''))
        for part in text.split(','):
            try:
                value = float(part)
                if np.isfinite(value):
                    values.append(value)
            except ValueError:
                pass
    if not values:
        return f'{len(set(map(str, cells)))} distinct', ''
    v = np.array(values)
    distinct = np.unique(v)
    if len(distinct) <= 8 and np.all(distinct == np.round(distinct)):
        counts = np.array([np.sum(v == d) for d in distinct])
        ranges = [f'{d:g}' for d in distinct]
        zero_at = int(np.sum(distinct < 0))                  # bars left of 0
    else:
        lo, hi = np.percentile(v, [2, 98])
        if hi <= lo:
            lo, hi = v.min(), v.max() + 1e-9
        if v.min() < 0 < v.max():
            w = (max(hi, 0) - min(lo, 0)) / HIST_BINS
            k0, k1 = min(int(np.floor(lo / w)), -1), max(int(np.ceil(hi / w)), 1)
            edges = np.arange(k0, k1 + 1) * w
            zero_at = -k0
        else:
            edges = np.linspace(lo, hi, HIST_BINS + 1)
            zero_at = 0 if v.min() >= 0 else HIST_BINS
        counts = np.histogram(np.clip(v, edges[0], edges[-1]), edges)[0]
        # numpy's bins: [a, b), the last [a, b]; the end bins also hold the values beyond
        ranges = [f'[{a:.2f}, {b:.2f})' for a, b in zip(edges[:-1], edges[1:])]
        ranges[0], ranges[-1] = f'(−∞, {edges[1]:.2f})', f'[{edges[-2]:.2f}, +∞)'
    bw = HIST_W / len(counts)
    # a transparent full-height bar under each bar, so a short bar is easy to point at
    bars = ''.join(f'<g data-tip="{r}: {c}"><rect x="{k * bw:.1f}" y="0" width="{bw:.1f}" height="{HIST_H}" '
                   f'fill="transparent"/><rect x="{k * bw + 0.5:.1f}" y="{HIST_H - h:.1f}" width="{bw - 1:.1f}" '
                   f'height="{h:.1f}"/></g>'
                   for k, (r, c, h) in enumerate(zip(ranges, counts, counts / counts.max() * (HIST_H - 2))))
    x = min(max(zero_at * bw, 0.6), HIST_W - 0.6)
    zero = f'<line x1="{x:.1f}" y1="0" x2="{x:.1f}" y2="{HIST_H}" stroke="#D1495B" stroke-width="1.2"/>'
    tip = f'n {len(v)}, min {v.min():.2f}, median {np.median(v):.2f}, max {v.max():.2f}; red line: 0'
    axis = f'<line x1="0" y1="{HIST_H - 0.5}" x2="{HIST_W}" y2="{HIST_H - 0.5}" stroke="#B8C4D8"/>'
    return f'<svg width="{HIST_W}" height="{HIST_H}" fill="#7F8FAD">{axis}{bars}{zero}</svg>', tip


# A hatched cell (a result withheld or left out of the histograms); tbody td.na outranks INDEX_CSS's row
# shading (tbody:nth-of-type(even) td), which would hide the hatching.
HATCHED_CSS = ('tbody td.na,tbody:nth-of-type(even) td.na'
               '{background:repeating-linear-gradient(45deg,#F4F4F4 0 4px,#E4E4E4 4px 8px)}')


def write_index(out_dir, title, notes, columns, table):
    """<out_dir>/index.html: ``notes`` (indexnotes.notes_html()), then the sortable table in a box that scrolls
    on its own. ``columns``: [(group heading, [column names])] (index_columns() and the audit's own);
    ``table``: per take (cells, hatched), the cells as index_cells() gives them (a list: one value per
    segment, a row each, the take's other cells merged over them; a shorter list, the take column too, has its
    last value merged down to the end) and per cell whether it is hatched (left out of the column histograms;
    None: none is)."""
    starts = set(np.cumsum([0] + [len(cols) for _, cols in columns])[1:-1])       # first column of each group
    # an unnamed group gets a cell per column: only the first is pinned, like the take column under it
    groups = ''.join(f'<th colspan="{len(cols)}" class="grp{" gs" if k else ""}">{g}</th>' if g else
                     ''.join(f'<th class="grp{" gs" if k and not i else ""}"></th>' for i in range(len(cols)))
                     for k, (g, cols) in enumerate(columns))
    names = [c for _, cols in columns for c in cols]
    headers = []
    table = [(cells, na or [False] * len(cells)) for cells, na in table]
    hists = ''
    has_offsets = False
    has_gains = False
    has_rms = False
    for i in range(len(names)):
        # a take's segments count as a list of values, the take column by its first line; hatched cells not
        entries = [cells[i] for cells, na in table if not na[i]]
        anchored = any(isinstance(x, OffsetCell) for cells, _ in table
                       for x in (cells[i] if isinstance(cells[i], list) else [cells[i]]))
        gained = any(isinstance(x, GainCell) for cells, _ in table
                     for x in (cells[i] if isinstance(cells[i], list) else [cells[i]]))
        dropped = any(isinstance(x, RMSDropCell) for cells, _ in table
                      for x in (cells[i] if isinstance(cells[i], list) else [cells[i]]))
        changed = gained or dropped
        kind = 'rms' if dropped else 'gain'
        default = 'relative' if dropped else 'delta' if gained else 'midpoint'
        has_offsets |= anchored
        has_gains |= gained
        has_rms |= dropped
        if changed:
            relative_label = names[i] + ' (%)' if dropped else names[i].replace('Δ', '↑ (%)')
            label_attrs = (f' data-{kind}-header data-{kind}-delta-label="{html.escape(names[i], quote=True)}"'
                           f' data-{kind}-relative-label="{html.escape(relative_label, quote=True)}"')
        else:
            label_attrs = ''
        label = relative_label if dropped else names[i]
        headers.append(f'<th data-col="{i}"{label_attrs}{" class=gs" if i in starts else ""}>{label}</th>')
        views = ''
        summary_tip = ''
        for anchor in (('delta', 'relative') if changed else ('midpoint', 'fit') if anchored else ('midpoint',)):
            column = [(cell_view(c[0], anchor) if i == 0 else ', '.join(str(cell_view(x, anchor)) for x in c if x))
                      if isinstance(c, list) else cell_view(c, anchor) for c in entries]
            if changed and anchor == 'relative':
                column = [NumericCell(c.raw * 100) if isinstance(c, NumericCell) else c for c in column]
            svg, tip = column_histogram(column)
            if anchor == default:
                summary_tip = tip
            attrs = (f' data-offset-view="{anchor}"' if anchored else
                     f' data-{kind}-view="{anchor}"' if changed else '')
            views += (f'<span{attrs}{" hidden" if anchor != default else ""}'
                      + (f' data-tip="{html.escape(tip, quote=True)}"' if tip else '') + f'>{svg}</span>')
        tip_attr = f' data-tip="{html.escape(summary_tip, quote=True)}"' if summary_tip else ''
        hists += f'<th class="hist{" gs" if i in starts else ""}"{tip_attr}>{views}</th>'

    def td(i, content, span=1, key=None, na=False, keys=None):
        classes = ' '.join(c for c, on in (('pin', i == 0), ('gs', i in starts), ('na', na)) if on)
        attrs = '' if key is None else f' data-key="{html.escape(key, quote=True)}"'
        if keys:
            attrs += ''.join(f' data-key-{anchor}="{html.escape(value, quote=True)}"' for anchor, value in keys.items())
        if isinstance(content, NumericCell):
            attrs = f' data-key="{content.raw!r}"' if np.isfinite(content.raw) else ' data-key=""'
        if isinstance(content, (GainCell, RMSDropCell)):
            attrs, content = change_cell_html(content)
        if isinstance(content, OffsetCell):
            content = f'<span data-offset-fit="{html.escape(content.fit, quote=True)}">{content}</span>'
        return (f'<td{f" class={json.dumps(classes)}" if classes else ""}{f" rowspan={span}" if span > 1 else ""}'
                f'{attrs}>{content}</td>')

    # a segment column sorts by all its values (INDEX_SORT_JS takes their min or max)
    values = lambda c, anchor: '|'.join(re.sub(r'<[^>]+>', '', str(cell_view(x, anchor))) for x in c if x)
    bodies = []
    for cells, na in table:
        n = max(len(c) for c in cells if isinstance(c, list))
        rows = [[] for _ in range(n)]
        for i, c in enumerate(cells):
            if not isinstance(c, list):
                keys = ({anchor: values([c], anchor) for anchor in ('fit', 'midpoint')}
                        if isinstance(c, OffsetCell) else None)
                rows[0].append(td(i, c, n, keys['midpoint'] if keys else None, na[i], keys))
                continue
            # a pair with fewer segments than the take has rows: its last one is merged down to the end
            for k, x in enumerate(c):
                keys = ({anchor: values(c, anchor) for anchor in ('fit', 'midpoint')}
                        if k == 0 and any(isinstance(v, OffsetCell) for v in c) else None)
                rows[k].append(td(i, x, n - k if k == len(c) - 1 else 1,
                                  values(c, 'midpoint') if k == 0 else None, na[i], keys))
        bodies.append('<tbody>' + ''.join(f'<tr>{"".join(r)}</tr>' for r in rows) + '</tbody>')
    (out_dir / 'index.html').write_text(
        f'<!doctype html><meta charset="utf-8">{NO_FAVICON}<title>{title}</title>'
        f'<style>{INDEX_CSS}{HATCHED_CSS}</style>{notes}{INDEX_ANCHOR_CONTROL if has_offsets else ""}'
        f'{INDEX_GAIN_CONTROL if has_gains else ""}{INDEX_RMS_CONTROL if has_rms else ""}'
        f'<div class="tablebox"><table><thead><tr>{groups}</tr><tr>{"".join(headers)}</tr><tr>{hists}</tr></thead>'
        f'{"".join(bodies)}</table></div><div id="tip"></div><script>{INDEX_JS}</script>')
