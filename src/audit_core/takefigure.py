"""The building blocks of a take's figure that every audit's build_panels() uses: the panel list, the
breakpoint-search panels, the correction-search rows, the breakpoint marks and the NCC delta curves.

A panel is a dict (Panels.add()) that figures.render_plotly() draws as one subplot; consecutive panels with
the same group share group_height rows. ``pairs``: the pairs whose breakpoints are marked on it."""

import numpy as np

from . import figures, sigproc
from . import params as P
from .fitting import breakpoint_gaps, breakpoint_steps


class Panels(list):
    """The panels of a take, top to bottom. ``on_add(p)``, if given, runs on every panel on the time axis
    as it is added (e.g. marks every subplot of the take shares)."""

    def __init__(self, on_add=None):
        super().__init__()
        self.on_add = on_add

    def add(self, group, group_height=1, title=None, ylabel='m/s<sup>2</sup>', ylim=None, pairs=(), col=None,
            xlabel=None):
        """A new panel. ``col``: None for one on the shared time axis, 'wide' for one with its own x axis and
        a colorbar (the correction search). ``title``: a string or (title, subtitle lines...)."""
        p = dict(group=group, group_height=group_height, title=title, ylabel=ylabel, ylim=ylim, col=col,
                 xlabel=xlabel, lines=[], points=[], vlines=[], hlines=[], pairs=pairs, note=None, labels=[],
                 bands=[], heatmap=None, row_title=None)
        if self.on_add and col is None:
            self.on_add(p)
        self.append(p)
        return p

    def timed(self):
        """The panels on the time axis (the take's page)."""
        return [p for p in self if p['col'] is None]

    def wide(self):
        """The wide panels (the correction-search page)."""
        return [p for p in self if p['col'] == 'wide']


def percentile_ylim(p):
    """The initial y range follows the 0.1-99.9 percentiles of the panel's curves: single impact spikes run
    off the top. A flat panel gets a range around its level."""
    lo, hi = np.nanpercentile(np.concatenate([np.ravel(ln['y']) for ln in p['lines']]), [0.1, 99.9])
    pad = 0.05 * (hi - lo) if hi > lo else 0.05 * abs(hi) or 1.0
    p['ylim'] = (lo - pad, hi + pad)


def split_tests(p, name, tests, tag=''):
    """One pair's split tests (fitting.find_breakpoints()) on a breakpoint-search panel: a curve per test,
    lighter = deeper, and a dot at its chosen split (filled: accepted). Invalid
    split gains remain nonfinite here; the renderer shows those samples as gaps."""
    depths = set()
    for depth, tk, gain, tb, gb, ok in tests:
        color = figures.depth_color(name, depth)
        p['lines'].append(figures.line(tk, gain, f'{figures.PAIR_LABELS[name]} level {depth}', color,
                                       group=f'{name}{tag} depth {depth}', showlegend=depth not in depths))
        p['points'].append(dict(x=tb, y=gb, color=color, filled=ok, group=f'{name}{tag} depth {depth}'))
        depths.add(depth)


def breakpoint_panels(panels, group, height, title, fits, pairs=None):
    """The breakpoint search of the pairs in ``fits`` ({pair: fit with 'tests' and 'check'}) and right below
    it, on the same tint, the search once more on the pairs as corrected (check: fitting.residual_breakpoints()):
    what it still finds, the correction missed. Returns both panels."""
    pairs = tuple(fits) if pairs is None else pairs
    p = panels.add(group, height, title=title, ylabel='residual removed', ylim=(-0.03, 1), pairs=pairs)
    for name, r in fits.items():
        split_tests(p, name, r['tests'])
    q = panels.add(group, height, ylabel='residual removed', ylim=(-0.03, 1), pairs=pairs)
    for name, r in fits.items():
        split_tests(q, name, r['check']['tests'], ' check')
    q['note'] = 'still found: ' + ('; '.join(
        f'{figures.PAIR_LABELS[name]} ' + ', '.join(f'{ts:.2f} s ({step:.0f} ms)' for ts, step in found)
        for name, found in ((name, r['check']['breakpoints']) for name, r in fits.items()) if found) or 'none')
    return p, q


def segment_row_title(label, corr, j, start_s, end_s, centre_s):
    """The title of a correction-search row: the pair, the segment and its time span, where its offset holds,
    its peak ellipse, and whether it is inactive."""
    e = corr['ellipses'][j]
    history = corr.get('search', {}).get('support', [])
    support = ''
    if history and history[j]:
        count = history[j][-1]['samples']
        support_label = 'fixed support' if corr['active'][j] else 'last attempted support'
        support = f'; {support_label}: {count} sample' + ('' if count == 1 else 's')
    diagnostic = corr.get('rate_search', [None] * len(corr['segs']))[j]
    rate_grid = (f'; rate grid {diagnostic["final_step_ppm"]:g} ppm, '
                 f'{diagnostic["plateau_points"]} plateau points; {diagnostic["status"]}'
                 if diagnostic and diagnostic['final_step_ppm'] is not None else '')
    return (f'{label}, segment {j + 1} of {len(corr["segs"])}: {start_s:.1f} to {end_s:.1f} s, offset at '
            f'{centre_s:.1f} s' + (f'; peak ellipse {e["area"]:.0f} ms x ppm, tilt {e["tilt"]:.2f}' if e else '')
            + support + rate_grid
            + inactive_note(corr, j))


def inactive_note(corr, j):
    """', inactive: ...' for an inactive segment of a correction, else ''."""
    return '' if corr['active'][j] else (', inactive: ' + corr.get('fit_status', ['unidentified'] * len(corr['active']))[j]
                                        + '; no fitted rate')


def search_rows(panels, rows, row_height, steps=None):
    """The correction search, a page of its own: a wide row per (correction, segment index, row title) in
    ``rows``, the segment's NCC over the rate x offset grid. ``steps``: the grids' coarse steps for the
    title (default figures.coarse_steps_text())."""
    title = figures.search_subtitles([P.RATE_PLATEAU_TOL] + P.SEARCH_CONTOURS, steps or figures.coarse_steps_text())
    for k, (corr, j, row_title) in enumerate(rows):
        p = panels.add('search', row_height * len(rows), title if k == 0 else None,
                       'offset at the segment centre (ms)', col='wide',
                       xlabel='rate (ppm)' if k == len(rows) - 1 else None)
        p['row_title'] = row_title
        figures.fill_search_row(p, corr, j)


def marks_of(corr, valid=None):
    """(breakpoints [(time s, step ms)], gaps [(start s, end s)]) of a pair's correction (correct() with
    'breakpoints' and 'tau'), for breakpoint_marks(). ``valid``: bool per sensor frame, to meet the
    corrected curve at its ends (breakpoint_gaps())."""
    steps = breakpoint_steps(corr)
    return [(ts, step) for (ts, *_), step in zip(corr['breakpoints'], steps)], breakpoint_gaps(corr, valid)


def breakpoint_marks(panels, marks):
    """Each breakpoint of ``marks`` ({pair: marks_of()}) as a dashed line in its pair's color on the panels
    of that pair, its step in the legend and, as a label at the top, on the pair's first own subplot; the
    stretch its step left without (or with doubled) data shaded. A pair of a panel without marks (not fitted) has
    none."""
    labelled = set()
    for p in panels.timed():
        for name in p['pairs']:
            if name not in marks:
                continue
            breakpoints, gaps = marks[name]
            for ts, step in breakpoints:
                p['vlines'].append(dict(x=ts, color=figures.PAIR_COLORS[name], ls='dash', width=2,
                                        label=f'{figures.PAIR_LABELS[name]} break {ts:.2f} s · step {step:.1f} ms'))
            p['bands'] += [(x0, x1, name) for x0, x1 in gaps]
            if p['pairs'] == (name,) and name not in labelled:
                labelled.add(name)
                p['labels'] += [(ts, f'step {step:.1f} ms', name) for ts, step in breakpoints]


def ncc_delta_panel(panels, pairs, released='as released'):
    """The NCC delta panel (``released``: what its light curves are)."""
    return panels.add('ncc delta', title=('NCC delta: NCC max (after shift) minus NCC at zero lag',
                                          figures.ncc_delta_subtitle(released)),
                      ylabel='NCC delta', pairs=tuple(pairs), xlabel='Time [s]')


def ncc_delta_curves(p, key, label, released, corrected):
    """A pair's NCC delta curves (sigproc.sliding_ncc()), as released in the light version of its color and
    corrected in the color itself: ``released`` / ``corrected`` are (window centres, NCC delta) for one curve
    or (window centres, NCC delta as released, as used for alignment) for one per view of the curves toggle."""
    for (c, *delta), name, color in ((released, label, figures.released(key)),
                                     (corrected, f'{label} corrected', figures.PAIR_COLORS[key])):
        p['lines'] += (figures.view_lines(c, *delta, name, color, width=1.5) if len(delta) == 2
                       else [figures.line(c, delta[0], name, color, width=1.5)])


def ncc_delta_range(p):
    """The NCC delta panel's reference line at 1 and a y range that always shows it."""
    p['hlines'].append(dict(y=1, color=figures.GRAY, ls='solid', width=1.5))
    values = np.concatenate([ln['y'] for ln in p['lines']]) if p['lines'] else np.array([])
    top = np.max(values[np.isfinite(values)], initial=1)
    p['ylim'] = (-0.03, 1.05 * top)


def ncc_delta_gap_bands(p, max_gap_s):
    """Shade unsupported window-centre intervals using the existing band style.

    The union covers both placements and both curve views. Other comparisons may
    remain defined inside a shaded band; their lines are kept. No point markers
    or changes to curve colors, widths or view switching are introduced.
    """
    from .sigproc import runs

    intervals = []
    half_step = P.NCC_STEP_S / 2
    for line in p['lines']:
        x, y = np.asarray(line['x']), np.asarray(line['y'])
        for start, count in runs(~np.isfinite(y)):
            if np.isfinite(x[start]) and np.isfinite(x[start + count - 1]):
                intervals.append((float(x[start] - half_step), float(x[start + count - 1] + half_step)))
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    figures.PAIR_COLORS['NCC unavailable'] = figures.GRAY
    p['bands'] += [(a, b, 'NCC unavailable') for a, b in merged]
    p['note'] = (f'Internal gaps ≤{max_gap_s * 1000:g} ms interpolated for this diagnostic only; '
                 'gray: at least one comparison has no supported window (larger gap or recording edge). '
                 'Affected lines break; shading covers window centres, not just the missing samples.')
    if not any(np.isfinite(line['y']).any() for line in p['lines']):
        p['note'] += ' No full supported NCC windows.'


def reference_foot_panels(panels, sig, res, fps, reference_label):
    """Released/alignment views and breakpoint panels on sensor and native reference times."""
    t, rt = sig['t'], sig['t_reference']
    lp = f' (LP {P.IMU_LOWPASS_HZ:g} Hz)' if P.IMU_LOWPASS_HZ > 0 else ''
    smoothed = ', smoothed like OMC' if P.MATCH_OMC else ''

    def foot_panel(foot, sensor, reference, symbol, ref_label, ylabel, title=None):
        """As in HUMAPS: sensor and corrected on sensor frames, reference on native mocap frames."""
        p = panels.add('feet', P.FOOT_GROUP_HEIGHT, title, ylabel, pairs=(foot,))
        label = figures.PAIR_LABELS[foot]
        p['lines'] += figures.view_lines(t, *sensor, f'{label} insole {symbol}{lp}', figures.SENSOR_COLOR,
                                         f'{label} insole {symbol}{smoothed}', ends=True)
        p['lines'] += figures.view_lines(rt, *reference, ref_label, figures.REFERENCE_COLOR,
                                         f'{ref_label}, glitches out', ends=True)
        p['lines'] += figures.corrected_views(res[foot], *sensor, 'corrected', figures.CORRECTED_COLOR, ends=True)
        percentile_ylim(p)
        return p

    title = (f'Feet: insole IMU vs {reference_label} foot',
             'per foot |acc| and |ω|, then | difference | of |acc|; fitted on ' + figures.fitted_on())
    for i, foot in enumerate(sigproc.FEET):
        s, r = sig[foot], res[foot]
        for j, c in enumerate(sigproc.FOOT_CHANNEL_NAMES):
            symbol = sigproc.FOOT_CHANNEL_SYMBOLS[c]
            label = figures.PAIR_LABELS[foot]
            p = foot_panel(foot, (s['display'][c], s['aligned'][c]),
                           (s['native_reference_released'][c], s['native_reference'][c]), symbol,
                           f'{reference_label} |acc + g|' if c == 'acc' else f'{reference_label} |ω|',
                           'm/s<sup>2</sup>' if c == 'acc' else 'rad/s', title if i == j == 0 else None)
            if j == 0:
                p['note'] = label + ': ' + figures.correction_note(r) + figures.channel_note(r['ncc_channels'])
    p = panels.add('feet', P.FOOT_GROUP_HEIGHT, pairs=tuple(sigproc.FEET))
    p['rangemode'] = 'tozero'
    for foot in sigproc.FEET:
        s, r = sig[foot], res[foot]
        a, am, ref = s['display']['acc'], s['aligned']['acc'], s['reference']['acc']
        p['lines'] += figures.view_lines(t, np.abs(a - ref), np.abs(am - ref), figures.PAIR_LABELS[foot],
                                         figures.released(foot))
    for foot in sigproc.FEET:
        s, r = sig[foot], res[foot]
        a, am, ref = s['display']['acc'], s['aligned']['acc'], s['reference']['acc']
        at = sigproc.at_times(ref, r['tau'], fps, ref_use=s['ref_valid'])
        p['lines'] += figures.corrected_views(r, np.abs(a - at), np.abs(am - at),
                                              figures.PAIR_LABELS[foot] + ' corrected', figures.PAIR_COLORS[foot])
    breakpoint_panels(panels, 'feet breakpoints', P.BREAKPOINT_GROUP_HEIGHT,
        ('Feet breakpoint search: residual removed by a split at k, per foot',
         figures.BREAKPOINT_SUBTITLE, figures.CHECK_SUBTITLE), {f: res[f] for f in sigproc.FEET})


def newton_proxy_panel(panels, sig, newton, reference_label):
    """A held-out force-sum/Hips panel; one nominal display scale for both states."""
    rt = sig['t_reference']
    p = panels.add('newton', title=('Newton: insole force sum vs centre-of-mass vertical acc (validation)',
        f'(F_L + F_R), display-scaled without measured body mass, vs g + a_y of the {reference_label} Hips joint (CoM proxy); '
        'corrected: each foot moved by its correction'),
        ylabel='display-scaled force, m/s<sup>2</sup>', pairs=tuple(sigproc.FEET))
    lp_ncc = f', {P.NCC_LP_HZ:g} Hz LP'
    p['lines'] += figures.view_lines(rt, newton['raw_released'], newton['force_released'], 'F_L + F_R',
                                     figures.SENSOR_COLOR, f'F_L + F_R{lp_ncc}')
    p['lines'] += figures.view_lines(rt, sig['newton_reference'], sig['newton_reference_lp'], 'Hips g + a_y',
                                     figures.NEWTON_COLORS[0], f'Hips g + a_y{lp_ncc}')
    p['lines'] += figures.view_lines(rt, newton['raw_corrected'], newton['force_lp'], 'corrected',
                                     figures.CORRECTED_COLOR)
    before, after = newton['ncc']['hips']
    p['note'] = (f'NCC Hips joint {before:.3f} → {after:.3f}. Waveform check only; '
                 'hands, seats and other contacts bypass the insoles.')

    return p


def force_sum_delta(panel, newton, reference, fps, *, origin_s=0., reference_label='Hips joint'):
    """Raw force-sum diagnostic; filtering and gap handling stay in sigproc."""
    bf = sigproc.sliding_ncc_with_gaps(newton['raw_released'], reference, fps, P.NCC_MAX_GAP_S)
    af = sigproc.sliding_ncc_with_gaps(newton['raw_corrected'], reference, fps, P.NCC_MAX_GAP_S)
    ncc_delta_curves(panel, 'Force', f'force sum vs {reference_label}',
                     (bf[0] + origin_s, bf[1]), (af[0] + origin_s, af[1]))
