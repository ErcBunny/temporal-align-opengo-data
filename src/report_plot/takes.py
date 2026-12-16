"""Representative reference takes and their correction searches (Figures 4-6).

Each figure reads one take page and its correction-search page from the audit output.
Curves are selected by trace name and subplot (rather than by fixed trace index) and
search blocks are split at their heatmap pairs, so the figures do not depend on the
number of other subplots on the source page.
"""

import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from . import common
from .common import BOX_EFFECT, C, fmt_signed

INPUTS = (
    'prism/subj003/take007.html',
    'prism/subj003/take007_search.html',
    'whip/actor04_seq1/push-ups.html',
    'whip/actor04_seq1/push-ups_search.html',
    'whip/actor03_seq2/type_on_the_desk.html',
    'whip/actor03_seq2/type_on_the_desk_search.html',
)


def _name(trace):
    return trace.get('name') or ''


def _is_line(trace):
    return trace.get('mode') == 'lines'


def _yaxis(trace):
    return trace.get('yaxis') or 'y'


def _pick(traces, predicate, what):
    for trace in traces:
        if _is_line(trace) and predicate(trace):
            return trace
    raise ValueError(f'no {what} trace on the take page')


def take_curves(plot):
    """The left-foot acceleration, angular-speed and force-sum curves before/after correction.

    For acceleration and angular speed the plotted reference is the unfiltered reference
    curve (the trace without the glitch-filtered variant); the insole and corrected curves
    are the aligned-view traces.  The force row uses the aligned low-pass force and the
    first aligned reference on the same subplot.
    """
    def insole(component):
        return _pick(
            plot,
            lambda t: (_name(t).startswith('L foot') and component in _name(t)
                       and _name(t).endswith(', smoothed like OMC')
                       and t.get('visible') is not False),
            f'{component} insole',
        )

    def group(trace):
        axis = _yaxis(trace)
        return [t for t in plot if _yaxis(t) == axis]

    def reference(traces):
        return _pick(
            traces,
            lambda t: (_name(t) and _name(t) != 'corrected'
                       and not _name(t).endswith(', smoothed like OMC')
                       and not _name(t).endswith(', glitches out')
                       and not _name(t).startswith('L foot')),
            'reference',
        )

    def corrected(traces):
        return _pick(
            traces,
            lambda t: _name(t) == 'corrected' and t.get('visible') is not False,
            'corrected',
        )

    acc_in = insole('|acc|')
    ang_in = insole('|ω|')
    force_in = _pick(
        plot,
        lambda t: (_name(t).startswith('F_L + F_R') and t.get('visible') is not False),
        'force sum',
    )
    acc_group, ang_group, force_group = group(acc_in), group(ang_in), group(force_in)

    force_ref = _pick(
        force_group,
        lambda t: (t.get('visible') is not False and _name(t)
                   and _name(t) != 'corrected'
                   and not _name(t).startswith('F_L + F_R')),
        'force reference',
    )
    return {
        'acc_before': acc_in,
        'acc_reference': reference(acc_group),
        'acc_after': corrected(acc_group),
        'ang_before': ang_in,
        'ang_reference': reference(ang_group),
        'ang_after': corrected(ang_group),
        'force_before': force_in,
        'force_reference': force_ref,
        'force_after': corrected(force_group),
    }


def search_blocks(plot):
    """Split a correction-search page's traces into one block per fitted segment."""
    blocks = []
    current = []
    heatmaps = 0
    for trace in plot:
        if trace.get('type') == 'heatmap':
            if heatmaps >= 2:
                blocks.append(current)
                current = []
                heatmaps = 0
            heatmaps += 1
        current.append(trace)
    if current:
        blocks.append(current)
    return blocks


def search_panel(ax, block, rate, offset, title, legend=False):
    """One segment's search: coarse grid, fine box over it, cell edges, ΔNCC contours,
    the peak ellipse and the fitted correction."""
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
                       cmap='viridis', vmin=-0.02, vmax=0, rasterized=True,
                       zorder=1)

    def uniform_edges(v):
        step = float(np.median(np.diff(v)))
        count = int(np.floor((v[-1] - v[0]) / step + 1e-9))
        return v[0] + step * np.arange(count + 1)

    for v in uniform_edges(gx):
        ax.axvline(v, color=(1, 1, 1, 0.30), lw=0.30, zorder=1.5)
    for v in uniform_edges(gy):
        ax.axhline(v, color=(1, 1, 1, 0.30), lw=0.30, zorder=1.5)
    ax.pcolormesh(fx, fy, fz, shading='flat', cmap='viridis',
                  vmin=-0.02, vmax=0, rasterized=True, zorder=2)

    xc = 0.5 * (fx[:-1] + fx[1:])
    yc = 0.5 * (fy[:-1] + fy[1:])
    contour_colors = ['#BFBFBF', C['lr']]
    ax.contour(xc, yc, fz, levels=[-0.0005, -0.0001],
               colors=contour_colors, linewidths=[0.8, 1.0],
               zorder=4)
    ax.plot(np.asarray(ellipse['x'], float), np.asarray(ellipse['y'], float),
            color=C['ink'], ls='--', lw=1.3, zorder=5)
    ax.plot(np.asarray(box['x'], float), np.asarray(box['y'], float),
            color='white', ls=':', lw=1.4, zorder=6)
    ax.axvline(rate, color=C['ink'], lw=0.9, zorder=7)
    ax.axhline(offset, color=C['ink'], lw=0.9, zorder=7)

    # the coarse ΔNCC = -0.02 contour is the coarse search's own ellipse: view it, plus one
    # coarse cell of margin, and include the fine box in case it reaches the boundary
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
    # fine cell edges, clipped to the fine box; when a cell is subpixel, draw every few cells
    nx = (ax.get_xlim()[1] - ax.get_xlim()[0]) / (fx[1] - fx[0])
    ny = (ax.get_ylim()[1] - ax.get_ylim()[0]) / (fy[1] - fy[0])
    sx = max(1, int(np.ceil(nx / 300)))
    sy = max(1, int(np.ceil(ny / 300)))
    fine_clip = Rectangle((fx[0], fy[0]), fx[-1] - fx[0], fy[-1] - fy[0],
                          transform=ax.transData)
    vlines = ax.vlines(fx[::sx], fy[0], fy[-1], color=(1, 1, 1, 0.50),
                       lw=0.30, zorder=3)
    hlines = ax.hlines(fy[::sy], fx[0], fx[-1], color=(1, 1, 1, 0.50),
                       lw=0.30, zorder=3)
    for lines in (vlines, hlines):
        lines.set_clip_path(fine_clip)
    ax.grid(False)
    ax.set_ylabel('offset (ms)')
    ax.set_title(f'{title}\n'
                 f'coarse {rx_step:g} ppm × {oy_step:g} ms; '
                 f'fine {fx[1] - fx[0]:g} ppm × {fy[1] - fy[0]:g} ms',
                 loc='left', pad=3, fontsize=8.2)
    if legend:
        handles = [
            Line2D([], [], color=C['lr'], lw=1.0, label='ΔNCC −0.0001'),
            Line2D([], [], color=contour_colors[0], lw=1.0, label='ΔNCC −0.0005'),
            Line2D([], [], color=C['ink'], lw=1.3, ls='--', label='Peak ellipse'),
            Line2D([], [], color='white', lw=1.4, ls=':', path_effects=BOX_EFFECT,
                   label='Fine box'),
        ]
        ax.legend(handles=handles, loc='lower left', frameon=True, framealpha=0.9,
                  edgecolor='none', fontsize=6.2, ncol=2, borderpad=0.35,
                  labelspacing=0.3, columnspacing=0.8, handlelength=1.4)
    return im


def _reference_take_figure(plot, search_plot, segments, labels, force_labels,
                           suptitle, window, out_path, search_titles, *,
                           gap=None, subtitle=None):
    """Draw the shared representative-take layout: three rows of before/after
    traces on the left and one correction-search panel per segment on the right."""
    curves = take_curves(plot)
    blocks = search_blocks(search_plot)
    if len(blocks) < len(segments):
        raise ValueError(f'search page has {len(blocks)} segments, expected {len(segments)}')

    fig = plt.figure(figsize=(12.6, 7.6))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.24,
                             left=0.055, right=0.905, top=0.90, bottom=0.07)
    left = outer[0, 0].subgridspec(3, 2, hspace=0.10, wspace=0.10)
    right = (outer[0, 1].subgridspec(len(segments), 1, hspace=0.20)
             if len(segments) > 1 else outer[0, 1])

    ax_acc_b = fig.add_subplot(left[0, 0])
    ax_acc_a = fig.add_subplot(left[0, 1], sharex=ax_acc_b, sharey=ax_acc_b)
    ax_ang_b = fig.add_subplot(left[1, 0], sharex=ax_acc_b)
    ax_ang_a = fig.add_subplot(left[1, 1], sharex=ax_acc_b, sharey=ax_ang_b)
    ax_new_b = fig.add_subplot(left[2, 0], sharex=ax_acc_b)
    ax_new_a = fig.add_subplot(left[2, 1], sharex=ax_acc_b, sharey=ax_new_b)

    def plot_pair(ax, signal, reference, pair_labels):
        for trace, color, label in ((signal, C['ref'], pair_labels[0]),
                                    (reference, C['lr'], pair_labels[1])):
            ax.plot(np.asarray(trace['x'], float), np.asarray(trace['y'], float),
                    color=color, lw=1.0, label=label)
        ax.set_xlim(*window)
        ax.tick_params(length=2.5)

    def style_row(ax_b, ax_a, ylabel):
        ax_b.set_ylabel(ylabel)
        ax_a.tick_params(labelleft=False)
        for ax in (ax_b, ax_a):
            ax.tick_params(labelbottom=False)

    plot_pair(ax_acc_b, curves['acc_before'], curves['acc_reference'], labels)
    plot_pair(ax_acc_a, curves['acc_after'], curves['acc_reference'], labels)
    plot_pair(ax_ang_b, curves['ang_before'], curves['ang_reference'], labels)
    plot_pair(ax_ang_a, curves['ang_after'], curves['ang_reference'], labels)
    plot_pair(ax_new_b, curves['force_before'], curves['force_reference'], force_labels)
    plot_pair(ax_new_a, curves['force_after'], curves['force_reference'], force_labels)
    style_row(ax_acc_b, ax_acc_a, '|acc| (m/s$^2$)')
    style_row(ax_ang_b, ax_ang_a, '|ω| (rad/s)')
    style_row(ax_new_b, ax_new_a, 'N/kg · m/s$^2$')
    ax_new_b.set_xlabel('time (s)')
    ax_new_a.set_xlabel('time (s)')

    ax_acc_b.set_title('Before correction', loc='left', pad=2)
    ax_acc_a.set_title('After correction', loc='left', pad=2)
    ax_acc_b.legend(loc='upper right', frameon=False, ncol=2, fontsize=7)
    ax_new_b.legend(loc='upper right', frameon=False, ncol=2, fontsize=7)

    if gap is not None:
        # only the corrected traces carry the step: the band is the stretch the step leaves empty
        for ax in (ax_acc_a, ax_ang_a, ax_new_a):
            ax.axvspan(*gap, color='#C9D6DF', alpha=0.85, lw=0, zorder=1.2)

    search_axes = []
    im = None
    for j, (rate, offset) in enumerate(segments):
        ax_s = fig.add_subplot(right[j] if len(segments) > 1 else right)
        im = search_panel(ax_s, blocks[j], rate, offset, search_titles[j],
                          legend=(j == 0))
        search_axes.append(ax_s)
    for ax_s in search_axes[:-1]:
        ax_s.tick_params(labelbottom=False)
    search_axes[-1].set_xlabel('rate (ppm)')
    cb = fig.colorbar(im, ax=search_axes, fraction=0.040, pad=0.02)
    cb.set_label('ΔNCC', fontsize=7.5)
    cb.ax.tick_params(labelsize=6.5)

    fig.suptitle(suptitle, y=1.02, fontsize=11.5, fontweight='bold')
    if subtitle:
        fig.text(0.5, 0.955, subtitle, ha='center', fontsize=8, color=C['muted'])
    common.save(fig, out_path)


def figure4(audit_dir, assets_dir):
    """Figure 4: PRISM representative take with a breakpoint and two searches."""
    doc = json.loads((audit_dir / 'prism/prism_alignment.json').read_text())
    take = 'subj003/take007'
    pair = doc['takes'][take]['pairs']['L_Foot']
    segs = pair['segments']
    breakpoints = pair.get('breakpoints') or []
    if not segs:
        raise ValueError(f'{take}: no fitted segments')
    if not breakpoints:
        raise ValueError(f'{take}: no breakpoint')
    bp = breakpoints[0]
    bp_time = float(bp['time_s'])
    step = float(bp['step_ms'])
    data = common.first_plot(audit_dir / f'prism/{take}.html')
    search = common.first_plot(audit_dir / f'prism/{take}_search.html')
    curves = take_curves(data)

    # the corrected clock jumps at the breakpoint: break the curve there rather than joining the
    # two segments, and shade the stretch the step leaves without (or with doubled) data.
    cx = np.asarray(curves['acc_after']['x'], float)
    near = np.flatnonzero((cx > bp_time - 0.5) & (cx < bp_time + 0.5))
    gap = None
    if near.size >= 2:
        jump = int(near[np.argmax(np.abs(np.diff(cx[near])))])
        after = jump + 1
        while after < len(cx) and not np.isfinite(cx[after]):
            after += 1
        if after < len(cx):
            gap = tuple(sorted((cx[jump], cx[after])))

    segments = [(float(seg['rate_ppm']), float(seg['offset_ms'])) for seg in segs]
    _reference_take_figure(
        data, search, segments, ('Insole', 'OMC'), ('Force sum', 'CoM'),
        f'PRISM {take} · breakpoint at {bp_time:.1f} s ({fmt_signed(step)} ms)',
        (bp_time - 1.5, bp_time + 1.5),
        assets_dir / 'fig4_take_search.png',
        [f'L foot, segment {j + 1} of {len(segs)}' for j in range(len(segs))],
        gap=gap,
    )


def _whip_take_figure(audit_dir, take, out_name, kind):
    doc = json.loads((audit_dir / 'whip/whip_alignment.json').read_text())
    foot = doc['takes'][take]['pairs']['L_Foot']
    seg = foot['segments'][0]
    ncc = foot['ncc']
    data = common.first_plot(audit_dir / f'whip/{take}.html')
    search = common.first_plot(audit_dir / f'whip/{take}_search.html')
    curves = take_curves(data)
    tx = np.asarray(curves['acc_before']['x'], float)
    window = (float(np.nanmin(tx)), float(np.nanmax(tx)))
    _reference_take_figure(
        data, search, [(float(seg['rate_ppm']), float(seg['offset_ms']))],
        ('Insole', 'Three-point'), ('Force sum', 'Hips'),
        f'WHIP {take} · {kind} '
        f'(L {float(ncc["released"]):.3f}→{float(ncc["corrected"]):.3f})',
        window, out_name,
        [f'L foot · after NCC {float(ncc["corrected"]):.3f}'],
        subtitle='flags: ' + ', '.join(foot.get('flags') or []),
    )


def figure5_grid_end(audit_dir, assets_dir):
    """Figure 5: WHIP push-ups, fitted rate at the search-grid boundary."""
    _whip_take_figure(audit_dir, 'actor04_seq1/push-ups',
                      assets_dir / 'fig5_grid_end.png', 'rate at search-grid end')


def figure6_two_peak(audit_dir, assets_dir):
    """Figure 6: WHIP typing take with two coarse peaks in the search."""
    _whip_take_figure(audit_dir, 'actor03_seq2/type_on_the_desk',
                      assets_dir / 'fig6_search_multipeak.png', 'two-peak search')


def render(audit_dir, assets_dir):
    """Render Figures 4-6 (representative reference takes and searches)."""
    figure4(audit_dir, assets_dir)
    figure5_grid_end(audit_dir, assets_dir)
    figure6_two_peak(audit_dir, assets_dir)