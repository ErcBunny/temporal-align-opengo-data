"""STEP2MOTION take and search pages using the shared panels, curves and shell."""

import numpy as np

from audit_core import reporting, figures, pageshell, sigproc, takefigure
from . import settings as S
from .data import load_take
from .fit import audit
from .settings import apply_settings


def build_panels(data):
    sig, res = audit(data)
    fps, rfps = data['fps'], data['reference_fps']
    t, rt = sig['t'], sig['t_reference']
    lp = f' (LP {S.IMU_LOWPASS_HZ:g} Hz)' if S.IMU_LOWPASS_HZ > 0 else ''
    smoothed = ', smoothed like OMC' if S.MATCH_OMC else ''
    panels = takefigure.Panels()

    def foot_panel(foot, sensor, reference, symbol, ref_label, ylabel, title=None):
        """As in HUMAPS: sensor and corrected on sensor frames, reference on native mocap frames."""
        p = panels.add('feet', S.FOOT_GROUP_HEIGHT, title, ylabel, pairs=(foot,))
        label = figures.PAIR_LABELS[foot]
        p['lines'] += figures.view_lines(t, *sensor, f'{label} insole {symbol}{lp}', figures.SENSOR_COLOR,
                                         f'{label} insole {symbol}{smoothed}', ends=True)
        p['lines'] += figures.view_lines(rt, *reference, ref_label, figures.REFERENCE_COLOR,
                                         f'{ref_label}, glitches out', ends=True)
        p['lines'] += figures.corrected_views(res[foot], *sensor, 'corrected', figures.CORRECTED_COLOR, ends=True)
        takefigure.percentile_ylim(p)
        return p

    title = ('Feet: insole IMU vs BVH foot',
             'per foot |acc| and |ω|, then | difference | of |acc|; fitted on ' + figures.fitted_on())
    for i, foot in enumerate(sigproc.FEET):
        s, r = sig[foot], res[foot]
        for j, c in enumerate(sigproc.FOOT_CHANNEL_NAMES):
            symbol = sigproc.FOOT_CHANNEL_SYMBOLS[c]
            label = figures.PAIR_LABELS[foot]
            p = foot_panel(foot, (s['display'][c], s['aligned'][c]),
                           (s['native_reference_released'][c], s['native_reference'][c]), symbol,
                           'BVH |acc + g|' if c == 'acc' else 'BVH |ω|',
                           'm/s<sup>2</sup>' if c == 'acc' else 'rad/s', title if i == j == 0 else None)
            if j == 0:
                p['note'] = label + ': ' + figures.correction_note(r) + figures.channel_note(r['ncc_channels'])
    p = panels.add('feet', S.FOOT_GROUP_HEIGHT, pairs=tuple(sigproc.FEET))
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
    takefigure.breakpoint_panels(panels, 'feet breakpoints', S.BREAKPOINT_GROUP_HEIGHT,
        ('Feet breakpoint search: residual removed by a split at k, per foot',
         figures.BREAKPOINT_SUBTITLE, figures.CHECK_SUBTITLE), {f: res[f] for f in sigproc.FEET})

    newton = res['Newton']
    p = panels.add('newton', title=('Newton: insole force sum vs centre-of-mass vertical acc (validation)',
        '(F_L + F_R), display-scaled without measured body mass, vs g + a_y of the BVH Hips joint (CoM proxy); '
        'corrected: each foot moved by its correction'),
        ylabel='display-scaled force, m/s<sup>2</sup>', pairs=tuple(sigproc.FEET))
    lp_ncc = f', {S.NCC_LP_HZ:g} Hz LP'
    p['lines'] += figures.view_lines(rt, newton['raw_released'], newton['force_released'], 'F_L + F_R',
                                     figures.SENSOR_COLOR, f'F_L + F_R{lp_ncc}')
    p['lines'] += figures.view_lines(rt, sig['newton_reference'], sig['newton_reference_lp'], 'Hips g + a_y',
                                     figures.NEWTON_COLORS[0], f'Hips g + a_y{lp_ncc}')
    p['lines'] += figures.view_lines(rt, newton['raw_corrected'], newton['force_lp'], 'corrected',
                                     figures.CORRECTED_COLOR)
    before, after = newton['ncc']['hips']
    p['note'] = f'NCC Hips joint {before:.3f} → {after:.3f}'

    # The existing line style, with bounded interpolation and explicit gap shading.
    p = takefigure.ncc_delta_panel(panels, sigproc.FEET)
    for foot in sigproc.FEET:
        s, r = sig[foot], res[foot]
        diagnostic = lambda x, ref: sigproc.sliding_ncc_with_gaps(
            x, ref, fps, S.NCC_MAX_GAP_S, valid_a=s['valid'])
        (c, delta), (_, delta_aligned) = (diagnostic(x, s['fit_ref']) for x in (s['shown'], s['fitted']))
        (c2, delta2), (_, delta2_aligned) = (diagnostic(x, r['ref_at']) for x in (s['shown'], s['fitted']))
        takefigure.ncc_delta_curves(p, foot, figures.PAIR_LABELS[foot], (c, delta, delta_aligned),
            (np.interp(c2, t, r['tau']), delta2, delta2_aligned))
    # Start from raw force sums so filter-edge masks cannot turn a short missing
    # sample into an apparent long gap. The shared diagnostic low-passes each run.
    bf = sigproc.sliding_ncc_with_gaps(newton['raw_released'], sig['newton_reference'], rfps, S.NCC_MAX_GAP_S)
    af = sigproc.sliding_ncc_with_gaps(newton['raw_corrected'], sig['newton_reference'], rfps, S.NCC_MAX_GAP_S)
    takefigure.ncc_delta_curves(p, 'Force', 'force sum vs Hips joint',
                                (bf[0] + data['delta_s'], bf[1]), (af[0] + data['delta_s'], af[1]))
    takefigure.ncc_delta_gap_bands(p, S.NCC_MAX_GAP_S)
    takefigure.ncc_delta_range(p)
    takefigure.search_rows(panels, [(res[foot], j, takefigure.segment_row_title(
        figures.PAIR_LABELS[foot], res[foot], j, a / fps, b / fps, res[foot]['centres'][j]))
        for foot in sigproc.FEET for j, (a, b) in enumerate(res[foot]['segs'])], S.SEARCH_ROW_HEIGHT,
        steps=figures.coarse_steps_text(sites='no additional IMU sites'))
    takefigure.breakpoint_marks(panels, {foot: takefigure.marks_of(res[foot]) for foot in sigproc.FEET})
    keys = ('segs', 'cut_times', 'breakpoints', 'offsets', 'centres', 'rates', 'rate_widths', 'rate_spans', 'offset_spans',
            'ellipses', 'fit_status', 'fine_samples', 'rate_search', 'ncc', 'rms', 'margin', 'active', 'ncc_channels', 'reporting', 'decision_metrics')
    summary = {foot: {k: res[foot][k] for k in keys if k in res[foot]} | {'fps': fps} for foot in sigproc.FEET}
    summary.update(Newton=newton['ncc'], newton_support_frames=newton['support_frames'],
                   display_force_scale=newton['display_force_scale'], fps=fps, reference_fps=rfps,
                   delta_s=data['delta_s'], **data['info'])
    summary['reporting'] = reporting.collect(res)
    summary['decision_metrics'] = reporting.collect_decisions(res)
    panels.reporting = summary['reporting']
    return panels, summary


def page_job(job):
    subject, take, path, out_dir, previous, following, settings = job
    apply_settings(settings)
    panels, summary = build_panels(load_take(path))
    name = f'{subject}/{take}'
    out = pageshell.write_pages(out_dir, subject, take, panels, name, name + ': correction search',
        previous, following, pageshell.page_curve_toggle(figures.smoothed_like_omc(), filtered=True))
    return out, name, take, summary
