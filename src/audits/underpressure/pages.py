"""The pages of one UnderPressure take: its figure (build_panels(), audit_core.takefigure) and page_job(), the work of
one worker process."""

import numpy as np

from audit_core import reporting, figures, pageshell, sigproc, takefigure
from audit_core.inertial import acceleration_description

from . import settings as S
from .settings import FEET, NEWTON_REFS, OUTSIDE, apply_settings
from .signals import at_times, extract, metrics, ncc_delta_pairs
from .fit import correction, segmentation


# Curves with at most this many points (the NCC delta) are drawn as SVG instead of WebGL, so they show
# whatever the browser's WebGL does.
SVG_MAX_POINTS = 5000


def aligned_how():
    """How the insole curves the breakpoint search, the correction, the NCC and the residual use are smoothed."""
    smoothing = (f'low-passed like the Xsens position ({S.XSENS_LP_HZ:g} Hz filtfilt x2)' if S.MATCH_REFERENCE
                 else 'unfiltered')
    return smoothing + '; insole acc: ' + acceleration_description()


def build_panels(sig, met, cor):
    """Everything to draw for one take (a takefigure.Panels, top to bottom) and the per-take numbers for the
    index and the alignment file. ``met``: metrics(); ``cor``: correction()."""
    met = dict(met, Newton={r: reporting.values(cor['reporting'][r])[0] for r in NEWTON_REFS})
    lp = f' (LP {S.IMU_LOWPASS_HZ:g} Hz)' if S.IMU_LOWPASS_HZ > 0 else ''
    tx, fi = sig['t_xsens'], sig['fps_insole']
    t0, t1 = sig['window']
    span = (min(tx[0], *(sig[f]['t'][0] for f in FEET)), max(tx[-1], *(sig[f]['t'][-1] for f in FEET)))

    def sync_window(p):
        """The sync window on every subplot on the time axis and, shaded, the extrapolated parts outside it."""
        p['vlines'] += [dict(x=t0, color=figures.INK, ls='solid', width=1.5, label=f'sync.csv start {t0:.2f} s'),
                        dict(x=t1, color=figures.INK, ls='solid', width=1.5, label=f'sync.csv stop {t1:.2f} s')]
        p['bands'] += [(span[0], t0, OUTSIDE), (t1, span[1], OUTSIDE)]

    panels = takefigure.Panels(on_add=sync_window)
    feet = tuple(FEET)

    def correction_note(foot):
        """The line on a pair's correction (figures.correction_note(): per segment its offset at its centre and
        rate, NCC as officially aligned -> corrected, NCC peak margin), and per active segment the insole's
        clock rate."""
        s, sg = sig[foot], sig[foot]['seg']
        c = sg['corr']
        r = dict(offsets=c['offsets'], centres=sg['centres_x'], rates=c['rates'],
                 ncc=(sg['ncc']['official'], sg['ncc_corr']), margin=sg['margin'])
        clocks = ', '.join(f'{s["rate_ppm"] - rate:.0f}' for rate in c['rates'] if np.isfinite(rate))
        return (f'{figures.PAIR_LABELS[foot]}: {figures.correction_note(r)}{figures.channel_note(sg["ncc_channels"])}'
                f' · clock {clocks or "-"} ppm')

    smoothed = ', low-passed like Xsens' if S.MATCH_REFERENCE else ''

    def foot_panel(foot, key, symbol, ref_label, ylabel, title=None):
        """The insole ``symbol`` of a foot (sig[foot][key], as displayed, and [key + '_matched'], as used for
        alignment) against Xsens's (sig[foot]['xsens_' + key], on its frames) and corrected."""
        s, sg = sig[foot], sig[foot]['seg']
        p = panels.add('feet', S.FOOT_GROUP_HEIGHT, ylabel=ylabel, pairs=(foot,), title=title)
        rows, label = slice(sg['r0'], sg['r0'] + len(sg['tau'])), figures.PAIR_LABELS[foot]
        p['lines'] += figures.view_lines(s['t'], s[key], s[f'{key}_matched'], f'{label} insole {symbol}{lp}',
                                         figures.SENSOR_COLOR, f'{label} insole {symbol}{smoothed}')
        p['lines'].append(figures.line(tx, s[f'xsens_{key}'], ref_label, figures.REFERENCE_COLOR))
        p['lines'] += figures.corrected_views(sg, s[key][rows], s[f'{key}_matched'][rows], 'corrected',
                                              figures.CORRECTED_COLOR)
        takefigure.percentile_ylim(p)
        return p

    # Feet: per foot |acc| and |angular velocity|, then | difference | of |acc| of both
    title = ('Feet: insole IMU vs Xsens foot',
             f'per foot |acc| and |ω|, then | difference | of |acc|; Xsens acc at the insole IMU; fitted on '
             f'{figures.fitted_on()}',
             'shaded: outside the sync.csv window (the official map extrapolated)')
    for i, foot in enumerate(FEET):
        p = foot_panel(foot, 'acc', '|acc|', 'Xsens |acc + g|', 'm/s<sup>2</sup>', title if i == 0 else None)
        p['note'] = correction_note(foot)
        foot_panel(foot, 'angvel', '|ω|', 'Xsens |ω|', 'rad/s')
    # per foot: the insole acc magnitude as displayed and as used for alignment
    acc = {foot: (sig[foot]['acc'], sig[foot]['acc_matched']) for foot in FEET}
    p = panels.add('feet', S.FOOT_GROUP_HEIGHT, pairs=feet)
    p['rangemode'] = 'tozero'          # autoranged on the curves of the view shown
    for foot in FEET:
        s = sig[foot]
        p['lines'] += figures.view_lines(s['t'], *(np.abs(a - s['ref_at']) for a in acc[foot]),
                                         figures.PAIR_LABELS[foot], figures.released(foot))
    for foot in FEET:
        sg = sig[foot]['seg']
        rows = slice(sg['r0'], sg['r0'] + len(sg['tau']))
        p['lines'] += figures.corrected_views(sg, *(np.abs(a[rows] - sg['ref_at']) for a in acc[foot]),
                                              f'{figures.PAIR_LABELS[foot]} corrected', figures.PAIR_COLORS[foot])

    # The breakpoint search with, right below it on the same tint, the search once more on the feet as
    # corrected: what it still finds, the correction missed.
    p, _ = takefigure.breakpoint_panels(
        panels, 'feet breakpoints', S.BREAKPOINT_GROUP_HEIGHT,
        ('Feet breakpoint search: residual removed by a split at k, per foot',
         'one curve per split test, lighter = later; filled dot: candidate, hollow: best split rejected',
         f'a candidate is kept when it removes {S.MIN_MISFIT_REMOVED:.0%} of the misfit 1 - NCC (dashed: kept, dotted: '
         'not kept)', figures.CHECK_SUBTITLE), {foot: sig[foot]['seg'] for foot in FEET})
    candidates = p

    refs = ' and '.join(figures.NEWTON_LABELS[r] for r in NEWTON_REFS)
    p = panels.add('newton', title=('Newton: insole force sum vs centre-of-mass vertical acc (validation)',
                                    f'(F_L + F_R) in N/kg vs g + a_z of the Xsens {refs}; corrected: each foot moved '
                                    'by its correction'),
                   ylabel='N/kg, m/s<sup>2</sup>', pairs=feet)
    lp_ncc = f', {S.NCC_LP_HZ:g} Hz LP'
    p['lines'] += figures.view_lines(tx, sig['force_sum_raw'], sig['force_sum_lp'], 'F_L + F_R', figures.SENSOR_COLOR,
                                     f'F_L + F_R{lp_ncc}')
    for ref, color in zip(NEWTON_REFS, figures.NEWTON_COLORS):
        label = f'{figures.NEWTON_LABELS[ref]} g + a_z'
        p['lines'] += figures.view_lines(tx, sig['newton_refs'][ref], sig['newton_refs_lp'][ref], label, color,
                                         label + lp_ncc)
    p['lines'] += figures.view_lines(tx, cor['force_sum_raw'], cor['force_sum_lp'], 'corrected',
                                     figures.CORRECTED_COLOR)
    p['note'] = 'NCC ' + '; '.join(f'{figures.NEWTON_LABELS[r]} {met["Newton"][r]:.3f} → {cor["newton_ncc"][r]:.3f}'
                                   for r in NEWTON_REFS)
    takefigure.percentile_ylim(p)

    p = takefigure.ncc_delta_panel(panels, feet, 'as officially aligned')
    pairs, grid = ncc_delta_pairs(sig)
    for key, (label, a, a_aligned, b) in pairs.items():
        if key == 'Force':          # low-passed here in both views: one curve
            c, delta = sigproc.sliding_ncc_with_gaps(a, b, fi, S.NCC_MAX_GAP_S)
            c2, delta2 = sigproc.sliding_ncc_with_gaps(
                np.interp(grid, tx, cor['force_sum_diagnostic']), b, fi, S.NCC_MAX_GAP_S)
            takefigure.ncc_delta_curves(p, key, label, (grid[0] + c, delta), (grid[0] + c2, delta2))
            continue
        (c, delta), (_, delta_aligned) = (sigproc.sliding_ncc_with_gaps(x, b, fi, S.NCC_MAX_GAP_S)
                                         for x in (a, a_aligned))
        sg = sig[key]['seg']
        rows = slice(sg['r0'], sg['r0'] + len(sg['tau']))
        s = sig[key]
        a, a_aligned, ref_at = sigproc.foot_channels(
            *({c: s[f'{c}{v}'][rows] for c in sigproc.FOOT_CHANNEL_NAMES} for v in ('', '_matched')),
            {c: at_times(s[f'xsens_{c}'], tx, sg['tau'])
             for c in sigproc.FOOT_CHANNEL_NAMES})
        (c2, delta2), (_, delta2_aligned) = (sigproc.sliding_ncc_with_gaps(
            x, ref_at, fi, S.NCC_MAX_GAP_S, valid_a=s['imu_data'][rows]) for x in (a, a_aligned))
        # window centres at corrected times
        c2 = np.interp(c2 * fi, np.arange(len(sg['tau'])), sg['tau'])
        takefigure.ncc_delta_curves(p, key, label, (grid[0] + c, delta, delta_aligned), (c2, delta2, delta2_aligned))
    # aligned pairs stay at a few hundredths: the range follows the curves (at least 0.1)
    takefigure.ncc_delta_gap_bands(p, S.NCC_MAX_GAP_S)
    values = np.concatenate([ln['y'] for ln in p['lines']])
    top = np.max(values[np.isfinite(values)], initial=0.1 / 1.1)
    p['ylim'] = (0, 1.1 * top)

    # A candidate that was not kept is dotted, on the breakpoint search only.
    takefigure.breakpoint_marks(panels, {foot: (sig[foot]['seg']['breakpoints'], sig[foot]['seg']['gaps'])
                                         for foot in FEET})
    for foot in FEET:
        sg = sig[foot]['seg']
        if not sg['keep']:
            for ts, step in sg['candidates']:
                why = 'merged (a drift)' if ts in sg['merged'] else 'not kept'
                candidates['vlines'].append(dict(x=ts, color=figures.PAIR_COLORS[foot], ls='dot', width=1.5,
                                                 label=f'{figures.PAIR_LABELS[foot]} candidate {ts:.2f} s, {why}'))

    rows = []
    for foot in FEET:
        sg = sig[foot]['seg']
        rows += [(sg['corr'], j, takefigure.segment_row_title(figures.PAIR_LABELS[foot], sg['corr'], j, a, b,
                                                              sg['centres_x'][j]))
                 for j, (a, b) in enumerate(sg['segs_x'])]
    takefigure.search_rows(panels, rows, S.SEARCH_ROW_HEIGHT)

    def foot_summary(foot):
        """The per-pair summary (for the index cells, indexpage.index_cells()) and the numbers of the alignment file."""
        s, sg, m = sig[foot], sig[foot]['seg'], met[foot]
        c = sg['corr']
        return dict(segs=c['segs'], fps=fi, midpoints=sg['midpoints'], cut_times=c['cut_times'],
                    breakpoints=sg['breakpoints'], offsets=c['offsets'],
                    centres=c['centres'], active=c['active'], rates=c['rates'], rate_widths=c['rate_widths'],
                    fit_status=c['fit_status'], fine_samples=c['fine_samples'], rate_search=c['rate_search'],
                    rate_spans=c['rate_spans'], offset_spans=c['offset_spans'], ellipses=c['ellipses'],
                    ncc=(sg['ncc']['official'], sg['ncc_corr']), rms=sg['rms'],
                    margin=sg['margin'], official_rate=s['rate_ppm'],
                    clock_rates=[s['rate_ppm'] - rate for rate in c['rates']],
                    candidates=sg['candidates'], merged=sg['merged'], misfit_removed=sg['misfit_removed'],
                    keep=sg['keep'],
                    insole_segs=sg['segs'], seg_index=sg['seg_index'], maps=sg['maps'], centres_x=sg['centres_x'],
                    sync_frames=s['sync_frames'], empty_frac=m['empty_frac'], ncc_window=m['ncc_in'],
                    ncc_extrapolated=m['ncc_out'], ncc_channels=sg['ncc_channels'], reporting=sg['reporting'],
                    decision_metrics=sg['decision_metrics'])

    summary = {foot: foot_summary(foot) for foot in FEET}
    summary.update(Newton={r: (met['Newton'][r], cor['newton_ncc'][r]) for r in NEWTON_REFS}, window_s=(t0, t1),
                   fps_insole=fi, fps_xsens=sig['fps_xsens'], n_frames_insole=len(sig['L_Foot']['t']),
                   n_rows=sig['n_rows'], n_frames_xsens=len(tx), sync_rows=sig['sync_rows'], gaps=sig['gaps'])
    summary['reporting'] = reporting.collect(dict(feet={f: sig[f]['seg'] for f in FEET}, Newton=cor))
    summary['decision_metrics'] = reporting.collect_decisions(dict(feet={f: sig[f]['seg'] for f in FEET}, Newton=cor))
    panels.reporting = summary['reporting']
    return panels, summary


def page_job(job):
    """Write one take's page and its correction-search page; returns
    ('subject/take', the take, per-take results)."""
    subj, take, files, subject, out_dir, prev_name, next_name, settings = job
    apply_settings(settings)
    weight = float(subject['Weight'])
    sig = extract(files, weight, subject['Gender'])
    for foot in FEET:
        sig[foot]['seg'] = segmentation(sig[foot], sig['t_xsens'], sig['fps_insole'])
    panels, summary = build_panels(sig, metrics(sig), correction(sig))
    summary.update(weight_kg=weight, sex=subject['Gender'])
    pageshell.write_pages(out_dir, subj, take, panels, f'{subj}/{take}  ({weight:g} kg)',
                          f'{subj}/{take}: correction search', prev_name, next_name,
                          pageshell.page_curve_toggle(aligned_how()), svg_max_points=SVG_MAX_POINTS)
    return f'{subj}/{take}', take, summary
