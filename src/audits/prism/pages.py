"""The pages of one PRISM take: its figure (build_panels(), audit_core.takefigure) and page_job(), the work of one
worker process."""

import numpy as np

from audit_core import reporting, figures, fitting, pageshell, sigproc, takefigure

from . import settings as S
from .settings import apply_settings
from .data import load_take
from .signals import ncc_pairs
from .fit import audit


def build_panels(data):
    """Everything to draw for one take (a takefigure.Panels, top to bottom) and the per-take results."""
    fps = data['info']['data_info']['fps']
    sig, res = audit(data)
    lp = f' (LP {S.IMU_LOWPASS_HZ:g} Hz)' if S.IMU_LOWPASS_HZ > 0 else ''
    t = np.arange(len(sig['force_sum'])) / fps
    panels = takefigure.Panels()
    smoothed = ', smoothed like OMC' if S.MATCH_OMC else ''
    # per pair: the sensor acc as displayed and as used for alignment
    acc = {name: (sig[f'{name}_insole_acc'], sig[f'{name}_insole_acc_matched']) for name in sigproc.FEET}
    acc |= {name: (sig[f'{name}_xsens_acc'], sig[f'{name}_xsens_acc_matched']) for name in S.XSENS_SITES}

    def foot_panel(foot, sensor, reference, symbol, ref_label, ylabel, title=None):
        """The insole ``symbol`` of a foot (``sensor``: as displayed, as used for alignment) against the OMC's
        (``reference``: as released, glitches filtered out) and corrected."""
        p = panels.add('feet', S.FOOT_GROUP_HEIGHT, title, ylabel, pairs=(foot,))
        label = figures.PAIR_LABELS[foot]
        p['lines'] += figures.view_lines(t, *sensor, f'{label} insole {symbol}{lp}', figures.SENSOR_COLOR,
                                         f'{label} insole {symbol}{smoothed}')
        p['lines'] += figures.view_lines(t, *reference, ref_label, figures.REFERENCE_COLOR,
                                         f'{ref_label}, glitches out')
        p['lines'] += figures.corrected_views(res[foot], *sensor, 'corrected', figures.CORRECTED_COLOR)
        takefigure.percentile_ylim(p)
        return p

    # Feet: per foot |acc| and |angular velocity|, then | difference | of |acc| of both
    title = ('Feet: insole IMU vs OMC foot',
             'per foot |acc| and |ω| (OMC |ω| from imu_gt ori_world), then | difference | of |acc|; fitted on '
             + figures.fitted_on())
    for i, foot in enumerate(sigproc.FEET):
        p = foot_panel(foot, acc[foot], (sig[f'{foot}_smpl_acc_released'], sig[f'{foot}_smpl_acc']), '|acc|',
                       'OMC |acc + g|', 'm/s<sup>2</sup>', title if i == 0 else None)
        p['note'] = (f'{figures.PAIR_LABELS[foot]}: {figures.correction_note(res[foot])}'
                     f'{figures.channel_note(res[foot]["ncc_channels"])}')
        foot_panel(foot, (sig[f'{foot}_insole_angvel'], sig[f'{foot}_insole_angvel_matched']),
                   (sig[f'{foot}_smpl_angvel_released'], sig[f'{foot}_smpl_angvel']), '|ω|', 'OMC |ω|', 'rad/s')
    p = panels.add('feet', S.FOOT_GROUP_HEIGHT, pairs=tuple(sigproc.FEET))
    p['rangemode'] = 'tozero'          # autoranged on the curves of the view shown
    for foot in sigproc.FEET:
        p['lines'] += figures.view_lines(t, *(np.abs(a - sig[f'{foot}_smpl_acc']) for a in acc[foot]),
                                         figures.PAIR_LABELS[foot], figures.released(foot))
    for foot in sigproc.FEET:
        r = res[foot]
        ref_at = sigproc.at_times(sig[f'{foot}_smpl_acc'], r['tau'], fps)
        p['lines'] += figures.corrected_views(r, *(np.abs(a - ref_at) for a in acc[foot]),
                                              f'{figures.PAIR_LABELS[foot]} corrected', figures.PAIR_COLORS[foot])
    takefigure.breakpoint_panels(panels, 'feet breakpoints', S.BREAKPOINT_GROUP_HEIGHT,
                                 ('Feet breakpoint search: residual removed by a split at k, per foot',
                                  figures.BREAKPOINT_SUBTITLE, figures.CHECK_SUBTITLE),
                                 {foot: res[foot] for foot in sigproc.FEET})

    # Newton check
    refs = ' and '.join(figures.NEWTON_LABELS[r] for r in S.NEWTON_REFS)
    p = panels.add('newton', title=('Newton: insole force sum vs centre-of-mass vertical acc (validation)',
                                    f'(F_L + F_R) in N/kg vs g + a_z of the OMC {refs}; corrected: each foot moved by '
                                    'its correction'),
                   ylabel='N/kg, m/s<sup>2</sup>', pairs=tuple(sigproc.FEET))
    ncc, lp_ncc = res['Newton']['ncc'], f', {S.NCC_LP_HZ:g} Hz LP'
    p['lines'] += figures.view_lines(t, sig['force_sum'], sigproc.lowpass(sig['force_sum'], fps), 'F_L + F_R',
                                     figures.SENSOR_COLOR, f'F_L + F_R{lp_ncc}')
    for ref, color in zip(S.NEWTON_REFS, figures.NEWTON_COLORS):
        y, label = sig['newton_refs'][ref], f'{figures.NEWTON_LABELS[ref]} g + a_z'
        p['lines'] += figures.view_lines(t, y, sigproc.lowpass(y, fps), label, color, label + lp_ncc)
    p['lines'] += figures.view_lines(t, res['Newton']['raw_corrected'], res['Newton']['force_lp'], 'corrected',
                                     figures.CORRECTED_COLOR)
    p['note'] = 'NCC ' + '; '.join(f'{figures.NEWTON_LABELS[r]} {ncc[r][0]:.3f} → {ncc[r][1]:.3f}'
                                   for r in S.NEWTON_REFS)

    # Xsens sites
    for site in S.XSENS_SITES:
        r, label = res[site], figures.PAIR_LABELS[site]
        for i, axis in enumerate('xyz'):
            p = panels.add(f'xsens {site}', S.XSENS_GROUP_HEIGHT,
                           (f'{label}: Xsens vs OMC acc',
                            'world frame x / y / z (z up, gravity removed), and | difference | (3-axis); '
                            'multichannel NCC') if i == 0 else None, pairs=(site,))
            axis_acc = [a[:, i] for a in acc[site]]
            p['lines'] += figures.view_lines(t, *axis_acc, f'Xsens a_{axis}{lp}', figures.SENSOR_COLOR,
                                             f'Xsens a_{axis}{smoothed}')
            p['lines'].append(figures.line(t, sig[f'{site}_smpl_acc'][:, i], f'OMC a_{axis}', figures.REFERENCE_COLOR))
            p['lines'] += figures.corrected_views(r, *axis_acc, 'corrected', figures.CORRECTED_COLOR)
            if i == 0:
                p['note'] = f'{label}: {figures.correction_note(r)}'
            takefigure.percentile_ylim(p)
        p = panels.add(f'xsens {site}', S.XSENS_GROUP_HEIGHT, pairs=(site,))
        p['rangemode'] = 'tozero'
        p['lines'] += figures.view_lines(t, *(np.linalg.norm(a - sig[f'{site}_smpl_acc'], axis=1) for a in acc[site]),
                                         label, figures.released(site))
        p['lines'] += figures.corrected_views(r, *(np.linalg.norm(a - r['ref_at'], axis=1) for a in acc[site]),
                                              f'{label} corrected', figures.PAIR_COLORS[site])
    if S.XSENS_SITES:
        labels = ', '.join(figures.PAIR_LABELS[site] for site in S.XSENS_SITES)
        takefigure.breakpoint_panels(panels, 'xsens breakpoints', S.BREAKPOINT_GROUP_HEIGHT,
                                     (f'Xsens breakpoint search: residual removed by a split at k, {labels}',
                                      figures.BREAKPOINT_SUBTITLE + ' (3-axis residual)', figures.CHECK_SUBTITLE),
                                     {site: res[site] for site in S.XSENS_SITES})

    # NCC delta: the force sum low-passed in both views (one curve), the pairs a curve per view
    p = takefigure.ncc_delta_panel(panels, fitting.pairs())
    for key, (label, a, a_aligned, b) in ncc_pairs(sig).items():
        if key == 'Force':
            corrected = res['Newton']['raw_corrected']
            takefigure.ncc_delta_curves(p, key, label,
                sigproc.sliding_ncc_with_gaps(a, b, fps, S.NCC_MAX_GAP_S),
                sigproc.sliding_ncc_with_gaps(corrected, b, fps, S.NCC_MAX_GAP_S))
            continue
        valid = (np.isfinite(data['imu'][key]['acc_local_raw']).all(axis=1)
                 & np.isfinite(data['imu'][key]['gyr_local_raw']).all(axis=1)) if key in sigproc.FEET else None
        diagnostic = lambda x, ref: sigproc.sliding_ncc_with_gaps(
            x, ref, fps, S.NCC_MAX_GAP_S, valid_a=valid)
        (c, delta), (_, delta_aligned) = (diagnostic(x, b) for x in (a, a_aligned))
        (c2, delta2), (_, delta2_aligned) = (diagnostic(x, res[key]['ref_at']) for x in (a, a_aligned))
        # window centres at their corrected times
        takefigure.ncc_delta_curves(p, key, label, (c, delta, delta_aligned),
                                    (np.interp(c2, t, res[key]['tau']), delta2, delta2_aligned))
    takefigure.ncc_delta_gap_bands(p, S.NCC_MAX_GAP_S)
    takefigure.ncc_delta_range(p)

    takefigure.search_rows(panels, [(res[name], j, takefigure.segment_row_title(
        figures.PAIR_LABELS[name], res[name], j, a / fps, b / fps, res[name]['centres'][j]))
        for name in fitting.pairs() for j, (a, b) in enumerate(res[name]['segs'])], S.SEARCH_ROW_HEIGHT)
    takefigure.breakpoint_marks(panels, {name: takefigure.marks_of(res[name]) for name in fitting.pairs()})
    keys = ('segs', 'cut_times', 'breakpoints', 'offsets', 'centres', 'rates', 'rate_widths', 'rate_spans',
            'offset_spans', 'ellipses', 'fit_status', 'fine_samples', 'rate_search', 'ncc', 'rms', 'margin', 'active', 'ncc_channels', 'reporting', 'decision_metrics')
    summary = ({name: {key: res[name][key] for key in keys if key in res[name]} | {'fps': fps}
                for name in fitting.pairs()}
               | {'Newton': res['Newton']['ncc'], 'fps_check': res['fps_check'], 'fps': fps,
                  'n_frames': len(t)})
    summary['reporting'] = reporting.collect(res)
    summary['decision_metrics'] = reporting.collect_decisions(res)
    panels.reporting = summary['reporting']
    return panels, summary


def page_job(job):
    """Write one take's page and its correction-search page; returns (page path, 'subj/take', trial,
    per-take results)."""
    subj, take, path, out_dir, prev_name, next_name, settings = job
    apply_settings(settings)
    data = load_take(path)
    info = data['info']
    trial = info['data_info']['trial_name'].strip()
    panels, summary = build_panels(data)
    title = f"{subj}/{take}  {trial}  ({info['subj_info']['weight']:g} kg)"
    out = pageshell.write_pages(out_dir, subj, take, panels, title, f'{subj}/{take}  {trial}: correction search',
                                prev_name, next_name,
                                pageshell.page_curve_toggle(figures.smoothed_like_omc(), filtered=True))
    return out, f'{subj}/{take}', trial, summary
