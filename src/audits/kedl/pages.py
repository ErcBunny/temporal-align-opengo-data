"""The pages of one KEDL take: its figure (build_panels(), audit_core.takefigure) and page_job(), the work of one worker
process."""

import numpy as np

from audit_core import reporting, figures, pageshell, sigproc, takefigure

from . import settings as S
from .settings import FEET, NEWTON_REFS, OMC_FPS, SIDE, XSENS, apply_settings
from .signals import extract
from .fit import coarse_start, fit_foot, fit_segment, fit_xsens, validations, xsens_coarse_start, xsens_timeline

SVG_MAX_POINTS = 5000
OMC_LOST = 'OMC lost'
figures.PAIR_COLORS[OMC_LOST] = figures.GRAY


def build_panels(sig, fits, val, start, xr, xfits):
    """Everything to draw for one take (a takefigure.Panels, top to bottom) and the per-take numbers for the index and
    the alignment file. ``fits``: per foot fit.fit_foot() (None: not fitted); ``val``: fit.validations(); ``start``:
    per foot fit.coarse_start() (and 'Xsens': fit.xsens_coarse_start()) for a trial the authors did not synchronize
    (else None); ``xr``: fit.fit_xsens(), the suit (None: no Xsens or not fitted); ``xfits``: per Xsens segment label
    fit.fit_segment(), that sensor aligned on its own (None: not fitted)."""
    panels = takefigure.Panels()
    t_q = sig['t_qtm']
    lp = f' (LP {S.IMU_LOWPASS_HZ:g} Hz)' if S.IMU_LOWPASS_HZ > 0 else ''
    smoothed = ', smoothed like OMC' if S.MATCH_OMC else ''
    fitted = [f for f in FEET if fits[f]]

    def note(foot):
        r = fits[foot]
        if r is None:
            return f'{figures.PAIR_LABELS[foot]}: not fitted (its OMC foot markers are missing)'
        c = dict(offsets=r['offsets'], centres=r['centres_q'], rates=r['rates'], ncc=r['ncc'], margin=r['margin'])
        return f'{figures.PAIR_LABELS[foot]}: {figures.correction_note(c)}{figures.channel_note(r["ncc_channels"])}'

    title = ('Feet: insole IMU vs OMC foot',
             f'per foot |acc| and |ω|, then | difference | of the fitted channels; OMC acc on the sole, '
             f'{S.SOLE_POINT:g} of the shoe length from the heel marker (CAL); fitted on {figures.fitted_on()}; blue: '
             + (f'the start: the subject’s median DeltaT.Force ({1000 * sig["authors"]["force_s"]:.0f} ms), then the '
                'coarse lag ' + ', '.join(f'{figures.PAIR_LABELS[f]} {1000 * v["shift_s"]:.0f} ms (NCC {v["ncc"]:.2f})'
                                          for f, v in start.items() if f in FEET)
                if start else f'the authors’ placement (their DeltaT.Force {1000 * sig["authors"]["force_s"]:.0f} ms, '
                'both feet)'))
    first = True
    for foot in FEET:
        pr, r = sig['feet'][foot], fits[foot]
        if pr['omc'] is None:
            continue
        label = figures.PAIR_LABELS[foot]
        for c, symbol, ylabel in (('acc', '|acc|', 'm/s<sup>2</sup>'), ('angvel', '|ω|', 'rad/s')):
            p = panels.add('feet', S.FOOT_GROUP_HEIGHT, title if first else None, ylabel, pairs=(foot,))
            first = False
            p['lines'] += figures.view_lines(pr['released'], pr['ch'][c], pr['ch'][f'{c}_m'],
                                             f'{label} insole {symbol}{lp}', figures.SENSOR_COLOR,
                                             f'{label} insole {symbol}{smoothed}', ends=True)
            p['lines'].append(figures.line(t_q, pr['omc'][c], f'OMC {symbol}', figures.REFERENCE_COLOR, ends=True))
            if r:
                p['lines'] += figures.corrected_views(dict(tau=r['tau'], segs=r['segs']), pr['ch'][c],
                                                      pr['ch'][f'{c}_m'], 'corrected', figures.CORRECTED_COLOR,
                                                      ends=True)
            takefigure.percentile_ylim(p)
            if c == 'acc':
                p['note'] = note(foot)
    p = panels.add('feet', S.FOOT_GROUP_HEIGHT, pairs=tuple(fitted))
    p['rangemode'] = 'tozero'
    for foot in fitted:
        r, pr = fits[foot], sig['feet'][foot]
        d0 = np.where(r['use0'], np.linalg.norm(r['ins'] - r['ref0'], axis=1), np.nan)
        d1 = np.where(r['use'], np.linalg.norm(r['ins'] - r['ref_at'], axis=1), np.nan)
        p['lines'].append(figures.line(pr['released'], d0, figures.PAIR_LABELS[foot], figures.released(foot)))
        p['lines'] += figures.corrected_views(dict(tau=r['tau'], segs=r['segs']), d1, d1,
                                              f'{figures.PAIR_LABELS[foot]} corrected', figures.PAIR_COLORS[foot])

    takefigure.breakpoint_panels(panels, 'feet breakpoints', S.BREAKPOINT_GROUP_HEIGHT,
                                 ('Feet breakpoint search: residual removed by a split at k, per foot',
                                  figures.BREAKPOINT_SUBTITLE,
                                  f'a breakpoint is kept when it removes {S.MIN_MISFIT_REMOVED:.0%} of the misfit '
                                  '1 - NCC', figures.CHECK_SUBTITLE),
                                 {foot: fits[foot] for foot in fitted})

    # Newton check
    nw, lp_ncc = val['newton'], f', {S.NCC_LP_HZ:g} Hz LP'
    p = panels.add('newton', S.NEWTON_GROUP_HEIGHT,
                   ('Newton: insole force sum vs centre-of-mass vertical acc (validation)',
                    '(F_L + F_R) / mass in N/kg vs g + a_z of the OMC de Leva centre of mass (head and arms '
                    'approximated) and of the OMC pelvis markers; corrected: each foot moved by its correction, '
                    'nothing fitted'),
                   'N/kg, m/s<sup>2</sup>', pairs=tuple(FEET))
    p['lines'] += figures.view_lines(t_q, nw['released_raw'], nw['released'], 'F_L + F_R (authors)',
                                     figures.SENSOR_COLOR, f'F_L + F_R (authors){lp_ncc}')
    for ref, color in zip(NEWTON_REFS, figures.NEWTON_COLORS):
        if ref in nw['refs']:
            label = f'{figures.NEWTON_LABELS[ref]} g + a_z'
            p['lines'] += figures.view_lines(t_q, *nw['refs'][ref], label, color, label + lp_ncc)
    if nw['ncc']:
        p['note'] = 'NCC ' + '; '.join(f'{figures.NEWTON_LABELS[k]} {a:.3f} → {b:.3f}'
                                       for k, (a, b) in nw['ncc'].items())
    p['lines'] += figures.view_lines(t_q, nw['corrected_raw'], nw['corrected'], 'corrected', figures.CORRECTED_COLOR)
    takefigure.percentile_ylim(p)

    # Treadmill check
    for i, foot in enumerate(FEET):
        pr, f, tm = sig['feet'][foot], val['forces'][foot], val['treadmill'][foot]
        p = panels.add('treadmill', S.TREADMILL_GROUP_HEIGHT,
                       ('Treadmill: insole force vs its belt’s vertical force (validation)',
                        f'per foot, both {S.NCC_LP_HZ:g} Hz LP for the NCC; corrected: the force moved by its foot’s '
                        'IMU correction, nothing fitted') if i == 0 else None, 'N', pairs=(foot,))
        label = figures.PAIR_LABELS[foot]
        p['lines'] += figures.view_lines(t_q, f['released_raw'], f['released'], f'{label} insole force (authors)',
                                         figures.SENSOR_COLOR, f'{label} insole force (authors){lp_ncc}')
        p['lines'].append(figures.line(t_q, pr['belt'], f'{SIDE[foot]} belt Fz{lp_ncc}', figures.REFERENCE_COLOR))
        p['lines'] += figures.view_lines(t_q, f['corrected_raw'], f['corrected'], 'corrected', figures.CORRECTED_COLOR)
        p['note'] = f'{label}: NCC {tm["ncc"][0]:.3f} → {tm["ncc"][1]:.3f}'
        takefigure.percentile_ylim(p)

    # Xsens vs OMC: one correction for the suit, a subplot per segment
    xs = sig['xsens']
    tl = None
    if xs is not None and xs['segments']:
        tl = xsens_timeline(xr, {k: r for k, r in xfits.items() if r}, xs)
        title = ('Xsens vs OMC: each segment’s |ω|, one correction for the suit (fitted on its segments at once)',
                 'Xsens: the sensor orientation’s |ω|; OMC: the segment’s rigid marker set (feet: CAL, 1MT, 5MT; '
                 'shanks, thighs: their clusters; pelvis: RASI, LASI, SACR); blue: '
                 + (f'the start (the subject’s median DeltaT.Motion, then the coarse lag '
                    f'{1000 * start[XSENS]["shift_s"]:.0f} ms, NCC {start[XSENS]["ncc"]:.2f})'
                    if start and XSENS in start else
                    f'the authors’ placement (their DeltaT.Motion {1000 * sig["authors"]["motion_s"]:.0f} ms)')
                 + '; green: the suit corrected'
                 + (f'; Xsens starts {tl["start_ms"]:.0f} ms before QTM, the sensors aligned on their own spread '
                    f'{tl["spread_ms"]:.1f} ms' if tl and tl['start_ms'] is not None and tl['spread_ms'] is not None
                    else ''))
        for i, (label, seg) in enumerate(xs['segments'].items()):
            p = panels.add('xsens', S.XSENS_GROUP_HEIGHT, title if i == 0 else None, 'rad/s', pairs=(XSENS,))
            p['lines'] += figures.view_lines(xs['released'], seg['angvel'], seg['angvel_m'], f'Xsens {label} |ω|{lp}',
                                             figures.SENSOR_COLOR, f'Xsens {label} |ω|{smoothed}', ends=True)
            p['lines'].append(figures.line(t_q, seg['omc'], f'OMC {label} |ω|', figures.REFERENCE_COLOR, ends=True))
            if xr:
                p['lines'] += figures.corrected_views(dict(tau=xr['tau'], segs=xr['segs']), seg['angvel'],
                                                      seg['angvel_m'], 'corrected', figures.CORRECTED_COLOR, ends=True)
            if xr and label in xr['ncc_channels']:
                note = 'NCC {:.3f} → {:.3f}'.format(*xr['ncc_channels'][label])
            elif xr and label in xr['excluded']:
                note = f'not in the suit’s fit (covers {100 * xr["excluded"][label]:.0f}% of the frames)'
            else:
                note = 'not fitted'
            if tl and label in tl['deviation_ms']:
                note += (f' · aligned on its own: {tl["deviation_ms"][label]:.1f} ms vs the suit (NCC '
                         f'{xfits[label]["ncc"][1]:.3f}' + ('; a cycle slip' if label in tl['slipped'] else '') + ')')
            note = f'{label}: {note}'
            if i == 0 and xr:
                c = dict(offsets=xr['offsets'], centres=xr['centres_q'], rates=xr['rates'], ncc=xr['ncc'],
                         margin=xr['margin'])
                note = f'Xsens suit: {figures.correction_note(c)} · {note}'
            p['note'] = note + (f' · {100 * xs["lost"][label]:.1f}% frames dropped' if xs['lost'].get(label) else '')
            p['omc_bad'] = ~seg['omc_valid']
            takefigure.percentile_ylim(p)
        if xr:
            takefigure.breakpoint_panels(panels, 'xsens breakpoints', S.BREAKPOINT_GROUP_HEIGHT,
                                         ('Xsens breakpoint search (the suit): residual removed by a split at k',
                                          figures.BREAKPOINT_SUBTITLE, figures.CHECK_SUBTITLE), {XSENS: xr})

    # NCC delta: the feet and the Xsens suit a curve per view, the force sum (Newton) one
    p = takefigure.ncc_delta_panel(panels, fitted + ([XSENS] if xr else []), 'at the starting placement')
    for key, r, delta in ([(f, fits[f], sig['feet'][f]['delta']) for f in fitted]
                          + ([(XSENS, xr, xs['delta'])] if xr else [])):
        fps = r['fps']
        diagnostic = lambda x, ref, ok: sigproc.sliding_ncc_with_gaps(
            x, ref, fps, S.NCC_MAX_GAP_S, r['ncc_sensor_valid'], ok)
        (c, d), (_, d_al) = (diagnostic(r[k], r['ref0'], r['ncc_ref_valid0']) for k in ('shown', 'ins'))
        (c2, d2), (_, d2_al) = (diagnostic(r[k], r['ref_at'], r['ncc_ref_valid']) for k in ('shown', 'ins'))
        takefigure.ncc_delta_curves(p, key, figures.PAIR_LABELS[key], (c - delta, d, d_al),
                                    (np.interp(c2 * fps, np.arange(len(r['tau'])), r['tau']), d2, d2_al))
    first = next((r for r in NEWTON_REFS if r in nw['refs']), None)
    if first:
        curves = [sigproc.sliding_ncc_with_gaps(nw[k], nw['refs'][first][0], OMC_FPS,
                   S.NCC_MAX_GAP_S, valid_b=sig['newton'][first][1])
                  for k in ('released_raw', 'corrected_raw')]
        takefigure.ncc_delta_curves(p, 'Force', f'force sum vs {figures.NEWTON_LABELS[first]}', *curves)
    takefigure.ncc_delta_gap_bands(p, S.NCC_MAX_GAP_S)
    takefigure.ncc_delta_range(p)

    qtm_time = lambda f, k: k / sig['feet'][f]['fps'] - sig['feet'][f]['delta']
    rows = [(fits[f], j, takefigure.segment_row_title(figures.PAIR_LABELS[f], fits[f], j, qtm_time(f, a),
                                                      qtm_time(f, b), fits[f]['centres_q'][j]))
            for f in fitted for j, (a, b) in enumerate(fits[f]['segs'])]
    if xr:
        rows += [(xr, j, takefigure.segment_row_title('Xsens', xr, j, a / xr['fps'] - xs['delta'],
                                                      b / xr['fps'] - xs['delta'], xr['centres_q'][j]))
                 for j, (a, b) in enumerate(xr['segs'])]
    takefigure.search_rows(panels, rows, S.SEARCH_ROW_HEIGHT)
    marks = {f: takefigure.marks_of(fits[f]) if fits[f] else ([], []) for f in FEET}
    marks[XSENS] = takefigure.marks_of(xr) if xr else ([], [])
    takefigure.breakpoint_marks(panels, marks)
    # the QTM time left out (a marker missing nearby): shaded on the panels of the pairs and checks using it
    for p in panels.timed():
        bad = np.zeros(len(t_q), bool)
        for foot in p['pairs']:
            if foot in FEET and sig['feet'][foot]['omc'] is not None and p['group'] in ('feet', 'ncc delta'):
                bad |= ~sig['feet'][foot]['omc']['valid']
        if 'omc_bad' in p:
            bad |= p.pop('omc_bad')
        if p['group'] in ('newton', 'ncc delta'):
            for _, valid in sig['newton'].values():
                bad |= ~valid
        p['bands'] += [(a / OMC_FPS, (a + k) / OMC_FPS, OMC_LOST) for a, k in sigproc.runs(bad)]

    keys = ('segs', 'cut_times', 'breakpoints', 'offsets', 'centres', 'centres_q', 'rates', 'rate_widths',
            'rate_spans', 'offset_spans', 'ellipses', 'fit_status', 'fine_samples', 'rate_search', 'ncc', 'rms', 'margin', 'active', 'ncc_channels', 'reporting', 'decision_metrics')
    point = lambda f: {k: sig['feet'][f]['omc'][k] for k in ('along_m', 'below_m', 'set_on')}
    summary = {f: {k: fits[f][k] for k in keys} | {'fps': sig['feet'][f]['fps'], 'delta': sig['feet'][f]['delta'],
                                                   'n_frames': len(sig['feet'][f]['released']), 'point': point(f)}
               if fits[f] else None for f in FEET}
    xkeys = keys + ('fps',)
    summary['Xsens'] = None if xs is None else dict(
        suit=None if not xr else ({k: xr[k] for k in xkeys} | {'delta': xs['delta'], 'excluded': xr['excluded'],
                                                                 'channel_ncc': xr['ncc_channels']}),
        segments={k: ({kk: r[kk] for kk in xkeys} | {'delta': xs['segments'][k]['delta']})
                  for k, r in xfits.items() if r},
        present=list(xs['segments']), lost=xs['lost'], n_frames=xs['n_frames'], timeline=tl)
    summary.update(start=start, Newton=val['newton']['ncc'], Treadmill={f: val['treadmill'][f]['ncc'] for f in FEET},
                   authors=sig['authors'], shoe_m=sig['shoe_m'], n_qtm=sig['n_qtm'], insole_t0_ms=sig['insole_t0_ms'],
                   insole_step_ms=sig['insole_step_ms'])
    summary['reporting'] = reporting.collect(dict(fits=fits, validations=val, suit=xr, sensors=xfits))
    summary['decision_metrics'] = reporting.collect_decisions(dict(fits=fits, validations=val, suit=xr, sensors=xfits))
    panels.reporting = summary['reporting']
    return panels, summary


def page_job(job):
    """Write one take's page and its correction-search page; returns ('subject/trial', trial, per-take results)."""
    subj, trial, files, prior, out_dir, prev_name, next_name, settings = job
    apply_settings(settings)
    sig = extract(files, prior)
    start = ({f: coarse_start(sig['feet'][f]) for f in FEET if sig['feet'][f]['omc'] is not None}
             if prior is not None else None)
    xs = sig['xsens']
    if start is not None and xs is not None and xs['segments']:
        start[XSENS] = xsens_coarse_start(xs)
    before_kind = 'coarse_start_from_subject_median' if start is not None else 'author'
    fits = {f: fit_foot(sig['feet'][f], before_kind=before_kind) if sig['feet'][f]['omc'] is not None else None for f in FEET}
    xr = fit_xsens(xs, before_kind=before_kind) if xs is not None and xs['segments'] else None
    xfits = {k: fit_segment(seg, k, before_kind=before_kind) for k, seg in xs['segments'].items()} if xs is not None else {}
    panels, summary = build_panels(sig, fits, validations(sig, fits, before_kind=before_kind), start, xr, xfits)
    auth = sig['authors']
    how = ('  · not synchronized by the authors: started at the subject’s median DeltaT (Force, Motion) and a coarse '
           'lag' if start else '')
    pageshell.write_pages(out_dir, subj, trial, panels, f'{subj}/{trial}  ({auth["mass_kg"]:g} kg) · time: QTM{how}',
                          f'{subj}/{trial}: correction search',
                          prev_name, next_name, pageshell.page_curve_toggle(figures.smoothed_like_omc()),
                          svg_max_points=SVG_MAX_POINTS)
    return f'{subj}/{trial}', trial, summary
