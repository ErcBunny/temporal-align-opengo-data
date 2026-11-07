"""The pages of one WearGait-PD take: its figure (build_panels(), audit_core.takefigure) and page_job(), the work of
one worker process."""

import numpy as np

from audit_core import reporting, figures, fitting, pageshell, sigproc, takefigure
from audit_core.inertial import acceleration_description

from . import settings as S
from .settings import FEET, FPS, NEWTON_REFS, SIDE, WALKWAY, WALKWAY_LABELS, apply_settings
from .data import load_take
from .signals import sync_flags
from .fit import audit, decide_status, take_flags


# Takes reviewed by hand: the Xsens reference is suspect though no automatic check can decide it. The flag is
# published with them; no correction is withheld.
MANUAL_TAKE_FLAGS = {
    'WPD015/FreeWalk': ['Xsens possibly faulty'],
    'WPD017s2/SelfPace': ['Xsens possibly faulty'],
}


def aligned_how():
    """How the curves the breakpoint search, the correction, the NCC and the residual use are smoothed."""
    smoothing = (f'both sides component-filtered at {S.FIT_LP_HZ:g} Hz before the magnitude' if S.FIT_LP_HZ > 0
                 else 'unfiltered')
    return smoothing + '; insole acc: ' + acceleration_description()


def page_curve_toggle():
    """The take page's curves toggle button (label, tooltip) for pageshell.toolbar()."""
    lp = f' (LP {S.IMU_LOWPASS_HZ:g} Hz)' if S.IMU_LOWPASS_HZ > 0 else ''
    return ('curves used for alignment', f'on: the insole and Xsens curves {aligned_how()}, what the breakpoint '
                                         'search, the correction, the NCC and the residual use, and the checks '
                                         f'low-passed as their NCC compares them; off: as released{lp}')


def walkway_note(wx):
    """A line on the walkway on the Xsens clock (walkway_fit() against the corrected forces, both feet): its
    offset and rate, NCC peak margin, time on the mat and offset pass by pass."""
    fit = wx and wx['xsens']
    if fit is None:
        return f'walkway on the Xsens clock: both feet on the mat for less than {S.WX_MIN_COVER_S:g} s'
    passes = ', '.join(f'{lag:.0f}' for _, lag, r in wx['passes'] if r >= S.WX_PASS_MIN_NCC)
    return (f'walkway on the Xsens clock {fit["offsets"][0]:.1f} ms, {fit["rates"][0]:.0f} ppm (margin '
            f'{fit["margin"]:.2f}, {wx["cover_s"]:.1f} s on the mat)'
            + (f'; {", ".join(fit["flags"])}' if fit['flags'] else '') + (f'; per pass {passes} ms' if passes else ''))


def build_panels(data):
    """Everything to draw for one take (a takefigure.Panels, top to bottom) and the per-take results for the index
    and the alignment file."""
    sig, res = audit(data)
    for foot in FEET:
        res[foot]['flags'] = fitting.quality_flags(res[foot]) + sync_flags(res['sync'][foot])
    status = decide_status(data, res)
    n = data['n']
    t = np.arange(n) / FPS
    lp = f' (LP {S.IMU_LOWPASS_HZ:g} Hz)' if S.IMU_LOWPASS_HZ > 0 else ''
    smoothed = f', LP {S.FIT_LP_HZ:g} Hz' if S.FIT_LP_HZ > 0 else ''
    lp_ncc = f', {S.NCC_LP_HZ:g} Hz LP'
    panels = takefigure.Panels()

    def note(foot):
        """A foot's correction note: per segment its offset and rate, the NCC, margin, each channel's NCC, where
        its first / last sample lands against the walkway's frames, and its quality flags."""
        r, flags = res[foot], res[foot]['flags']
        has = sig[foot]['data']
        a, b = int(np.argmax(has)), int(n - 1 - np.argmax(has[::-1]))
        return (f'{figures.PAIR_LABELS[foot]}: {figures.correction_note(r)}{figures.channel_note(r["ncc_channels"])}'
                f' · insole {r["tau"][a]:.2f} to {r["tau"][b]:.2f} s of 0 to {t[-1]:.2f} s'
                + (f' · flags: {", ".join(flags)}' if flags else ''))

    def foot_panel(foot, key, symbol, ylabel, title=None):
        """The insole ``symbol`` of a foot (sig[foot][key] as displayed, [key + '_lp'] as used for alignment)
        against the Xsens DorsalFoot's and corrected."""
        s, label = sig[foot], figures.PAIR_LABELS[foot]
        p = panels.add('feet', S.FOOT_GROUP_HEIGHT, title, ylabel, pairs=(foot,))
        p['lines'] += figures.view_lines(t, s[key], s[f'{key}_lp'], f'{label} insole {symbol}{lp}',
                                         figures.SENSOR_COLOR, f'{label} insole {symbol}{smoothed}', ends=True)
        p['lines'] += figures.view_lines(t, s[f'x{key}'], s[f'x{key}_lp'], f'Xsens DorsalFoot {symbol}{lp}',
                                         figures.REFERENCE_COLOR, f'Xsens DorsalFoot {symbol}{smoothed}', ends=True)
        p['lines'] += figures.corrected_views(res[foot], s[key], s[f'{key}_lp'], 'corrected', figures.CORRECTED_COLOR,
                                              ends=True)
        takefigure.percentile_ylim(p)
        return p

    # Feet: per foot |acc| and |angular velocity|, then | difference | of |acc| of both
    title = ('Feet: insole IMU vs Xsens DorsalFoot IMU',
             f'per foot |acc| and |ω|, then | difference | of |acc|; fitted on {figures.fitted_on()}')
    for i, foot in enumerate(FEET):
        p = foot_panel(foot, 'acc', '|acc|', 'm/s<sup>2</sup>', title if i == 0 else None)
        p['note'] = note(foot)
        foot_panel(foot, 'angvel', '|ω|', 'rad/s')
    p = panels.add('feet', S.FOOT_GROUP_HEIGHT, pairs=tuple(FEET))
    p['rangemode'] = 'tozero'          # autoranged on the curves of the view shown
    for foot in FEET:
        s = sig[foot]
        p['lines'] += figures.view_lines(t, np.abs(s['acc'] - s['xacc']), np.abs(s['acc_lp'] - s['xacc_lp']),
                                         figures.PAIR_LABELS[foot], figures.released(foot))
    for foot in FEET:
        s, r = sig[foot], res[foot]
        ok = sigproc.valid_at(s['xsens_ok'], r['tau'], FPS)
        at = lambda x: np.where(ok, sigproc.at_times(sigproc.bridge_gaps(x), r['tau'], FPS), np.nan)
        p['lines'] += figures.corrected_views(r, np.abs(s['acc'] - at(s['xacc'])),
                                              np.abs(s['acc_lp'] - at(s['xacc_lp'])),
                                              f'{figures.PAIR_LABELS[foot]} corrected', figures.PAIR_COLORS[foot])

    takefigure.breakpoint_panels(panels, 'feet breakpoints', S.BREAKPOINT_GROUP_HEIGHT,
                                 ('Feet breakpoint search: residual removed by a split at k, per foot',
                                  figures.BREAKPOINT_SUBTITLE, figures.CHECK_SUBTITLE),
                                 {foot: res[foot] for foot in FEET})

    # Walkway check
    force = res['force']
    wx = res['checks']['walkway_xsens']
    for i, (foot, key) in enumerate(WALKWAY.items()):
        c, f = res['checks'][key], force[foot]
        p = panels.add('walkway', S.WALKWAY_GROUP_HEIGHT,
                       ('Walkway: insole force vs walkway foot pressure (validation)',
                        'the pressure scaled to the force; NCC per pass over the mat, first to last contact (shaded: '
                        'outside the passes); corrected: the force moved by the foot’s correction',
                        walkway_note(wx))
                       if i == 0 else None, ylabel='N', pairs=(foot,))
        p['lines'] += figures.view_lines(t, f['raw'], f['lp'], f'{figures.PAIR_LABELS[foot]} force',
                                         figures.SENSOR_COLOR, f'{figures.PAIR_LABELS[foot]} force{lp_ncc}')
        if c is None:
            p['note'] = f'{WALKWAY_LABELS[key]}: the foot is on the mat for less than {S.WALKWAY_MIN_S:g} s'
        else:
            near = c['near']
            k = np.nanpercentile(f['lp'][near], 99) / max(np.nanpercentile(c['lp'][near], 99), 1e-9)
            p['lines'] += figures.view_lines(t, c['raw'] * k, c['lp'] * k, f'walkway pressure × {k:.2g}',
                                             figures.REFERENCE_COLOR, f'walkway pressure × {k:.2g}{lp_ncc}')
            p['bands'] += [(a / FPS, (a + m) / FPS, 'off mat') for a, m in sigproc.runs(~near)]
            p['note'] = (f'{WALKWAY_LABELS[key]}: NCC {c["ncc"][0]:.3f} → {c["ncc"][1]:.3f} · on the mat '
                         f'{c["cover_s"]:.1f} s')
        p['lines'] += figures.view_lines(t, f['raw_corrected'], f['lp_corrected'], 'corrected', figures.CORRECTED_COLOR)

    # Newton check
    c, total = res['checks']['lowerback'], force['total']
    unit = 'N/kg' if force['weight_known'] else 'N / (median / g), no body weight'
    p = panels.add('newton', title=('Newton: insole force sum vs L4/L5 vertical acc (validation)',
                                    f'(F_L + F_R) in {unit} vs g + LowerBack FreeAcc_U (Xsens, earth frame); '
                                    'corrected: each foot moved by its correction'),
                   ylabel='N/kg, m/s<sup>2</sup>', pairs=tuple(FEET))
    p['lines'] += figures.view_lines(t, total['raw'], total['lp'], 'F_L + F_R', figures.SENSOR_COLOR,
                                     f'F_L + F_R{lp_ncc}')
    if c is not None:
        p['lines'] += figures.view_lines(t, c['raw'], c['lp'], 'g + L4/L5 a_z', figures.REFERENCE_COLOR,
                                         f'g + L4/L5 a_z{lp_ncc}')
        p['note'] = f'NCC {c["ncc"][0]:.3f} → {c["ncc"][1]:.3f}'
    else:
        p['note'] = 'no LowerBack Xsens'
    p['lines'] += figures.view_lines(t, total['raw_corrected'], total['lp_corrected'], 'corrected',
                                     figures.CORRECTED_COLOR)
    takefigure.percentile_ylim(p)

    # NCC delta
    p = takefigure.ncc_delta_panel(panels, FEET)
    for foot in FEET:
        s, r = sig[foot], res[foot]
        ref_ok = sigproc.valid_on_grid(s['xsens_ok'], t, r['tau'])
        c_, delta = sigproc.sliding_ncc_with_gaps(s['fit'], r['ref_at'], FPS,
                                                S.NCC_MAX_GAP_S, s['data'], ref_ok)
        takefigure.ncc_delta_curves(p, foot, figures.PAIR_LABELS[foot],
                                    sigproc.sliding_ncc_with_gaps(s['fit'], s['fit_ref'], FPS,
                                                                S.NCC_MAX_GAP_S, s['data'], s['xsens_ok']),
                                    (np.interp(c_, t, r['tau']), delta))
    if c is not None:
        takefigure.ncc_delta_curves(p, 'Force', 'force sum vs L4/L5',
                                    *(sigproc.sliding_ncc_with_gaps(y, c['raw'], FPS, S.NCC_MAX_GAP_S)
                                      for y in (total['raw'], total['raw_corrected'])))
    takefigure.ncc_delta_gap_bands(p, S.NCC_MAX_GAP_S)
    takefigure.ncc_delta_range(p)

    # Correction search: a wide row per segment of each foot; then the walkway on the Xsens clock's
    rows = [(res[foot], j, takefigure.segment_row_title(figures.PAIR_LABELS[foot], res[foot], j, a / FPS, b / FPS,
                                                        res[foot]['centres'][j]))
            for foot in FEET for j, (a, b) in enumerate(res[foot]['segs'])]
    wx_fit = wx and wx['xsens']
    if wx_fit:
        e = wx_fit['ellipses'][0]
        rows.append((wx_fit, 0, (
            f'Walkway on the Xsens clock (both feet against their corrected forces, {wx["cover_s"]:.1f} s on the mat): '
            f'offset at {wx_fit["centres"][0]:.1f} s; rates every {S.WX_RATES_PPM.coarse_step:g} ppm (fine '
            f'{S.WX_RATES_PPM.fine_step:g}), shift searched within ±{wx_fit["max_shift_s"]:.2f} s ('
            + (f'{S.WX_MAX_SHIFT_STRIDE:g} of its {wx["stride_s"]:.2f} s stride' if wx['stride_s']
               else 'no periodic gait')
            + f'); NCC {wx_fit["ncc"][0]:.3f} → {wx_fit["ncc"][1]:.3f}, margin {wx_fit["margin"]:.2f}'
            + (f'; peak ellipse {e["area"]:.0f} ms x ppm, tilt {e["tilt"]:.2f}' if e else '')
            + takefigure.inactive_note(wx_fit, 0))))
    takefigure.search_rows(panels, rows, S.SEARCH_ROW_HEIGHT)

    # The breakpoints; the Xsens error frames shaded gray on the feet panels.
    takefigure.breakpoint_marks(panels, {foot: takefigure.marks_of(res[foot]) for foot in FEET})
    for p in panels.timed():
        if p['group'] == 'feet':
            for foot in p['pairs']:
                p['bands'] += [(a / FPS, (a + m) / FPS, 'Xsens error')
                               for a, m in sigproc.runs(data['feet'][foot]['xsens_bad'])]
    # The Xsens recording's holes and splices, on every time axis.
    cont = data['continuity']
    for p in panels.timed():
        p['bands'] += [(a / FPS, (a + m) / FPS, 'Xsens error') for a, m in cont['holes']]
        p['vlines'] += [dict(x=i / FPS, color=figures.GRAY, ls='dot', width=2,
                             label=f'Xsens splice {i / FPS:.2f} s') for i in cont['splices']]

    def ends(foot):
        has, tau = sig[foot]['data'], res[foot]['tau']
        a, b = int(np.argmax(has)), int(n - 1 - np.argmax(has[::-1]))
        return dict(first_released_s=a / FPS, last_released_s=b / FPS, first_s=float(tau[a]), last_s=float(tau[b]))

    keys = ('segs', 'cut_times', 'breakpoints', 'offsets', 'centres', 'rates', 'rate_widths', 'rate_spans',
            'offset_spans', 'ellipses', 'fit_status', 'fine_samples', 'rate_search', 'ncc', 'rms', 'margin', 'active', 'flags', 'ncc_channels', 'reporting', 'decision_metrics')
    nan2 = (float('nan'), float('nan'))
    checks = {key: (res['checks'][key]['ncc'] if res['checks'][key] else nan2) for key in WALKWAY_LABELS}

    def walkway_xsens(wx):
        """The walkway on the Xsens clock (and on the insoles' as released) for the summary."""
        if wx is None:
            return None
        fit = lambda f: None if f is None else dict(
            offset=f['offsets'][0], offset_span=f['offset_spans'][0], rate=f['rates'][0],
            rate_span=f['rate_spans'][0], centre=f['centres'][0], flags=f['flags'],
            fit_status=f['fit_status'][0], fine_samples=f['fine_samples'][0], rate_search=f['rate_search'][0],
            midpoint=(sum(f['segs'][0]) - 1) / (2 * FPS),
            ncc=f['ncc'], rms=f['rms'], margin=f['margin'], reporting=f['reporting'])
        return dict(cover_s=wx['cover_s'], stride_s=wx['stride_s'], max_shift_s=wx['max_shift_s'],
                    xsens=fit(wx['xsens']), released=fit(wx['released']), passes=wx['passes'])

    summary = ({foot: {key: res[foot][key] for key in keys} | {'ends': ends(foot), 'fps': FPS} for foot in FEET}
               | {'Newton': {ref: (res['checks'][ref]['ncc'] if res['checks'][ref] else nan2) for ref in NEWTON_REFS},
                  'walkway': checks, 'walkway_xsens': walkway_xsens(res['checks']['walkway_xsens']),
                  'n_frames': n, 'last_frame_s': float(t[-1]),
                  'insole_gaps': {SIDE[f]: data['feet'][f]['gaps'] for f in FEET},
                  'xsens_errors': {SIDE[f]: data['feet'][f]['xsens_errors'] for f in FEET}
                  | {'LowerBack': data['lowerback_errors']},
                  'continuity': cont,
                  'take_flags': take_flags(data, res) + status['flags'], 'native_units': data['native_units'],
                  'weight_kg': data['weight_kg'], 'status': status, 'shank_sync': res['sync']})
    summary['reporting'] = reporting.collect(res)
    summary['decision_metrics'] = reporting.collect_decisions(res)
    panels.reporting = summary['reporting']
    return panels, summary


def write_skipped_page(out, name, info, reason, prev_name, next_name):
    """A take that is not audited still gets a page and a search page (its reason), so the previous / next links
    of both run on."""
    for suffix in ('', '_search'):
        link = lambda x, text: f'<a href="../{x}{suffix}.html">{text}</a>' if x else f'<span>{text}</span>'
        out.with_name(f'{out.stem}{suffix}.html').write_text(
            f'<!doctype html><html>{pageshell.head_html()}<title>{name}</title></head><body><div id="toolbar">'
            f'{link(prev_name, "← " + (prev_name or "first take"))}{pageshell.SEP}'
            f'<a href="../index.html">index</a>{pageshell.SEP}{link(next_name, (next_name or "last take") + " →")}'
            f'</div><p style="font:14px sans-serif;margin:20px">{name} ({info["site"]}, {info["group"]}): '
            f'not audited, {reason}.</p></body></html>')


def flag_text(summary):
    """The take's quality flags per foot, as one line; '' if none."""
    parts = [f'{figures.PAIR_LABELS[f]} {", ".join(summary[f]["flags"])}' for f in FEET if summary[f]['flags']]
    return '; '.join(parts)


def status_banner(summary):
    """The banner on top of a take's pages when quality flags are present: advisory, not withholding."""
    flags = flag_text(summary)
    take = '; '.join(summary['take_flags'])
    both = '; '.join(x for x in (flags, take) if x)
    if not both:
        return ''
    return ('<div style="background:#FFF4DF;color:#6B4A12;border:1px solid #E5C07B;padding:6px 10px;margin:4px 0;'
            f'font:13px sans-serif"><b>Quality flags:</b> {both}. They are advisory: every fitted correction is '
            'shown, exported and applied; check the page before timing-sensitive use.</div>')


def page_job(job):
    """Write one take's page and its correction-search page; returns ('subject/task', info, per-take results
    or None, the reason it is not audited or None)."""
    subj, task, path, info, weight, out_dir, prev_name, next_name, settings = job
    apply_settings(settings)
    name = f'{subj}/{task}'
    out = out_dir / subj / f'{task}.html'
    out.parent.mkdir(parents=True, exist_ok=True)
    data = load_take(path)
    if data['reason']:
        write_skipped_page(out, name, info, data['reason'], prev_name, next_name)
        return name, info, None, data['reason']
    data['weight_kg'], data['task'] = weight, task
    panels, summary = build_panels(data)
    summary['take_flags'] += MANUAL_TAKE_FLAGS.get(name, [])
    flags = summary['take_flags']
    title = (f'{name}  ({info["site"]}, {info["group"]}, ' + (f'{weight:g} kg' if weight else 'no body weight') + ')'
             + f'  · {summary["status"]["label"]}' + (f'  · {"; ".join(flags)}' if flags else ''))
    pageshell.write_pages(out_dir, subj, task, panels, title, f'{name}: correction search', prev_name, next_name,
                          page_curve_toggle(), banner=status_banner(summary))
    return name, info, summary, None
