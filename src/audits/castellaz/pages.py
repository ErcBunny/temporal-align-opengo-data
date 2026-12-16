"""Take pages: the insole/MVN and ForceShoe/MVN pairs, their force checks and correction searches."""

import numpy as np

from audit_core import figures, pageshell, sigproc, takefigure
from . import settings as S
from .data import load_take
from .fit import audit
from .results import summarize
from .settings import apply_settings


def pair_panels(panels, sig, res, fps, pairs, group, reference_label, title):
    """The released/aligned curves, difference and breakpoint search of a set of pairs."""
    t, rt = sig['t'], sig['t_reference']
    lp = f' (LP {S.IMU_LOWPASS_HZ:g} Hz)' if S.IMU_LOWPASS_HZ > 0 else ''
    smoothed = ', smoothed like MVN' if S.MATCH_OMC else ''

    def panel(pair, sensor, reference, symbol, ref_label, ylabel, title=None):
        p = panels.add(group, S.FOOT_GROUP_HEIGHT, title, ylabel, pairs=(pair,))
        label = figures.PAIR_LABELS[pair]
        p['lines'] += figures.view_lines(t, *sensor, f'{label} {symbol}{lp}', figures.SENSOR_COLOR,
                                         f'{label} {symbol}{smoothed}', ends=True)
        p['lines'] += figures.view_lines(rt, *reference, ref_label, figures.REFERENCE_COLOR,
                                         f'{ref_label}, glitches out', ends=True)
        p['lines'] += figures.corrected_views(res[pair], *sensor, 'corrected',
                                              figures.CORRECTED_COLOR, ends=True)
        takefigure.percentile_ylim(p)
        return p

    for i, pair in enumerate(pairs):
        s, r = sig[pair], res[pair]
        for j, c in enumerate(sigproc.FOOT_CHANNEL_NAMES):
            symbol = sigproc.FOOT_CHANNEL_SYMBOLS[c]
            p = panel(pair, (s['display'][c], s['aligned'][c]),
                      (s['native_reference_released'][c], s['native_reference'][c]), symbol,
                      f'{reference_label} |acc + g|' if c == 'acc' else f'{reference_label} |ω|',
                      'm/s<sup>2</sup>' if c == 'acc' else 'rad/s', title if i == 0 and j == 0 else None)
            if j == 0:
                p['note'] = (figures.PAIR_LABELS[pair] + ': ' + figures.correction_note(r)
                             + figures.channel_note(r['ncc_channels']))

    p = panels.add(group, S.FOOT_GROUP_HEIGHT, pairs=tuple(pairs))
    p['rangemode'] = 'tozero'
    for pair in pairs:
        s = sig[pair]
        a, am, ref = s['display']['acc'], s['aligned']['acc'], s['reference']['acc']
        p['lines'] += figures.view_lines(t, np.abs(a - ref), np.abs(am - ref),
                                         figures.PAIR_LABELS[pair], figures.released(pair))
    for pair in pairs:
        s, r = sig[pair], res[pair]
        a, am, ref = s['display']['acc'], s['aligned']['acc'], s['reference']['acc']
        at = sigproc.at_times(ref, r['tau'], fps, ref_use=s['ref_valid'])
        p['lines'] += figures.corrected_views(r, np.abs(a - at), np.abs(am - at),
                                              figures.PAIR_LABELS[pair] + ' corrected',
                                              figures.PAIR_COLORS[pair])
    takefigure.breakpoint_panels(panels, group + ' breakpoints', S.BREAKPOINT_GROUP_HEIGHT,
        (title[0] + ' breakpoint search', figures.BREAKPOINT_SUBTITLE, figures.CHECK_SUBTITLE),
        {pair: res[pair] for pair in pairs})


def newton_panel(panels, name, sig, newton, title, force_label):
    rt = sig['t_reference']
    # The marks of a Newton panel must show the corrections its force sum follows.
    pairs = S.FORCESHOE_PAIRS if name == 'forceshoe' else sigproc.FEET
    p = panels.add('newton ' + name, title=title, ylabel='m/s<sup>2</sup>', pairs=tuple(pairs))
    p['lines'] += figures.view_lines(rt, newton['raw_released'], newton['force_released'],
                                     force_label, figures.SENSOR_COLOR, force_label + f', {S.NCC_LP_HZ:g} Hz LP')
    p['lines'] += figures.view_lines(rt, sig['newton_reference'], newton['reference_lp'],
                                     'MVN CoM g + a_z', figures.REFERENCE_COLOR,
                                     f'MVN CoM g + a_z, {S.NCC_LP_HZ:g} Hz LP')
    p['lines'] += figures.view_lines(rt, newton['raw_corrected'], newton['force_lp'],
                                     'corrected', figures.CORRECTED_COLOR)
    before, after = next(iter(newton['ncc'].values()))
    p['note'] = (f"Paired NCC {before:.3f} → {after:.3f}; {newton['support_frames']} common frames. "
                 'Waveform check only; external contacts are unmeasured.')


def cross_panel(panels, foot, cross, fps):
    rt = np.arange(len(cross['before'])) / fps
    p = panels.add('insole vs ForceShoe', title=(f'{figures.PAIR_LABELS[foot]}: Moticon force vs ForceShoe Fz sum',
        'ForceShoe stays at the author-synchronized placement; Moticon follows its own correction'),
        ylabel='N', pairs=(foot,))
    for raw, lp, name, color in (
        (cross['raw_before'], cross['before'], 'Moticon author sync', figures.SENSOR_COLOR),
        (cross['raw_reference'], cross['reference'], 'ForceShoe anterior + posterior Fz', figures.REFERENCE_COLOR),
        (cross['raw_after'], cross['after'], 'Moticon corrected', figures.CORRECTED_COLOR)):
        p['lines'] += figures.view_lines(rt, raw, lp, name, color, name + f', {S.NCC_LP_HZ:g} Hz LP')
    before, after = cross['ncc']
    p['note'] = (f'Paired NCC {before:.3f} → {after:.3f}; ForceShoe fixed; '
                 'the author baseline uses left-foot force, so this is conditional.')


def build_panels(data, *, sig=None, res=None, summary=None):
    fps = data['fps']
    if sig is None or res is None:
        sig, res = audit(data)
    if summary is None:
        summary = summarize(data, sig, res)
    panels = takefigure.Panels()
    pair_panels(panels, sig, res, fps, sigproc.FEET, 'insole',
                'author-synchronized MVN foot', ('Insole IMU vs MVN foot',
                'per foot |acc| and |ω|, then | difference | of |acc|; fitted on ' + figures.fitted_on()))
    pair_panels(panels, sig, res, fps, S.FORCESHOE_PAIRS, 'forceshoe',
                'author-synchronized MVN foot', ('ForceShoe IMU vs MVN foot',
                'posterior ForceShoe |acc| and |ω| vs the heel-center extension point'))
    newton_panel(panels, 'insole', sig, res['Newton'],
                 ('Newton: insole force sum vs MVN CoM vertical acceleration (validation)',
                  'Author-baseline waveform check; seats, hands and other contacts are unmeasured'),
                 'F_L + F_R')
    newton_panel(panels, 'forceshoe', sig, res['Newton_ForceShoe'],
                 ('Newton: ForceShoe force sum vs MVN CoM vertical acceleration (validation)',
                  'Each ForceShoe follows its own correction; right force includes the published offset'),
                 'ForceShoe F_L + F_R')
    for foot in sigproc.FEET:
        cross_panel(panels, foot, res['InsoleForceShoe'][foot], fps)
    p = takefigure.ncc_delta_panel(panels, S.PAIRS)
    for pair in S.PAIRS:
        s, r = sig[pair], res[pair]
        diagnostic = lambda x, ref: sigproc.sliding_ncc_with_gaps(x, ref, fps, S.NCC_MAX_GAP_S, valid_a=s['valid'])
        (c, d), (_, da) = (diagnostic(x, s['fit_ref']) for x in (s['shown'], s['fitted']))
        (c2, d2), (_, da2) = (diagnostic(x, r['ref_at']) for x in (s['shown'], s['fitted']))
        takefigure.ncc_delta_curves(p, pair, figures.PAIR_LABELS[pair], (c, d, da),
                                    (np.interp(c2, sig['t'], r['tau']), d2, da2))
    takefigure.force_sum_delta(p, res['Newton'], sig['newton_reference'], fps,
                               origin_s=0., reference_label='MVN CoM')
    takefigure.ncc_delta_gap_bands(p, S.NCC_MAX_GAP_S)
    takefigure.ncc_delta_range(p)
    rows = [(res[pair], j, takefigure.segment_row_title(
        figures.PAIR_LABELS[pair], res[pair], j, a / fps, b / fps, res[pair]['centres'][j]))
        for pair in S.PAIRS for j, (a, b) in enumerate(res[pair]['segs'])]
    takefigure.search_rows(panels, rows, S.SEARCH_ROW_HEIGHT,
                           steps=figures.coarse_steps_text(sites='no additional IMU sites'))
    takefigure.breakpoint_marks(panels, {pair: takefigure.marks_of(res[pair], sig[pair]['valid'])
                                         for pair in S.PAIRS})
    panels.reporting = summary['reporting']
    return panels


def page_job(job):
    subject, take, path, out_dir, previous, following, settings = job
    apply_settings(settings)
    data = load_take(path)
    sig, res = audit(data)
    summary = summarize(data, sig, res)
    panels = build_panels(data, sig=sig, res=res, summary=summary)
    name = f'{subject}/{take}'
    out = pageshell.write_pages(out_dir, subject, take, panels, f'{name} Castellaz ADL',
                                name + ': correction search', previous, following,
                                pageshell.page_curve_toggle(figures.smoothed_like_omc(), filtered=True),
                                max_points=S.MAX_POINTS or None)
    return out, name, take, summary
