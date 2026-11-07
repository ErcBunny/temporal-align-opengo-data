"""The pages of one HUMAPS-4D take: its figure (build_panels(), audit_core.takefigure) and page_job(), the work of one
worker process."""

import re

import numpy as np

from audit_core import reporting, figures, fitting, pageshell, sigproc, takefigure

from . import settings as S
from .settings import FEET, NEWTON_LABELS, apply_settings, site_joints
from .data import SENSOR_FILES, load_take
from .signals import ncc_force_valid, ncc_pairs, sensor_fps
from .fit import audit


def build_panels(data):
    """Everything to draw for one take (a takefigure.Panels, top to bottom) and the per-take results."""
    sig, res = audit(data)
    for name in fitting.pairs():
        res[name]['flags'] = (fitting.quality_flags(res[name])
                              + ([] if sig.get(f'{name}_flat', True) else ['no flat stance']))
    fps_o = data['fps']['omc']
    t_o = sig['t_omc']
    lp = f' (LP {S.IMU_LOWPASS_HZ:g} Hz)' if S.IMU_LOWPASS_HZ > 0 else ''
    panels = takefigure.Panels()

    def note(name):
        """A pair's correction note, with its first / last sample as corrected against the OMC's and its
        quality flags."""
        flags, tau = res[name]['flags'], res[name]['tau']
        channels = figures.channel_note(res[name]['ncc_channels']) if name in FEET else ''
        return (f'{figures.PAIR_LABELS[name]}: {figures.correction_note(res[name])}{channels} · ends vs OMC: '
                f'{tau[0] * 1000:.0f} / {(tau[-1] - t_o[-1]) * 1000:.0f} ms'
                + (f' · flags: {", ".join(flags)}' if flags else ''))

    smoothed = ', smoothed like OMC' if S.MATCH_OMC else ''
    # per pair: the sensor acc magnitude as displayed and as used for alignment
    acc = {name: (sig[f'{name}_acc'], sig[f'{name}_acc_matched']) for name in fitting.pairs()}

    def foot_panel(foot, sensor, reference, symbol, ref_label, ylabel, title=None):
        """The insole ``symbol`` of a foot (``sensor``: as displayed, as used for alignment) against the OMC's
        (``reference``, on the OMC frames: as released, glitches filtered out) and corrected."""
        t, label = sig[f'{foot}_t'], figures.PAIR_LABELS[foot]
        p = panels.add('feet', S.FOOT_GROUP_HEIGHT, title, ylabel, pairs=(foot,))
        p['lines'] += figures.view_lines(t, *sensor, f'{label} insole {symbol}{lp}', figures.SENSOR_COLOR,
                                         f'{label} insole {symbol}{smoothed}', ends=True)
        p['lines'] += figures.view_lines(t_o, *reference, ref_label, figures.REFERENCE_COLOR,
                                         f'{ref_label}, glitches out', ends=True)
        p['lines'] += figures.corrected_views(res[foot], *sensor, 'corrected', figures.CORRECTED_COLOR, ends=True)
        takefigure.percentile_ylim(p)
        return p

    # Feet: per foot |acc| and |angular velocity|, then | difference | of |acc| of both
    title = ('Feet: insole IMU vs OMC foot',
             f'per foot |acc| and |ω|, then | difference | of |acc|; OMC acc {S.FOOT_SOLE_M * 100:g} cm along the '
             f'sole from the ball; fitted on {figures.fitted_on()}')
    for i, foot in enumerate(FEET):
        p = foot_panel(foot, acc[foot], (sig[f'{foot}_ref_released'], sig[f'{foot}_ref']), '|acc|', 'OMC |acc + g|',
                       'm/s<sup>2</sup>', title if i == 0 else None)
        p['note'] = note(foot)
        foot_panel(foot, (sig[f'{foot}_angvel'], sig[f'{foot}_angvel_matched']),
                   (sig[f'{foot}_ref_angvel_released'], sig[f'{foot}_ref_angvel']), '|ω|', 'OMC |ω|', 'rad/s')
    p = panels.add('feet', S.FOOT_GROUP_HEIGHT, pairs=tuple(FEET))
    p['rangemode'] = 'tozero'          # autoranged on the curves of the view shown
    for foot in FEET:
        p['lines'] += figures.view_lines(sig[f'{foot}_t'], *(np.abs(a - sig[f'{foot}_ref_at0']) for a in acc[foot]),
                                         figures.PAIR_LABELS[foot], figures.released(foot))
    for foot in FEET:
        r = res[foot]
        ref_at = sigproc.at_times(sigproc.bridge_gaps(sig[f'{foot}_ref_at0']), r['tau'], data['fps']['insole'])
        p['lines'] += figures.corrected_views(r, *(np.abs(a - ref_at) for a in acc[foot]),
                                              f'{figures.PAIR_LABELS[foot]} corrected', figures.PAIR_COLORS[foot])

    takefigure.breakpoint_panels(panels, 'feet breakpoints', S.BREAKPOINT_GROUP_HEIGHT,
                                 ('Feet breakpoint search: residual removed by a split at k, per foot',
                                  figures.BREAKPOINT_SUBTITLE, figures.CHECK_SUBTITLE),
                                 {foot: res[foot] for foot in FEET})

    # Newton check
    refs = ' and '.join(NEWTON_LABELS[r] for r in S.NEWTON_REFS)
    p = panels.add('newton', title=('Newton: insole force sum vs centre-of-mass vertical acc (validation)',
                                    f'(F_L + F_R) in N/kg vs g + a_z of the OMC {refs}; corrected: each foot moved '
                                    'by its correction'),
                   ylabel='N/kg, m/s<sup>2</sup>', pairs=tuple(FEET))
    ncc, newton, lp_ncc = res['Newton']['ncc'], res['Newton'], f', {S.NCC_LP_HZ:g} Hz LP'
    p['lines'] += figures.view_lines(t_o, newton['raw_released'], newton['force_released'], 'F_L + F_R',
                                     figures.SENSOR_COLOR, f'F_L + F_R{lp_ncc}')
    for ref, color in zip(S.NEWTON_REFS, figures.NEWTON_COLORS):
        y, label = sig['newton_refs'][ref], f'{NEWTON_LABELS[ref]} g + a_z'
        p['lines'] += figures.view_lines(t_o, y, sigproc.lowpass(y, fps_o), label, color, label + lp_ncc)
    p['lines'] += figures.view_lines(t_o, newton['raw_corrected'], newton['force_lp'], 'corrected',
                                     figures.CORRECTED_COLOR)
    p['note'] = 'NCC ' + '; '.join(f'{NEWTON_LABELS[r]} {ncc[r][0]:.3f} → {ncc[r][1]:.3f}' for r in S.NEWTON_REFS)

    # IMU sites
    for site in S.IMU_SITES:
        r, label, t = res[site], figures.PAIR_LABELS[site], sig[f'{site}_t']
        side, j1, j2 = site_joints(site)
        p = panels.add(f'imu {site}', S.SITE_GROUP_HEIGHT,
                       (f'{label} Delsys IMU acc magnitude vs OMC',
                        f'on the insoles\' trigger chain; |acc| (each axis clipped at ±2 g) vs OMC |a + g z| '
                        f'{S.SITE_POINT:g} of the way along {side} {j1}-{j2}'),
                       pairs=(site,))
        p['lines'] += figures.view_lines(t, *acc[site], f'{label} IMU |acc|{lp}', figures.SENSOR_COLOR,
                                         f'{label} IMU |acc|{smoothed}', ends=True)
        p['lines'].append(figures.line(t_o, sig[f'{site}_ref'], 'OMC |acc + g|', figures.REFERENCE_COLOR, ends=True))
        p['lines'] += figures.corrected_views(r, *acc[site], 'corrected', figures.CORRECTED_COLOR, ends=True)
        p['note'] = note(site)
        takefigure.percentile_ylim(p)
        p = panels.add(f'imu {site}', S.SITE_GROUP_HEIGHT, pairs=(site,))
        p['rangemode'] = 'tozero'
        p['lines'] += figures.view_lines(t, *(np.abs(a - sig[f'{site}_ref_at0']) for a in acc[site]), label,
                                         figures.released(site))
        p['lines'] += figures.corrected_views(r, *(np.abs(a - r['ref_at'][:, 0]) for a in acc[site]),
                                              f'{label} corrected', figures.PAIR_COLORS[site])

    if S.IMU_SITES:
        labels = ', '.join(figures.PAIR_LABELS[site] for site in S.IMU_SITES)
        takefigure.breakpoint_panels(panels, 'imu breakpoints', S.BREAKPOINT_GROUP_HEIGHT,
                                     (f'IMU breakpoint search (Delsys): residual removed by a split at k, {labels}',
                                      figures.BREAKPOINT_SUBTITLE, figures.CHECK_SUBTITLE),
                                     {site: res[site] for site in S.IMU_SITES})

    # NCC delta: the force sum low-passed in both views (one curve), the pairs a curve per view
    p = takefigure.ncc_delta_panel(panels, fitting.pairs())
    for key, (label, a, a_aligned, b, fps) in ncc_pairs(sig, res).items():
        if key == 'Force':
            before, after = ncc_force_valid(sig, res)
            ref_valid = sig['newton_valid'][S.NEWTON_REFS[0]]
            takefigure.ncc_delta_curves(p, key, label,
                sigproc.sliding_ncc_with_gaps(a, b, fps, S.NCC_MAX_GAP_S, before, ref_valid),
                sigproc.sliding_ncc_with_gaps(res['Newton']['raw_corrected'], b, fps,
                                            S.NCC_MAX_GAP_S, after, ref_valid))
            continue
        valid = sig[f'{key}_data'].copy()
        if key in FEET:
            raw = data['insoles']['feet'][key]
            valid &= np.isfinite(raw['acc']).all(axis=1) & np.isfinite(raw['gyr']).all(axis=1)
        else:
            valid &= np.isfinite(data['imu']['acc'][key]).all(axis=1)
        ref_valid = sig[f'{key}_omc_valid']
        before = sigproc.valid_on_grid(ref_valid, t_o, sig[f'{key}_t'])
        after = sigproc.valid_on_grid(ref_valid, t_o, res[key]['tau'])
        diagnostic = lambda x, ref, ok: sigproc.sliding_ncc_with_gaps(
            x, ref, fps, S.NCC_MAX_GAP_S, valid, ok)
        (c, delta), (_, delta_aligned) = (diagnostic(x, b, before) for x in (a, a_aligned))
        (c2, delta2), (_, delta2_aligned) = (diagnostic(x, res[key]['ref_at'], after) for x in (a, a_aligned))
        # window centres at their corrected times
        takefigure.ncc_delta_curves(p, key, label, (c, delta, delta_aligned),
                                    (np.interp(c2, sig[f'{key}_t'], res[key]['tau']), delta2, delta2_aligned))
    takefigure.ncc_delta_gap_bands(p, S.NCC_MAX_GAP_S)
    takefigure.ncc_delta_range(p)

    rows = []
    for name in fitting.pairs():
        fps = sensor_fps(data, name)
        rows += [(res[name], j, takefigure.segment_row_title(figures.PAIR_LABELS[name], res[name], j, a / fps, b / fps,
                                                             res[name]['centres'][j]))
                 for j, (a, b) in enumerate(res[name]['segs'])]
    takefigure.search_rows(panels, rows, S.SEARCH_ROW_HEIGHT, figures.coarse_steps_text(sites='IMU sites'))
    takefigure.breakpoint_marks(panels, {name: takefigure.marks_of(res[name]) for name in fitting.pairs()})
    # The OMC time left out for a panel's pairs (the frames the skeleton lost a joint of their references,
    # with their margin), shaded gray; the Newton and NCC delta panels also show their Newton references'.
    for p in panels.timed():
        bad = np.zeros(len(t_o), bool)
        for name in p['pairs']:
            bad |= ~sig[f'{name}_omc_valid']
        if p['group'] in ('newton', 'ncc delta'):
            for ref in S.NEWTON_REFS:
                bad |= ~sig['newton_valid'][ref]
        p['bands'] += [(a / fps_o, (a + k) / fps_o, 'OMC lost') for a, k in sigproc.runs(bad)]
    # The triggers: one starts and one stops every system (the paper), so each stream's first and last
    # sample mark them (on the OMC clock; the markers on the curves' ends).
    omc_last = t_o[-1]
    ends = {name: dict(first_s=float(res[name]['tau'][0]), last_s=float(res[name]['tau'][-1]),
                       last_released_s=float(sig[f'{name}_t'][-1])) for name in fitting.pairs()}
    keys = ('segs', 'cut_times', 'breakpoints', 'offsets', 'centres', 'rates', 'rate_widths', 'rate_spans',
            'offset_spans', 'ellipses', 'fit_status', 'fine_samples', 'rate_search', 'ncc', 'rms', 'margin', 'active', 'flags', 'ncc_channels', 'ball_ncc', 'reporting', 'decision_metrics')
    summary = ({name: {key: res[name][key] for key in keys if key in res[name]}
                | {'ends': ends[name], 'fps': sensor_fps(data, name)}
                for name in fitting.pairs()}
               | {'Newton': res['Newton']['ncc'], 'fps_check': res['fps_check'], 'fps': fps_o,
                  'n_frames': len(t_o), 'n_frames_insole': len(sig[f'{FEET[0]}_t']), 'omc_last_s': float(omc_last),
                  'insole_gaps': data['insoles']['gaps'], 'omc_gaps': data['skeleton']['gaps'],
                  'feet_difference_ms': res['feet_difference_ms'], 'time0': data['time0'],
                  'foot_pitch_deg': {foot: sig[f'{foot}_pitch_deg'] for foot in FEET}})
    summary['reporting'] = reporting.collect(res)
    summary['decision_metrics'] = reporting.collect_decisions(res)
    panels.reporting = summary['reporting']
    return panels, summary


def page_job(job):
    """Write one take's page and its correction-search page; returns (page path, 'subj/take',
    per-take results). ``duplicates``: (kind, the other takes) per file of the take that is
    byte-identical to other takes' (duplicate_files())."""
    subj, take, files, duplicates, out_dir, prev_name, next_name, settings = job
    apply_settings(settings)
    data = load_take(files)
    panels, summary = build_panels(data)
    summary['duplicates'] = duplicates
    m = data['measures']
    lost = sum(k for _, k, *_ in summary['omc_gaps'])
    same = '; '.join(f"{SENSOR_FILES[kind]} identical to {', '.join(others)}'s" for kind, others in duplicates)
    title = (f'{subj}/{take}  ({m["weight_kg"]:g} kg, {m["gender"]})'
             + (f'  · OMC lost a joint in {lost} frames (shaded gray where a pair uses it, left out)' if lost else '')
             + (f'  · {same}' if same else ''))
    out = pageshell.write_pages(out_dir, subj, take, panels, title, f'{subj}/{take}: correction search', prev_name,
                                next_name, pageshell.page_curve_toggle(figures.smoothed_like_omc(), filtered=True))
    return out, f'{subj}/{take}', summary


def foot_pose_note(foot, pitch, med, summary):
    """The page banner's explanation of a foot flagged 'foot pose off' (flag_foot_poses()): its standing
    pitch against its subject's other takes, what that means for its acc reference and what still holds the
    correction (``summary``: the take's, with each foot's per-channel NCCs and ball_ncc)."""
    s, other = summary[foot], summary[FEET[1 - FEET.index(foot)]]
    tilt = 'toes-down' if pitch > med else 'toes-up'
    acc, angvel = (s['ncc_channels'][c][1] for c in ('acc', 'angvel'))
    return (f"<b>{figures.PAIR_LABELS[foot]}: foot pose off.</b> Standing flat, the skeleton's ankle → ball axis "
            "points "
            f"{pitch:.0f}° down; in this subject's other takes {med:.0f}° (they agree to about 1°). For "
            f'this whole take the skeleton fits this foot {abs(pitch - med):.0f}° more {tilt}, most likely a '
            'displaced or mislabelled foot marker (the raw markers are not released). The acc reference point '
            f'({S.FOOT_SOLE_M * 100:g} cm along the sole from the ball, fixed to the skeleton’s foot) inherits '
            f'that tilt, so its |acc| fits worse (NCC {acc:.3f} at the corrected times); the ball joint, which does '
            f'not depend on the foot’s orientation, fits with NCC {s["ball_ncc"]:.3f} on its legacy diagnostic window (including the search-radius margin); this value is outside the paired reporting contract. A '
            f'constant tilt leaves |ω| unchanged (NCC {angvel:.3f}; the other foot’s '
            f'{other["ncc_channels"]["angvel"][1]:.3f}), so the correction stays anchored; a |ω| NCC well below '
            'the other foot’s means the fit is also off in a way that changes with the motion.')


def flag_foot_poses(results):
    """Adds the flag 'foot pose off' to a foot whose standing pitch (foot_point()) is more than
    QUALITY_MAX_PITCH_DEV_DEG off the median of its subject's takes (a property of the subject's skeleton
    model: it varies by ~1 deg between takes), i.e. the skeleton's foot is solved in another pose for much
    of the take; its reference point and NCC are then off. Needs 3 or more of the subject's takes among
    those run. Returns {'subj/take': [text]} for the pages (mark_pages())."""
    notes = {}
    for foot in FEET:
        by_subject = {}
        for _, name, summary in results:
            by_subject.setdefault(name.split('/')[0], []).append((name, summary))
        for runs_ in by_subject.values():
            if len(runs_) < 3:
                continue
            med = float(np.median([s_['foot_pitch_deg'][foot] for _, s_ in runs_]))
            for name, s_ in runs_:
                pitch = s_['foot_pitch_deg'][foot]
                if abs(pitch - med) > S.QUALITY_MAX_PITCH_DEV_DEG and 'foot pose off' not in s_[foot]['flags']:
                    s_[foot]['flags'].append('foot pose off')
                    notes.setdefault(name, []).append(foot_pose_note(foot, pitch, med, s_))
    return notes


def withheld_text(withheld):
    """'insoles.csv is a copy of ...: L foot, R foot, Newton withheld', one entry per reason."""
    by_reason = {}
    for name, reason in withheld.items():
        by_reason.setdefault(reason, []).append(figures.PAIR_LABELS.get(name, name))
    return [f'{reason}: {", ".join(names)} withheld' for reason, names in by_reason.items()]


def mark_pages(results, notes):
    """A banner at the top of the page and the search page of each take with withheld results
    (withhold_duplicates(): the curves of those pairs are drawn, but compare another recording) or with
    ``notes`` found after its page was written (flag_foot_poses())."""
    for out, name, summary in results:
        lines = []
        if summary['withheld']:
            lines.append('<br>'.join(withheld_text(summary['withheld']))
                         + ' (the index and the alignment file leave them out; the curves below compare two '
                         'different recordings)')
        lines += notes.get(name, [])
        if not lines:
            continue
        banner = ('<div style="background:#FDECEA;color:#8A1C1C;border:1px solid #E5A3A3;padding:6px 10px;'
                  'margin:4px 0;font:13px sans-serif">' + '<br>'.join(lines) + '</div>')
        for path in (out, out.with_name(f'{out.stem}_search.html')):
            content = re.sub(r'<details><summary>Reporting samples</summary>.*?</details>',
                             lambda _: reporting.summary_html(summary['reporting'], summary['withheld']),
                             path.read_text(), count=1, flags=re.S)
            path.write_text(content.replace('<div id="toolbar">', banner + '<div id="toolbar">', 1))
