"""The page of one Grouvel session: its clocks (fit.py) as a figure (build_panels(), audit_core.takefigure) and
session_job(), the work of one worker process."""

import numpy as np

from audit_core import figures, fitting, pageshell, takefigure, reporting
from audit_core import params as P

from . import settings as S
from .settings import FEET, FOOT_SITE, INSOLE_FPS, OMC_COLOR, OMC_FPS, PLATE_COLORS, SIDE, apply_settings
from .data import clock_text, load_masters, load_session, qtm_recordings, session_files
from .fit import (channels_on_master, cluster_ncc, crop_starts, insole_forces, insole_master_fit, jump_check,
                  newton_check, physilog_sync, qtm_line, qtm_of_master)
from .signals import envelopes, joined, magnitudes, smoothing_text

LOWPASSED = ', low-passed'


def page_of(session):
    """('P02', 'S01'): a session's page, <subject>/<session>.html under output.dir."""
    return tuple(session.split('_', 1))


def thinned(tests, to_x, max_points=5000):
    """Split tests (fitting.find_breakpoints()) for display: their times by ``to_x``, each curve thinned to at most
    ``max_points`` points (a session's split tests run over every frame)."""
    out = []
    for depth, tk, gain, tb, gb, ok in tests:
        step = max(1, -(-len(tk) // max_points))
        out.append([depth, to_x(np.asarray(tk)[::step]), np.asarray(gain)[::step], float(to_x(tb)), gb, ok])
    return out


def insole_note(foot, r):
    """A foot's insole on the master clock (fit.insole_master_fit()), for its subplot: per segment the insole's time
    minus the master's at the segment's centre (on the master clock) and its rate; the coarse lag, the NCC."""
    segs = ' | '.join(f'{d / 1000:.3f} s @ {x:.0f} s' + (f', {rate:.1f} ppm' if np.isfinite(rate) else '*')
                      for d, x, rate in zip(r['offsets_abs_ms'], r['centres_x'], r['rates']))
    return (f'{SIDE[foot]} insole − master: {segs} · coarse NCC {r["coarse_ncc"]:.3f} (margin '
            f'{r["coarse_margin"]:.2f}) · NCC {r["ncc"][0]:.3f} → {r["ncc"][1]:.3f} · margin {r["margin"]:.2f}')


def sync_note(sync):
    """The slaves' lines on the master clock, for the sync subplot."""
    return ' · '.join(f'{site} {v["rate_ppm"]:.1f} ppm, {v["n"]} records, RMS {v["rms_ms"]:.2f} ms'
                      for site, v in sync.items() if not v['master'])


def qtm_lines(q):
    """The session's master clock on the QTM clock (fit.qtm_line()) for its subplot: the line (its note, one line)
    and the anchors' details (subtitle lines: each line of a subplot's title is given its room)."""
    if 'offset_ms' not in q:
        return f'no QTM line: {q["reason"]}', []
    residual = {r['recording']: r['residual_ms'] for r in q['recordings']}
    rods = '; '.join(f'{a["recording"]} NCC {a["ncc"]:.3f}, margin {a["margin"]:.3f}'
                     + (f', residual {residual[a["recording"]]:.1f} ms' if a['used'] else ' (not clear: not used)')
                     + (' (accepted by review, qtm.accepted_anchors)' if a['accepted'] else '')
                     for a in q['anchors'] if a['kind'] == 'rod')
    trials = '; '.join(f'{r["recording"]} ({r["n"]} clusters) NCC {r["ncc"]:.3f}, residual {r["residual_ms"]:.1f} ms'
                       for r in q['recordings'] if r['kind'] == 'trial')
    prior = (f' (not fitted: the anchors lie on one side; the median of {", ".join(q["prior"]["sessions"])}, the '
             'same master)' if 'prior' in q else '')
    note = (f'the line: master − QTM = {q["offset_ms"] / 1000:.3f} s at the session\'s centre, changing by '
            f'{q["rate_ppm"]:.1f} ppm ({q["rate_ppm"] * 0.06:.1f} ms per minute){prior} · {q["n_used"]} recordings, '
            f'summed NCC {q["ncc_sum"]:.3f} · residual RMS {q["rms_ms"]:.1f} ms')
    crops = [c for c in q.get('crops', []) if c['kind'] == 'trial']
    found = [c for c in crops if c['crop'] is not None]
    missed = sorted({c['recording'].rsplit('_', 1)[0] for c in crops if c['crop'] is None})
    jumps = q.get('jumps', [])
    checks = '; '.join(f'{j["recording"]} {j["residual_ms"]:.1f} ms' for j in jumps if j['residual_ms'] is not None)
    placed = [j for j in jumps if j['cropped']]
    jump_line = (f'jumps (the plates\' vertical force vs the insoles\' force sum; not in the fit), residual: '
                 f'{checks or "none uncropped"}' + (f'; cropped: {sum(j["crop"] is not None for j in placed)} of '
                                                    f'{len(placed)} crop starts found' if placed else ''))
    return note, [f'rod impacts: {rods or "none uncropped"}',
                  f'uncropped trials (the mean of their clusters\' NCC curves): {trials or "none"}',
                  f'crop starts found: {len(found)} of {len(crops)} cropped trials; the others at their most likely '
                  '(not unique: a cycle away fits about as well)' + (f': {", ".join(missed)}' if missed else ''),
                  *([jump_line] if jumps else [])]


# The recordings' labels at the top of the first subplot: rows enough that none overlaps the one before it in its row,
# their width guessed from the text (the page's width is the browser's): px per character, the label's padding and
# the time axis' width in px.
LABEL_CHAR_PX, LABEL_PAD_PX, AXIS_PX, LABEL_ROWS = 6.2, 16, 1250, 6


def label_rows(labels, span):
    """A row per label (x, text, ...; in x order): the first row whose last label ends before it, by its width on an
    axis ``span`` wide (s); with every row taken, the one whose last label ends first."""
    ends, rows = [], []
    for x, text, *_ in labels:
        width = (len(text) * LABEL_CHAR_PX + LABEL_PAD_PX) / AXIS_PX * span
        free = [k for k, e in enumerate(ends) if e <= x]
        k = free[0] if free else (len(ends) if len(ends) < LABEL_ROWS else int(np.argmin(ends)))
        if k == len(ends):
            ends.append(0)
        ends[k] = x + width
        rows.append(k)
    return rows


def time_axis(qtm, recordings, master_start, master, tz, master_s):
    """The session page's time axis: X(m), the page's x of master-clock times m (s from the master's header start):
    the QTM clock (s from the session's first QTM recording's start) where the session has its QTM line, else the
    master clock; its title; and the QTM recordings' bands (kind 'uncropped trial', 'cropped trial' or 'rod impact':
    each its recording as QTM made it, from QTM's start over its uncropped frames) and labels (x, name with a cropped
    trial's crop start, kind), on the QTM clock or, without the line, placed on the master clock by the local times;
    start(r): where a recording's frames begin (a cropped trial's at its crop start: the recording's 'crop', frames,
    fit.crop_starts()'s, found or, with 'crop_found' false, the most likely). The labels in rows (label_rows(); the
    axis spans the master's recording, ``master_s`` long), each with its details on hover."""
    q0 = recordings[0]['start'] if recordings else master_start
    if 'offset_ms' in qtm:
        X = lambda m: qtm_of_master(qtm, m, master_start) - q0
        recorded = lambda r: r['start'] - q0
        title = f's on the QTM clock from {clock_text(q0, tz)} (the session\'s first QTM recording)'
    else:
        X = lambda m: np.asarray(m)
        recorded = lambda r: r['start'] - master_start
        title = (f's on the master clock ({master}: from its header\'s start); the QTM recordings placed by the local '
                 'times (the header is seconds off QTM\'s clock)')
    start = lambda r: recorded(r) + (r.get('crop') or 0) / OMC_FPS
    kind = lambda r: 'rod impact' if r['kind'] == 'rod' else 'cropped trial' if r['cropped'] else 'uncropped trial'
    bands = [(recorded(r), recorded(r) + r['uncropped'] / OMC_FPS, kind(r)) for r in recordings]

    def hover(r):
        kept = f'{r["frames"]} of {r["uncropped"]} frames kept'
        if r['kind'] == 'jump':
            return (f'{r["name"]}: jump (no cluster), ' + (f'{r["frames"]} frames from QTM\'s start' if not r['cropped']
                    else f'{kept}, from {r["crop"] / OMC_FPS:.2f} s after QTM\'s start (by the plates vs the insoles: '
                    + ('found)' if r['crop_found'] else 'the most likely)') if r.get('crop') is not None
                    else f'{kept}; where they begin is not known'))
        if not r['cropped']:
            return f'{r["name"]}: {kind(r)}, {r["frames"]} frames from QTM\'s start'
        if r.get('crop') is None:
            return f'{r["name"]}: {kind(r)}, {kept}; where they begin is not known (no cluster)'
        how = 'found' if r['crop_found'] else 'the most likely (the peak is not unique)'
        return f'{r["name"]}: {kind(r)}, {kept}, from {r["crop"] / OMC_FPS:.2f} s after QTM\'s start: {how}'

    labels = sorted(((recorded(r), r['name'] + ('' if not r['cropped'] or r.get('crop_found') else ' *'), kind(r),
                      hover(r)) for r in recordings), key=lambda v: v[0])
    span = float(X(master_s) - X(0)) if master_s else 1.0
    labels = [(x, text, name, row, tip) for (x, text, name, tip), row in zip(labels, label_rows(labels, span))]
    return dict(X=X, title=title, bands=bands, labels=labels, start=start, recordings=recordings)


def trial_curve(axis, foot, key):
    """A per-trial series (signals.trial_feet(): the foot's key) of every trial on the time axis (time_axis()) as one
    curve (signals.joined(); None without), each trial from its first frame (time_axis()'s start(): QTM's start for
    an uncropped c3d, its crop start, found or the most likely, for a cropped one)."""
    pieces = []
    for r in axis['recordings']:
        y = r.get('feet', {}).get(foot, {}).get(key)
        if y is not None:
            pieces.append((axis['start'](r) + np.arange(len(y)) / OMC_FPS, y))
    return joined(pieces)


def qtm_panel(panels, q, X):
    """How far the master clock is from the QTM clock (fit.qtm_line()): the line, the master's local time minus QTM's
    less its value at the session's centre (ms), and each anchor's measurement on it (the anchors not used hollow),
    at its time (X: time_axis())."""
    note, details = qtm_lines(q)
    p = panels.add('qtm', S.QTM_GROUP_HEIGHT,
                   ('QTM sync: how far the master clock is from the QTM clock',
                    'y: master local time minus QTM time, less its value at the session\'s centre (ms); line: the '
                    'session\'s fit, the largest summed NCC of all recordings at once (its slope is the rate); dots: '
                    'where each anchor matched best (a rod impact, or a marker cluster of an uncropped trial against '
                    'its Physilog), hollow: not clear, not used; diamond: where a trial\'s mean NCC curve (its '
                    'clusters\') peaks, one per trial in the fit; a point off the line: its residual; triangle: an '
                    'uncropped jump (the plates vs the insoles\' force, a check: not in the fit; the insoles\' force '
                    'is some ms early or late against their IMU, so their spread tells, not their level)',
                    *details), 'ms')
    if 'offset_ms' in q:
        rel = lambda a: a['d_ms'] - q['offset_ms']
        ms = [a['m'] for a in q['anchors']] or [q['centre_s']]
        m = np.array([min(ms), max(ms)])
        p['lines'].append(figures.line(X(m), q['rate_ppm'] * 1e-3 * (m - q['centre_s']), 'the line', figures.INK))
        for kind, label, color in (('rod', 'rod impacts', figures.C3), ('trial', 'clusters', figures.C4)):
            shown = [a for a in q['anchors'] if a['kind'] == kind]
            for k, a in enumerate(shown):
                p['points'].append(dict(x=float(X(a['m'])), y=rel(a), color=color, filled=a['used'], group=label,
                                        label=label if k == 0 else None, size=7 if kind == 'trial' else 10))
        for k, r in enumerate(r for r in q['recordings'] if r['kind'] == 'trial'):
            p['points'].append(dict(x=float(X(r['m'])), y=rel(r), color=figures.INK, filled=True, symbol='diamond',
                                    size=12, group='trials', label='trials (mean curve)' if k == 0 else None))
        for k, j in enumerate(j for j in q.get('jumps', []) if j['residual_ms'] is not None):
            p['points'].append(dict(x=float(X(j['m'])), y=q['rate_ppm'] * 1e-3 * (j['m'] - q['centre_s'])
                                    + j['residual_ms'], color=figures.C5, filled=True, symbol='triangle-up', size=11,
                                    group='jumps', label='jumps (check)' if k == 0 else None))
    p['note'] = note


def rod_panels(panels, axis, master_curve, master):
    """The rod impacts (the sync events): the master Physilog's |acc| (``master_curve``: (x, |acc| as recorded, low-
    passed) on the time axis) against each rod impact's markers' |a + g z|, and the force plates during them, each
    impact from its band's start (a cropped one's start is not recorded)."""
    p = panels.add('rod', S.ROD_GROUP_HEIGHT,
                   (f'Sync events: the master Physilog ({master}) vs the rod markers',
                    'the Physilog the authors name master (their Excel, Method[Master]), on the rod in the impacts; '
                    f'its |acc| min / max per {S.BIN_S * 1000:g} ms; the rod: its two markers\' centre |a + g z|, each '
                    'impact from its band\'s start'), 'm/s<sup>2</sup>')
    x, raw, low = master_curve
    p['lines'] += figures.view_lines(x, raw, low, f'{master} Physilog |acc|', figures.SENSOR_COLOR,
                                     f'{master} Physilog |acc|{LOWPASSED}')
    rods = [r for r in axis['recordings'] if r['kind'] == 'rod']
    curve = joined([(axis['start'](r) + np.arange(len(r['rod']['acc'])) / OMC_FPS, r['rod']['acc']) for r in rods])
    if curve:
        p['lines'].append(figures.line(*curve, 'OMC rod markers |a + g z|', figures.REFERENCE_COLOR))
    q = panels.add('rod', S.ROD_GROUP_HEIGHT, None, 'N')
    with_plates = [r for r in rods if r['rod']['plates'] is not None]
    for k in range(max((r['rod']['plates'].shape[1] for r in with_plates), default=0)):
        curve = joined([(axis['start'](r) + np.arange(len(r['rod']['plates'])) / OMC_FPS, r['rod']['plates'][:, k])
                        for r in with_plates if r['rod']['plates'].shape[1] > k])
        if curve:
            q['lines'].append(figures.line(*curve, f'plate {k + 1} −Fz', [figures.C3, figures.C4, figures.C5][k % 3]))
    q['note'] = 'the force plates during the rod impacts'


def force_panel(panels, forces, axis):
    """Each insole's total force (N; fit.insole_forces()), placed by its coarse lag (before, light) and by its
    correction (after, dark), and each foot's plate force in the trials (signals.trial_feet()); ``axis``:
    time_axis()."""
    X = axis['X']
    p = panels.add('force', S.FORCE_GROUP_HEIGHT,
                   ('Insole total force, left and right, before and after the correction, and the force plates',
                    'each foot\'s total force placed by its coarse lag (before: light) and by its correction (after: '
                    f'dark), min / max per {S.BIN_S * 1000:g} ms; dashed: the vertical force of the plates the foot '
                    f'alone stands on (its markers\' centre in the plate\'s box, the plate above {S.PLATE_CONTACT_N:g} '
                    'N), each trial from its first frame (a cropped trial\'s at its crop start: found or the most '
                    'likely)'),
                   'N', pairs=tuple(FEET))
    for foot in FEET:
        curve = trial_curve(axis, foot, 'plate')
        if curve:
            p['lines'].append(figures.line(*curve, f'{SIDE[foot]} foot plates', PLATE_COLORS[foot], dash='dash'))
    if forces is None:
        p['note'] = 'no insole forces: they need both insoles'
        return
    lp = f', {S.NCC_LP_HZ:g} Hz LP'
    for foot in FEET:
        f = forces['feet'][foot]
        for key, when, color in (('placed', 'before', figures.released(foot)),
                                 ('corrected', 'after', figures.PAIR_COLORS[foot])):
            name = f'{SIDE[foot]} insole force {when}'
            x, (raw, low) = envelopes(X(forces['grid']), [f[f'{key}_raw'], f[key]], S.BIN_S)
            p['lines'] += figures.view_lines(x, raw, low, name, color, f'{name}{lp}')
    takefigure.percentile_ylim(p)


def newton_panel(panels, newton, X):
    """The Newton check (fit.newton_check()): the insole force sum, as placed by the coarse lag and as corrected,
    scaled to the reference (its median over the median of the reference), against the reference |acc|; X:
    time_axis()."""
    label = figures.NEWTON_LABELS[S.NEWTON_REF]
    lp = f', {S.NCC_LP_HZ:g} Hz LP'
    p = panels.add('newton', S.NEWTON_GROUP_HEIGHT,
                   (f'Newton: insole force sum vs the {label} (validation)',
                    f'F_L + F_R scaled by its median to the median of the {label} (|a + g| ~ g + a_z near the centre '
                    f'of mass), min / max per {S.BIN_S * 1000:g} ms; each foot placed by its coarse lag and, '
                    'corrected, by its correction; nothing fitted here'),
                   'm/s<sup>2</sup>', pairs=tuple(FEET))
    if newton is None:
        p['note'] = 'no Newton check: it needs both insoles and the reference Physilog'
        return
    g = X(newton['grid'])
    scale = np.nanmedian(newton['ref']) / np.nanmedian(newton['corrected'])
    for key, name, color in (('placed', 'F_L + F_R', figures.SENSOR_COLOR), ('ref', label, figures.REFERENCE_COLOR),
                             ('corrected', 'corrected', figures.CORRECTED_COLOR)):
        k = 1 if key == 'ref' else scale
        x, (raw, low) = envelopes(g, [newton[f'{key}_raw'] * k, newton[key] * k], S.BIN_S)
        p['lines'] += figures.view_lines(x, raw, low, name, color, f'{name}{lp}')
    p['note'] = f'NCC {newton["ncc"][0]:.3f} → {newton["ncc"][1]:.3f}'
    takefigure.percentile_ylim(p)


def build_panels(sync, qtm, axis, master_curve, fits, forces, newton, master):
    """The session page's panels, on the time axis ``axis`` (time_axis(): the QTM clock where the session has its QTM
    line, with the QTM recordings' bands): the slaves' sync records against their lines (``sync``:
    fit.physilog_sync()); the QTM line's anchors (``qtm``: fit.qtm_line()); per foot its |acc| and |ω| (as recorded
    and low-passed, the curves toggle): the foot Physilog (by its sync records), the insole by the absolute times
    and as corrected (``fits`` {foot: fit.insole_master_fit() or None}); each insole's total force before and after
    the correction (``forces``: fit.insole_forces() or None); the Newton check (``newton``: fit.newton_check() or
    None); then the breakpoint search and its check, and the correction search (a page of its own)."""
    X, xlabel, bands, labels = axis['X'], axis['title'], axis['bands'], axis['labels']
    panels = takefigure.Panels()
    p = panels.add('sync', S.SYNC_GROUP_HEIGHT,
                   (f'Physilog sync: each slave\'s radio sync records on the master\'s clock ({master})',
                    'per record: the master\'s tick it carries minus the slave\'s line through all its records (master '
                    'time = a + b own time); bands: the QTM recordings as QTM made them, from its start over the '
                    'uncropped frames (gray: uncropped trial; orange: cropped trial, its frames kept from its crop '
                    'start, found or, * on its label, the most likely; red: rod impact); a label\'s details on hover'),
                   'ms')
    for site, v in sync.items():
        if not v['master'] and v['n']:
            p['lines'].append(figures.line(X(v['at']), v['residual_ms'], f'{site} ({v["n"]} records)',
                                           figures.PAIR_COLORS[site], ends=True))
    p['note'] = sync_note(sync)
    qtm_panel(panels, qtm, X)
    rod_panels(panels, axis, master_curve, master)
    title = (f'Insoles on the master Physilog\'s clock ({master}), against the foot Physilogs',
             f'per foot |acc| and |ω|, as recorded or (the curves toggle) {smoothing_text()}; min / max per '
             f'{S.BIN_S * 1000:g} ms; fitted on {figures.fitted_on()}',
             'red: the foot Physilog on the master clock (its sync records); blue: the insole at its .go time minus '
             'the master\'s header start (absolute times); green: the insole as corrected; purple: the OMC foot of '
             f'each trial (|a + g z| of a point {S.FOOT_POINT_M * 100:g} cm along HEE → TOE from TOE; |ω| of the '
             'foot frame from HEE, TOE, FMH), from its first frame (a cropped trial\'s at its crop start: found or '
             'the most likely)')
    marks, bp_fits = {}, {}
    for i, foot in enumerate(FEET):
        r, side, site = fits[foot], SIDE[foot], FOOT_SITE[foot]
        if r is None:
            continue
        s = r['shown']
        x_of = lambda v, r=r, s=s: X(r['T0'] + np.asarray(v) + r['lag'] - s['master_start'])
        t = np.arange(len(r['tau'])) / INSOLE_FPS
        x_released = X(r['T0'] + t - s['master_start'])
        r['centres_x'] = [float(x_of(np.interp(c, t, r['tau']))) for c in r['centres']]
        for channel, symbol, ylabel in (('acc', '|acc|', 'm/s<sup>2</sup>'), ('angvel', '|ω|', 'rad/s')):
            p = panels.add('feet', S.FOOT_GROUP_HEIGHT, title if i == 0 and channel == 'acc' else None, ylabel,
                           pairs=(foot,))
            ys = [s[f'insole_{channel}_raw'], s[f'insole_{channel}']]
            sm = LOWPASSED
            x, (raw, low) = envelopes(X(s['physilog_x']), [s[f'physilog_{channel}_raw'], s[f'physilog_{channel}']],
                                      S.BIN_S)
            p['lines'] += figures.view_lines(x, raw, low, f'{site} Physilog {symbol}', figures.REFERENCE_COLOR,
                                             f'{site} Physilog {symbol}{sm}')
            x, (raw, low) = envelopes(x_released, ys, S.BIN_S)
            p['lines'] += figures.view_lines(x, raw, low, f'{side} insole {symbol}', figures.SENSOR_COLOR,
                                             f'{side} insole {symbol}{sm}')
            pieces = [envelopes(x_of(r['tau'][a:b]), [y[a:b] for y in ys], S.BIN_S) for a, b in r['segs']]
            raw, low = (joined([(x, v[k]) for x, v in pieces]) for k in (0, 1))
            if raw:
                p['lines'] += figures.view_lines(raw[0], raw[1], low[1], f'{side} insole {symbol} corrected',
                                                 figures.CORRECTED_COLOR, f'{side} insole {symbol} corrected{sm}')
            omc = trial_curve(axis, foot, channel)
            if omc:
                p['lines'].append(figures.line(*omc, f'OMC {side} foot {symbol}', OMC_COLOR))
            if channel == 'acc':
                p['note'] = insole_note(foot, r)
            takefigure.percentile_ylim(p)
        # the breakpoints and split tests at their corrected times, where the Physilog is
        to_x = lambda v, r=r, t=t, x_of=x_of: x_of(np.interp(v, t, r['tau']))
        found = [(float(x_of(ts)), step) for ts, step in r['check']['breakpoints']]
        bp_fits[foot] = dict(tests=thinned(r['tests'], to_x),
                             check=dict(tests=thinned(r['check']['tests'], x_of), breakpoints=found))
        moved = [(float(to_x(ts)), *rest) for ts, *rest in r['breakpoints']]
        marks[foot] = takefigure.marks_of(dict(r, tau=x_of(r['tau']), breakpoints=moved))
    if any(fits.values()):
        force_panel(panels, forces, axis)
        newton_panel(panels, newton, X)
    if bp_fits:
        takefigure.breakpoint_panels(panels, 'breakpoints', S.BREAKPOINT_GROUP_HEIGHT,
                                     ('Breakpoint search: residual removed by a split at k, per foot',
                                      figures.BREAKPOINT_SUBTITLE, figures.CHECK_SUBTITLE), bp_fits)
    for p in panels.timed():
        p['bands'] += bands
    panels[0]['labels'] += labels
    panels.timed()[-1]['xlabel'] = xlabel
    rows = []
    for foot in FEET:
        r = fits[foot]
        if r is None:
            continue
        for j, (a, b) in enumerate(r['segs']):
            row = takefigure.segment_row_title(figures.PAIR_LABELS[foot], r, j, a / INSOLE_FPS, b / INSOLE_FPS,
                                               r['centres'][j])
            rows.append((r, j, f'{row}; s on the insole\'s grid from its first frame; offsets against the coarse '
                               f'placement (insole − master = offset {-r["lag"]:.2f} s)'))
    coarse_lag_rows(panels, fits)
    if rows:
        takefigure.search_rows(panels, rows, S.SEARCH_ROW_HEIGHT)
    qtm_search_rows(panels, qtm)
    takefigure.breakpoint_marks(panels, marks)
    panels.reporting = reporting.collect(dict(feet=fits, Newton=newton))
    return panels


def jump_rows(panels, q):
    """On the search page, each jump's search (fit.jump_check()): the plates' vertical force vs the insoles' force sum
    over its start (s after QTM's start), the possible starts shaded (a cropped jump), the start taken or (an
    uncropped jump) its best start, the residual against the line."""
    rows = [j for j in q.get('jumps', []) if 'curve' in j]
    for k, j in enumerate(rows):
        x, nccs = j['curve']
        p = panels.add('jumps', S.CROP_ROW_HEIGHT * len(rows),
                       ('Jumps: the plates\' vertical force vs the insoles\' force sum over the start',
                        'the jump\'s frames placed by the QTM line at every whole-frame start (s after QTM\'s start); '
                        'an uncropped jump checks the line (its best start is the residual: not in the fit), a '
                        'cropped one gets its crop start (shaded: the possible starts; green: taken)')
                       if k == 0 else None, 'NCC', col='wide', xlabel='start (s)' if k == len(rows) - 1 else None)
        if j['residual_ms'] is not None:
            at, what = j['residual_ms'] / 1000, f'uncropped, residual {j["residual_ms"]:.1f} ms'
        else:
            at = (j['crop'] if j['crop'] is not None else j['likely']) / OMC_FPS
            what = 'crop start found' if j['crop'] is not None else 'crop start most likely (peak not clear)'
            p['bands'].append((0, j['top'] / OMC_FPS, 'cropped trial'))
        p['row_title'] = f'{j["recording"]}: {what}; NCC {j["ncc"]:.3f}, margin {j["margin"]:.3f}'
        p['lines'].append(figures.line(x, nccs, j['recording'], figures.C5))
        p['vlines'].append(dict(x=0, color=figures.GRAY, ls='dash', width=1, label=''))
        p['vlines'].append(dict(x=at, color=figures.CORRECTED_COLOR, ls='solid', width=1.5, label=f'{at:.3f} s'))


def coarse_lag_rows(panels, fits):
    """On the search page, per foot the insole's coarse lag (fit.insole_master_fit()): the NCC of the whole recordings
    over the lags (s: the foot Physilog at the insole's absolute time plus the lag), its maximum taken."""
    feet = [foot for foot in FEET if fits[foot] is not None]
    for k, foot in enumerate(feet):
        r = fits[foot]
        lags, nccs = r['coarse_curve']
        p = panels.add('coarse lag', S.SEARCH_ROW_HEIGHT * len(feet),
                       ('Insole coarse lag: NCC of the whole recordings over the lag',
                        'the insole against its foot Physilog, both placed by the absolute times (the master\'s '
                        'header start, the insole\'s start_time); the lag: the Physilog at the insole\'s time plus '
                        'it; its maximum is where the breakpoint search and correction start') if k == 0 else None,
                       'NCC', col='wide', xlabel='lag (s)' if k == len(feet) - 1 else None)
        p['row_title'] = (f'{SIDE[foot]} insole: lag {r["lag"]:.2f} s, NCC {r["coarse_ncc"]:.3f}, margin '
                          f'{r["coarse_margin"]:.3f}')
        p['lines'].append(figures.line(lags, nccs, f'{SIDE[foot]} insole', figures.PAIR_COLORS[foot]))
        p['vlines'].append(dict(x=r['lag'], color=figures.CORRECTED_COLOR, ls='solid', width=1.5,
                                label=f'lag {r["lag"]:.2f} s'))


def qtm_search_rows(panels, q):
    """On the search page, the QTM line's search (fit.qtm_line()): the recordings' mean NCC over offset x rate
    (fit.joint_line(); over the offset alone with a prior rate), each recording's NCC curve against the line, and
    per cropped trial its crop-start search (fit.crop_starts())."""
    if 'offset_ms' not in q:
        return
    centre = f'at the anchors\' mean master time {q["centre_s"]:.0f} s'
    if 'prior' in q:
        g = q['search']['coarse']
        p = panels.add('qtm search', S.SEARCH_ROW_HEIGHT,
                       ('QTM line search: the recordings\' mean NCC over the offset',
                        f'the rate fixed at {q["rate_ppm"]:.1f} ppm (the median of '
                        f'{", ".join(q["prior"]["sessions"])}, the same master: the anchors lie on one side); offset '
                        f'{centre}'),
                       'NCC', col='wide', xlabel='offset: master − QTM (ms)')
        for name in ('coarse', 'fine'):
            g = q['search'][name]
            p['lines'].append(figures.line(g['offsets'], g['ncc'][:, 0], f'{name} grid',
                                           figures.SENSOR_COLOR if name == 'coarse' else figures.REFERENCE_COLOR))
        p['vlines'].append(dict(x=q['offset_ms'], color=figures.CORRECTED_COLOR, ls='solid', width=1.5,
                                label=f'line: {q["offset_ms"]:.1f} ms'))
    else:
        p = panels.add('qtm search', S.SEARCH_ROW_HEIGHT,
                       ('QTM line search: the recordings\' mean NCC over rate x offset',
                        f'each recording\'s NCC curve read at the line\'s lag at its middle, averaged; offset '
                        f'{centre}; coarse grid 1 ms x 1 ppm, fine 0.02 ms x 0.02 ppm (drawn every 0.1, the box) '
                        'around its best; color: ΔNCC = NCC minus its maximum (clipped at '
                        f'-{S.QTM_SEARCH_NCC_RANGE:g})'),
                       'offset: master − QTM (ms)', col='wide', xlabel='rate (ppm)')
        layers = [q['search']['coarse'], {k: v[::5] if k != 'ncc' else v[::5, ::5]
                                          for k, v in q['search']['fine'].items()}]
        top = max(np.nanmax(g['ncc']) for g in layers)
        levels = [P.RATE_PLATEAU_TOL] + P.SEARCH_CONTOURS
        p['heatmap'] = dict(layers=[dict(x=g['rates'], y=g['offsets'], z=g['ncc'] - top, ncc=g['ncc']) for g in layers],
                            zmin=-S.QTM_SEARCH_NCC_RANGE,
                            contours=list(zip([-v for v in levels], figures.CONTOUR_COLORS,
                                              [f'contour: ΔNCC = -{v:g}' for v in levels])))
        p['hlines'].append(dict(y=q['offset_ms'], color=figures.CORRECTED_COLOR, ls='solid', width=1.5,
                                label=f'line: {q["rate_ppm"]:.1f} ppm, {q["offset_ms"]:.1f} ms', legendgroup='line'))
        p['vlines'].append(dict(x=q['rate_ppm'], color=figures.CORRECTED_COLOR, ls='solid', width=1.5, label='',
                                legendgroup='line'))
    p = panels.add('anchors', S.SEARCH_ROW_HEIGHT,
                   ('QTM anchors: each recording\'s NCC over the lag, against the line',
                    'a rod impact (its markers vs the master) or an uncropped trial (its clusters vs their Physilogs, '
                    'their curves averaged); x: the lag minus the line\'s at the recording\'s middle (0: on the line)'),
                   'NCC', col='wide', xlabel='lag − line (ms)')
    R = int(round(S.QTM_SEARCH_S * OMC_FPS))
    lags = np.arange(-R, R + 1) / OMC_FPS
    colors = [figures.C0, figures.C1, figures.C2, figures.C3, figures.C4, figures.C5]
    for k, r in enumerate(q['recordings']):
        at = (q['offset_ms'] + q['rate_ppm'] * 1e-3 * (r['m'] - q['centre_s'])) / 1000
        near = np.abs(lags - at) <= S.ANCHOR_VIEW_S
        p['lines'].append(figures.line((lags[near] - at) * 1000, q['curves'][r['recording']][near],
                                       f'{r["recording"]} ({r["residual_ms"]:.1f} ms)', colors[k % len(colors)],
                                       dash=None if r['kind'] == 'rod' else 'dot'))
    p['vlines'].append(dict(x=0, color=figures.INK, ls='dash', width=1, label='the line'))
    jump_rows(panels, q)
    crops = [c for c in q.get('crops', []) if 'curve' in c]
    for k, c in enumerate(crops):
        x, nccs = c['curve']
        p = panels.add('crops', S.CROP_ROW_HEIGHT * len(crops),
                       ('Crop starts: each cropped trial\'s clusters vs their Physilogs over its crop start',
                        'its frames placed by the QTM line at every whole-frame crop start (s after QTM\'s start), its '
                        'clusters\' NCC curves averaged (a gap: fewer than half have an NCC there); shaded: the '
                        'possible starts (0 to uncropped minus its frames); green: the crop start taken (found, or the '
                        'most likely where the peak is not unique)')
                       if k == 0 else None, 'NCC', col='wide', xlabel='crop start (s)' if k == len(crops) - 1 else None)
        taken = c['crop'] if c['crop'] is not None else c['likely']
        why = 'peak not clear' if c['reason'] and c['reason'].startswith('not clear') else c['reason']
        by = (f'{c["agree"]} of {c["clusters"]} clusters agree' if c['kind'] == 'trial'
              else 'rod impact: its markers vs the master')
        p['row_title'] = (f'{c["recording"]}: ' + ('found' if c['crop'] is not None else f'most likely ({why})')
                          + f'; NCC {c["ncc"]:.3f}, margin {c["margin"]:.3f}, {by}')
        p['lines'].append(figures.line(x, nccs, c['recording'], OMC_COLOR))
        p['bands'].append((0, c['top'] / OMC_FPS, 'cropped trial'))
        p['vlines'].append(dict(x=taken / OMC_FPS, color=figures.CORRECTED_COLOR, ls='solid', width=1.5,
                                label=f'crop {taken / OMC_FPS:.2f} s'))


def insole_summary(r):
    """A foot's insole clock (fit.insole_master_fit()) for the index and the alignment file: its frames' start T0
    (.go epoch s), the coarse lag and its NCC, per segment its span and centre (s from T0), insole time minus master
    time at the centre (ms, both from the master's header start) and rate (ppm), the NCC and residual RMS (as placed
    by the coarse lag, corrected), the margin, the breakpoints (s from T0, step ms); and for indexpage.index_cells()
    and alignfile.pair_json() the correction (fitting.correct()) with its offsets and their plateaus as insole minus
    master (ms)."""
    t = lambda k: k / INSOLE_FPS
    segments = [dict(start_s=t(a), end_s=t(b), centre_s=c, offset_ms=d, rate_ppm=rate, rate_span=span)
                for (a, b), c, d, rate, span in zip(r['segs'], r['centres'], r['offsets_abs_ms'], r['rates'],
                                                    r['rate_spans'])]
    return dict(T0=r['T0'], master_start=r['shown']['master_start'], lag_s=r['lag'], coarse_ncc=r['coarse_ncc'],
                coarse_margin=r['coarse_margin'], ncc=[float(v) for v in r['ncc']],
                rms=[float(v) for v in r['rms']], margin=r['margin'], segments=segments,
                breakpoints=[(float(ts), float(step)) for (ts, *_), step in
                             zip(r['breakpoints'], fitting.breakpoint_steps(r))],
                offsets=list(r['offsets_abs_ms']), rates=list(r['rates']), centres=list(r['centres']), fps=INSOLE_FPS,
                cut_times=list(r['cut_times']), active=list(r['active']), segs=[(int(a), int(b)) for a, b in r['segs']],
                offset_spans=[None if p is None else (p[0] - 1000 * r['lag'], p[1] - 1000 * r['lag'], p[2])
                              for p in r['offset_spans']],
                rate_spans=list(r['rate_spans']), rate_widths=list(r['rate_widths']), ellipses=list(r['ellipses']),
                fit_status=list(r['fit_status']), fine_samples=list(r['fine_samples']),
                rate_search=[dict(s, **({'support_offsets_ms': [v - 1000 * r['lag'] for v in s['support_offsets_ms']]}
                                       if 'support_offsets_ms' in s else {})) for s in r['rate_search']],
                n_frames=len(r['tau']), reporting=r['reporting'], decision_metrics=r['decision_metrics'])


def session_job(job):
    """Fit and write one session's page (page_of(): <subject>/<session>.html and its correction search): its
    Physilogs on the master's clock (fit.physilog_sync()) and each insole on it against its foot Physilog
    (fit.insole_master_fit()); the master on the QTM clock (fit.qtm_line()), the cropped trials' crop starts
    (fit.crop_starts()) and the clusters vs their Physilogs per trial (fit.cluster_ncc()). Returns ('session', its
    summary: the master, the Physilogs' sync (without the records; with their file, own time's start (epoch s) and
    rate), the QTM line, the QTM recordings (file, kind, start, frames, crop start), per foot insole_summary() (with
    its file) or None, the Newton NCC or None, and why a result is missing, or None)."""
    session, data_dir, tz, out_dir, prev_name, next_name, settings, prior = job
    apply_settings(settings)
    master = load_masters(data_dir).get(session)
    insoles, physilogs = load_session(data_dir, session, tz)
    files = session_files(data_dir, session)
    out = dict(master=master, sync={}, qtm=None, recordings=[], insoles={foot: None for foot in FEET}, newton=None,
               reason=None)
    if master not in physilogs:
        out['reason'] = f'no recording of the master Physilog ({master})'
        return session, out
    sync = physilog_sync(physilogs, master)
    out['sync'] = {site: dict({k: v[k] for k in ('a', 'b', 'rate_ppm', 'n', 'rms_ms', 'master')},
                              file=files['bins'][site].name, start_s=physilogs[site]['start'],
                              fps=physilogs[site]['fps'], n_samples=len(physilogs[site]['acc']))
                   for site, v in sync.items()}
    master_start = physilogs[master]['start']
    skip = {entry.split(':', 1)[0].strip(): entry.split(':', 1)[-1].strip() for entry in S.QTM_SKIP}
    recordings = qtm_recordings(data_dir, session, tz)
    if session in skip:
        qtm = dict(anchors=[], recordings=[], reason=f'not done: {skip[session]}')
    else:
        on_master = channels_on_master(physilogs, sync)
        qtm = qtm_line(session, recordings, physilogs, sync, master, on_master, prior)
        if 'offset_ms' in qtm:
            qtm['crops'] = crop_starts(recordings, physilogs, on_master, master_start, qtm, master)
            crops = {c['recording']: c for c in qtm['crops']}
            for rec in recordings:
                c = crops.get(rec['name'])
                if c is not None and c['best'] is not None:
                    rec['crop'] = c['crop'] if c['crop'] is not None else c['likely']
                    rec['crop_found'] = c['crop'] is not None
            qtm['cluster_ncc'] = cluster_ncc(recordings, physilogs, on_master, master_start, qtm)
    fits = {foot: None for foot in FEET}
    for foot, site in FOOT_SITE.items():
        if insoles and site in physilogs:
            fits[foot] = insole_master_fit(insoles[foot], physilogs[site], (sync[site]['a'], sync[site]['b']),
                                           master_start)
            if fits[foot] is None:
                out['reason'] = out['reason'] or f'the {SIDE[foot]} insole does not overlap its foot Physilog'
                continue
            out['insoles'][foot] = dict(insole_summary(fits[foot]), file=files['go'].name)
    if not insoles:
        out['reason'] = 'no insole recording'
    site = S.NEWTON_SITE
    forces = insole_forces(insoles, fits) if insoles else None
    newton = (newton_check(forces, physilogs[site], (sync[site]['a'], sync[site]['b']))
              if site in physilogs else None)
    out['newton'] = None if newton is None else [float(v) for v in newton['ncc']]
    out['reporting'] = reporting.collect(dict(feet=fits, Newton=newton))
    out['decision_metrics'] = reporting.collect_decisions(dict(feet=fits, Newton=newton))
    if 'offset_ms' in qtm:
        qtm['jumps'] = jump_check(recordings, insoles, fits, master_start, qtm)
        jumps = {c['recording']: c for c in qtm['jumps']}
        for rec in recordings:
            c = jumps.get(rec['name'])
            if c is not None and rec['cropped']:
                rec['crop'] = c['crop'] if c['crop'] is not None else c['likely']
                rec['crop_found'] = c['crop'] is not None
    out['qtm'] = dict(qtm, master_start=master_start)
    status = lambda r: 'uncropped' if not r['cropped'] else None if r.get('crop') is None else \
        'found' if r['crop_found'] else 'most likely'
    out['recordings'] = [dict(name=r['name'], file=f'{session}_{r["name"]}.c3d', kind=r['kind'], start_s=r['start'],
                              frames=r['frames'], uncropped_frames=r['uncropped'],
                              crop_frame=0 if not r['cropped'] else r.get('crop'), crop=status(r))
                         for r in recordings]
    rates = ''.join(f' · {SIDE[f]} insole {s["segments"][0]["rate_ppm"]:.1f} ppm'
                    for f, s in out['insoles'].items() if s)
    title = (f'{session} · the Physilogs and insoles on the master Physilog\'s clock ({master}, header start '
             f'{clock_text(master_start, tz)}){rates}')
    search = (f'{session}: the searches (insole coarse lags and corrections, the QTM line, the jumps, the crop starts)'
              if any(fits.values()) or 'offset_ms' in qtm else None)
    phy = physilogs[master]
    axis = time_axis(qtm, recordings, master_start, master, tz, len(phy['acc']) / phy['fps'])
    mm = magnitudes(phy['acc'], phy['gyr'], phy['fps'])
    x, (raw, low) = envelopes(axis['X'](np.arange(len(phy['acc'])) / phy['fps']), [mm['acc'], mm['acc_m']], S.BIN_S)
    panels = build_panels(sync, qtm, axis, (x, raw, low), fits, forces, newton, master)
    pageshell.write_pages(out_dir, *page_of(session), panels, title, search,
                          prev_name, next_name, pageshell.curve_toggle(smoothing_text()))
    for key in ('curves', 'search'):
        out['qtm'].pop(key, None)
    for c in out['qtm'].get('crops', []) + out['qtm'].get('jumps', []):
        c.pop('curve', None)
    return session, out
