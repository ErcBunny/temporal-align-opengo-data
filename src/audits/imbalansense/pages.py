"""The interactive pages in paths.out, as the audits' (audit_core's page shell, figures and index):

- index.html: the notes (model, training, calibration, ImbalanSense) and the table of the ImbalanSense recordings;
- <user>/<recording>.html: both feet's total force as exported (before) and with the right foot moved by our model's
  correction (after; bounded adaptive refinement) on one time axis, and below them the model's curve (the alignment
  score against the right foot's shift) with the candidates (0, +start_off, +end_off) and the correction;
- training.html, calibration.html (held-out test sessions) and imbalansense.html (the recordings together)."""

import html
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from audit_core.lr_refine import REFINEMENT_COLUMNS, description

from .calibrate import OUTPUTS
from .settings import physical_cores, resolve
from .report import LABELS, label_of, timing_text

TITLE = 'ImbalanSense (Liu 2026) L/R sync audit'
OUTPUT_COLORS = ['#636EFA', '#EF553B', '#00CC96', '#AB63FA', '#FFA15A', '#19D3F3']
MODEL_COLORS = {'ours': '#00CC96'}
SVG_MAX_POINTS = 20000


def apply_display(cfg):
    """audit_core's figure settings (params) from the config's figure and display sections."""
    from audit_core import params as P
    f, d = cfg['figure'], cfg['display']
    P.apply(dict(ROW_HEIGHT_PX=f['row_height_px'], MIN_WIDTH_PX=f['min_width_px'], FIGURE_TITLE_PX=f['title_px'],
                 COLORBAR_SPACE_PX=f['colorbar_space_px'], VALIDATE_FIGURES=f['validate'], CURVES=d['curves'],
                 IMU_LOWPASS_HZ=0.0))


# --------------------------------------------------------------------------------------------------------------------
# One recording
# --------------------------------------------------------------------------------------------------------------------
def p_text(v):
    return '–' if v is None or not np.isfinite(v) else f'{v:.2f}'


def recording_page(args):
    """The recording's page: before and after on the time axis, the shift search below on its own axis."""
    cfg, path, subj, rid, curves, info, prev_name, next_name, out = args
    import plotly.graph_objects as go
    from audit_core import figures, pageshell, takefigure
    from audit_core import params as P
    from .data import read
    apply_display(cfg)
    L, R, bad, timing = read(path, cfg['corpus']['max_gap_frames'])
    g = cfg['data']['grid_ms'] / 1000
    t = timing['t0_s'] + np.arange(len(L)) * g
    c = info['correction_ms']
    c = None if c is None or not np.isfinite(c) else c
    fL, fR = np.where(bad, np.nan, L[:, 0]), np.where(bad, np.nan, R[:, 0])
    panels = takefigure.Panels()
    p = panels.add('before', 1.3, ('Before: both feet\'s total force as exported (OpenGo\'s absolute time stamps)',
                                   f'{info["timing"]}: the right foot starts {timing["start_off_ms"]:.0f} ms and ends '
                                   f'{timing["end_off_ms"]:.0f} ms after the left (by the export\'s time stamps)'), 'N')
    p['lines'] += [figures.line(t, fL, 'left', figures.C0), figures.line(t, fR, 'right', figures.C1)]
    p['note'] = (f'P(desync): logistic {p_text(info["ours_before"])}, Platt {p_text(info["platt_before"])}')
    if c is None:
        title, shift = ('After: no correction (no window where both feet move)',), 0.0
    else:
        how = f'{abs(c):.0f} ms {"later" if c < 0 else "earlier"}' if c else 'not at all'
        title = (f'After: the right foot moved {how} (our correction: {info["candidate"]})',
                 f'initial correction {info["initial_correction_ms"]:.0f} ms; candidate radius '
                 f'{info["refinement_ms"]:.0f} ms (limit {info["refinement_limit_ms"]:.0f} ms); '
                 f'{info["refinement_status"]}; raw score gain {info["score_gain"]:.3f}')
        shift = c / 1000
    p = panels.add('after', 1.3, title, 'N', xlabel='time (s, the export\'s)')
    p['lines'] += [figures.line(t, fL, 'left', figures.C0),
                   figures.line(t - shift, fR, 'right (moved)', figures.C1)]
    p['note'] = (f'P(desync) after: logistic {p_text(info["ours_after"])}, '
                 f'Platt {p_text(info["platt_after"])}')

    span = curves['span']
    shifts = np.arange(-span, span + 1) * cfg['data']['grid_ms']
    sw = cfg['session']['span_ms']
    w = panels.add('search', 1.5, ('Shift search: the alignment score against the right foot\'s shift',
                                   'the mean over the recording\'s usable windows of the score of L[i] '
                                   f'against R[i + s]; P(desync) reads the sweep within ±{sw} ms (dotted)'),
                   'alignment score', col='wide', xlabel='right foot shift s (ms)')
    xlim = (-shifts[-1], shifts[-1])
    local = np.isfinite(curves['local_ours']).any()
    if local:
        h, lc = curves['local_half'], curves['local_centre'] * cfg['data']['grid_ms']
        xlim = (min(xlim[0], lc - h * cfg['data']['grid_ms']),
                max(xlim[1], lc + h * cfg['data']['grid_ms']))
        w['xlim'] = xlim
    if np.isfinite(curves['ours']).any():
        w['lines'].append(figures.line(shifts, curves['ours'], 'score', MODEL_COLORS['ours'], width=1.5))
    if local:
        h = curves['local_half']
        x = (curves['local_centre'] + np.arange(-h, h + 1)) * cfg['data']['grid_ms']
        w['lines'].append(figures.line(x, curves['local_ours'], 'score (around the correction)', MODEL_COLORS['ours'],
                                       width=1.5, dash='dot'))
    w['vlines'] += [dict(x=x, color='#888888', ls='dot', width=1, label='') for x in (-sw, sw)]
    for x, name, ls in ((0.0, 'as exported', 'solid'), (timing['start_off_ms'], 'head (+start offset)', 'dot'),
                        (timing['end_off_ms'], 'tail (+end offset)', 'dash')):
        if xlim[0] <= x <= xlim[1]:
            w['vlines'].append(dict(x=x, color='#444444', ls=ls, width=1.2, label=name))
    initial = info['initial_correction_ms']
    if c is not None and np.isfinite(initial) and initial != c and xlim[0] <= initial <= xlim[1]:
        w['vlines'].append(dict(x=initial, color='#777777', ls='dash', width=2, label='initial correction'))
    if c is not None:
        w['vlines'].append(dict(x=c, color='#FFA15A', ls='solid', width=3, label='correction'))

    timed = panels.timed()
    fig = figures.render_plotly(panels, f'{rid} · {info["condition"]} · block {info["intensity"]}', P.CURVES)
    fig.layout[f'xaxis{figures.axis_suffix(len(panels))}'].domain = (0, 1)
    fig = go.Figure([go.Scatter({k: v for k, v in tr.to_plotly_json().items() if k != 'type'}, **figures.checks())
                     if tr.type == 'scattergl' and len(tr.x) <= SVG_MAX_POINTS else tr for tr in fig.data],
                    fig.layout, _validate=P.VALIDATE_FIGURES)
    dest = out / subj / f'{rid}.html'
    dest.parent.mkdir(parents=True, exist_ok=True)
    bar = pageshell.toolbar(rid, len(timed), prev_name, next_name, None, P.CURVES, search=False)
    pageshell.write_figure(fig, dest, figures.autorange_script(panels), pageshell.head_html(), bar)
    return rid


# --------------------------------------------------------------------------------------------------------------------
# The summary pages (plain plotly, one figure each)
# --------------------------------------------------------------------------------------------------------------------
def summary_page(fig, path, title):
    from audit_core import pageshell
    bar = ('<div style="font-family:sans-serif;font-size:14px;margin:6px 0 2px 8px"><a href="index.html">index</a> · '
           '<a href="training.html">training</a> · <a href="calibration.html">calibration</a> · '
           '<a href="imbalansense.html">ImbalanSense</a> · <a href="report.md">report.md</a></div>')
    fig.update_layout(title=dict(text=title, x=0.5), template='plotly_white', hovermode='closest')
    fig.write_html(path, include_plotlyjs=pageshell.plotlyjs_src(path, path.parent),
                   config={'responsive': True, 'scrollZoom': True})
    # plotly's own <head> has no icon: add the empty one (as the other pages have) so browsers do not request
    # /favicon.ico, which the plain file server answers with a 404.
    text = path.read_text().replace('</head>', pageshell.NO_FAVICON + '</head>', 1)
    path.write_text(text.replace('<body>', '<body>' + bar, 1))


def training_page(out):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    m = pd.read_csv(out / 'metrics.csv')
    best = int(m.loc[m['val_auc'].idxmax(), 'epoch'])
    fig = make_subplots(rows=1, cols=3, subplot_titles=(
        'training loss (InfoNCE: 1 in sync against 8 shifted)', 'ranking accuracy',
        'validation AUROC per window (in sync against 30-200 ms)'))
    fig.add_trace(go.Scatter(x=m['epoch'], y=m['train_loss'], name='training loss', mode='lines+markers'), 1, 1)
    fig.add_trace(go.Scatter(x=m['epoch'], y=m['train_top1'], name='training: in sync ranked first',
                             mode='lines+markers'), 1, 2)
    fig.add_trace(go.Scatter(x=m['epoch'], y=m['val_top'], name='validation: in sync beats every shift',
                             mode='lines+markers'), 1, 2)
    fig.add_trace(go.Scatter(x=m['epoch'], y=m['val_auc'], name='validation AUROC', mode='lines+markers'), 1, 3)
    for k in range(1, 4):
        fig.add_vline(x=best, line_dash='dash', line_color='#888888', row=1, col=k)
        fig.update_xaxes(title_text='epoch', row=1, col=k)
    fig.update_layout(height=480, legend=dict(orientation='h', y=-0.2))
    summary_page(fig, out / 'training.html', f'Training ({len(m)} epochs; best.pt at epoch {best}, dashed)')


def roc(y, p):
    order = np.argsort(-p, kind='stable')
    y = y[order]
    return (np.concatenate([[0], np.cumsum(1 - y) / max((1 - y).sum(), 1)]),
            np.concatenate([[0], np.cumsum(y) / max(y.sum(), 1)]))


def calibration_page(out, cfg):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    rows = pd.read_csv(out / 'sessions_test.csv', dtype={'subject': str})
    lab = rows[rows['label'] >= 0]
    rates = pd.read_csv(out / 'rates_by_shift.csv')
    s = cfg['session']
    fig = make_subplots(rows=2, cols=3, vertical_spacing=0.14, specs=[[{}, {}, {}], [{'colspan': 2}, None, {}]],
                        subplot_titles=('reliability', f'ROC (desynced >= {s["desync_min_ms"]} ms, synced <= '
                                        f'{s["synced_max_ms"]} ms)', 'share flagged against the injected shift',
                                        'zero-lag score per session', 'flagged at small shifts (zoom)'))
    for (mo, col), color in zip(OUTPUTS, OUTPUT_COLORS):
        name = LABELS[(mo, col)]
        g = lab[lab['model'] == mo]
        y, p = g['label'].to_numpy(), g[col].to_numpy(float)
        k = np.clip(np.digitize(p, np.linspace(0, 1, 11)) - 1, 0, 9)
        b = [j for j in range(10) if (k == j).any()]
        fig.add_trace(go.Scatter(x=[p[k == j].mean() for j in b], y=[y[k == j].mean() for j in b], name=name,
                                 legendgroup=name, mode='lines+markers', line_color=color,
                                 customdata=[int((k == j).sum()) for j in b],
                                 hovertemplate='P %{x:.2f}: desynced %{y:.2f} (%{customdata} sessions)'), 1, 1)
        fpr, tpr = roc(y, p)
        fig.add_trace(go.Scatter(x=fpr, y=tpr, name=name, legendgroup=name, showlegend=False, line_color=color), 1, 2)
        r = rates[(rates['model'] == mo) & (rates['head'] == col[2:])]
        fig.add_trace(go.Scatter(x=r['abs_shift_ms'], y=r['flagged'], name=name, legendgroup=name, showlegend=False,
                                 mode='lines+markers', line_color=color), 1, 3)
        small = r[r['abs_shift_ms'] <= 100]
        fig.add_trace(go.Scatter(x=small['abs_shift_ms'], y=small['flagged'], name=name, legendgroup=name,
                                 showlegend=False, mode='lines+markers', line_color=color), 2, 3)
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', line=dict(dash='dash', color='#999999'),
                             showlegend=False, hoverinfo='skip'), 1, 1)
    g = lab[lab['model'] == 'ours']
    for v, name, color in ((0, 'synced', '#636EFA'), (1, 'desynced', '#EF553B')):
        fig.add_trace(go.Histogram(x=g[g['label'] == v]['s0'], name=f'{name} sessions', histnorm='probability',
                                   nbinsx=80, marker_color=color, opacity=0.6, legendgroup=name), 2, 1)
    fig.update_layout(barmode='overlay', height=900)
    fig.update_xaxes(title_text='P(desync)', row=1, col=1)
    fig.update_xaxes(title_text='false alarm rate', range=[0, 0.4], row=1, col=2)
    fig.update_yaxes(title_text='detection rate', range=[0.5, 1.01], row=1, col=2)
    for r_ in (1, 2):
        fig.update_xaxes(title_text='|right foot shift| (ms)', row=r_, col=3)
        fig.add_vrect(x0=s['synced_max_ms'], x1=s['desync_min_ms'], fillcolor='#dddddd', opacity=0.5, line_width=0,
                      row=r_, col=3)
    fig.update_xaxes(title_text='score at zero lag', row=2, col=1)
    n = lab[lab['model'] == 'ours']['session'].nunique()
    summary_page(fig, out / 'calibration.html', f'Calibration: held-out test subjects ({n} sessions of '
                 f'{cfg["evaluation"]["session_s"]} s, the right foot shifted; heads fitted on the validation '
                 'subjects; grey: the grey zone)')


def imbalansense_page(out, cfg, table):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    im = pd.read_csv(out / 'imbalansense.csv')
    d0 = im[(im['shift_ms'] == 0) & (im['n_windows'] > 0)]
    cd = pd.read_csv(out / 'imbalansense_corrected.csv')
    span = cfg['session']['span_ms']
    fig = make_subplots(rows=2, cols=2, vertical_spacing=0.14, subplot_titles=(
        f'as exported: the sweep\'s best shift against the end offset (|end offset| <= {span} ms)',
        'P(desync) (logistic) before and after our correction',
        'share flagged against the shift added to the export', 'the correction (candidates whose peak it is)'))
    for mo in ('ours',):
        g = d0[(d0['model'] == mo) & (d0['end_off_ms'].abs() <= span)]
        fig.add_trace(go.Scatter(x=g['end_off_ms'], y=g['best_ms'], mode='markers', name='best shift',
                                 marker=dict(color=MODEL_COLORS[mo], size=6, opacity=0.6), text=g['recording'],
                                 hovertemplate='%{text}: end offset %{x:.0f} ms, best shift %{y:.0f} ms'), 1, 1)
    fig.add_trace(go.Scatter(x=[-span, span], y=[-span, span], mode='lines', name='best shift = end offset',
                             line=dict(dash='dash', color='#999999')), 1, 1)
    g = cd[(cd['model'] == 'ours') & cd['p_logit'].notna()]
    for when, color in (('before', '#EF553B'), ('after', '#00CC96')):
        fig.add_trace(go.Histogram(x=g[g['when'] == when]['p_logit'], name=f'P(desync) {when}', nbinsx=20,
                                   marker_color=color, opacity=0.6), 1, 2)
    for (mo, col), color in zip(OUTPUTS, OUTPUT_COLORS):
        gg = im[(im['model'] == mo) & (im['n_windows'] > 0)]
        k = gg.groupby(gg['shift_ms'].abs())[col].apply(lambda v: (v >= 0.5).mean())
        fig.add_trace(go.Scatter(x=k.index, y=k.values, name=LABELS[(mo, col)], mode='lines+markers',
                                 line_color=color), 2, 1)
    v = table['candidate'].replace('', 'undecidable').value_counts()
    fig.add_trace(go.Bar(x=v.values, y=v.index, orientation='h', name='correction', marker_color='#636EFA',
                         showlegend=False), 2, 2)
    fig.update_layout(barmode='overlay', height=900)
    fig.update_xaxes(title_text='end offset (ms)', row=1, col=1)
    fig.update_yaxes(title_text='best shift (ms)', row=1, col=1)
    fig.update_xaxes(title_text='P(desync)', row=1, col=2)
    fig.update_xaxes(title_text='|added shift| (ms)', row=2, col=1)
    fig.update_yaxes(title_text='share flagged', row=2, col=1)
    fig.update_xaxes(title_text='recordings', row=2, col=2)
    summary_page(fig, out / 'imbalansense.html', f'ImbalanSense: {len(table)} recordings')


# --------------------------------------------------------------------------------------------------------------------
# Index
# --------------------------------------------------------------------------------------------------------------------
def index_notes(out, cfg, table):
    from audit_core.indexnotes import coverage_sections, section
    from .report import ALIGNMENT_FILE
    ev = pd.read_csv(out / 'evaluation.csv')
    ev = ev[ev['dataset'] == 'all']
    s = cfg['session']
    m = pd.read_csv(out / 'metrics.csv')
    corpus = pd.concat([pd.read_csv(resolve(cfg['paths']['corpus']) / f'{d}.csv') for d in cfg['corpus']['datasets']])
    hours = corpus['length'].sum() * cfg['data']['grid_ms'] / 3.6e6
    held = [f'{label_of(r.model, r.head)}: AUROC {r.auroc:.3f}, false alarms {100 * r.fpr:.1f}%, detected '
            f'{100 * r.tpr:.1f}%' for r in ev.itertuples()]
    n_flag = int((table['ours_before'] >= 0.5).sum())
    sections = coverage_sections(out / ALIGNMENT_FILE) + [
        section('Model', 'an L/R alignment encoder (MoCo v3) trained on the audited public datasets', [
            f'Positives: {hours:.1f} h of {", ".join(cfg["corpus"]["datasets"])} with each foot moved onto its '
            'reference clock by its audit correction: in sync by construction. Only windows where both feet move.',
            'Negatives: the right foot shifted 30-200 ms (never near a whole or half stride).',
            'A recording\'s curve: the score of L[i] against R[i + s] per shift s, averaged over its usable windows. '
            f'P(desync): a Platt head on the zero-lag score and a logistic head on the sweep within ±{s["span_ms"]} '
            'ms (zero-lag and best score, |best shift|, peak sharpness), fitted on held-out subjects.']),
        section('Training', f'{len(m)} epochs, best validation AUROC {m["val_auc"].max():.4f} per window: '
                '<a href="training.html">training</a>', ['Details: <a href="report.md">report.md</a>.']),
        section('Calibration', f'held-out test subjects, synced: |shift| <= {s["synced_max_ms"]} ms, desynced: >= '
                f'{s["desync_min_ms"]} ms: <a href="calibration.html">calibration</a>', held),
        section('ImbalanSense', f'{len(table)} recordings; the logistic head flags {n_flag} as desynced: '
                '<a href="imbalansense.html">summary</a>', [
                    timing_text() + ' Offsets: when the right foot starts / ends after the left (ms).',
                    description(cfg['imbalansense']),
                    'Click a recording for its page: before, after and the shift search.',
                    'Hatched: undecidable (no window where both feet move, or too short for the sweep).']),
    ]
    return (f'<h3>{TITLE} ({len(table)} recordings) <span class="sub">· settings: <a href="config.yaml">'
            f'config.yaml</a> · <a href="report.md">report.md</a> · alignment file: <a href="{ALIGNMENT_FILE}">'
            f'{ALIGNMENT_FILE}</a> · click a column header to sort · click a '
            f'triangle below for details</span></h3><div class="notes">{"".join(sections)}</div>')


def num(v, fmt='{:.2f}'):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return ''
    out = fmt.format(v)
    return out[1:] if out.startswith('-') and float(out) == 0 else out


def write_index(out, cfg, table):
    from audit_core import indexpage
    columns = [('', ['Recording']), ('Recording', ['User', 'Condition', 'Block', 'Timing']),
               ('P(desync) as exported', ['Logistic', 'Platt']),
               ('Our correction', ['Shift (ms)', 'Candidate', 'P(desync) after']),
               ('Right after left (ms)', ['Start', 'End'])]
    rows = []
    for r in table.itertuples():
        cells = [[f'<a href="{html.escape(r.subj)}/{html.escape(r.recording)}.html">{html.escape(r.recording)}</a>'],
                 html.escape(str(r.user)), html.escape(str(r.condition)), html.escape(str(r.intensity)), r.timing,
                 num(r.ours_before), num(r.platt_before),
                 num(r.correction_ms, '{:.0f}'), html.escape(r.candidate or ''), num(r.ours_after),
                 num(r.start_off_ms, '{:.0f}'), num(r.end_off_ms, '{:.0f}')]
        undecidable = not np.isfinite(r.ours_before)
        rows.append((cells, [False] * 5 + [undecidable] * 5 + [False] * 2))
    indexpage.write_index(out, TITLE, index_notes(out, cfg, table), columns, rows)


def write(cfg):
    out = resolve(cfg['paths']['out'])
    apply_display(cfg)
    cd = pd.read_csv(out / 'imbalansense_corrected.csv')
    one = lambda mo, when, col: cd[(cd['model'] == mo) & (cd['when'] == when)].set_index('recording')[col]
    base = cd.drop_duplicates('recording').set_index('recording')
    table = base[['user', 'condition', 'intensity', 'timing', 'start_off_ms', 'end_off_ms', 'correction_ms',
                  'candidate'] + REFINEMENT_COLUMNS].copy()
    table['ours_before'] = one('ours', 'before', 'p_logit')
    table['ours_after'] = one('ours', 'after', 'p_logit')
    table['platt_before'] = one('ours', 'before', 'p_platt')
    table['platt_after'] = one('ours', 'after', 'p_platt')
    table = table.reset_index().sort_values(['user', 'recording'])
    table['candidate'] = table['candidate'].fillna('')
    table['subj'] = table['user'].astype(str)
    training_page(out)
    calibration_page(out, cfg)
    imbalansense_page(out, cfg, table)
    write_index(out, cfg, table)

    z = np.load(out / 'imbalansense_curves.npz')
    at = {rid: k for k, rid in enumerate(z['recording'])}
    root = resolve(cfg['paths']['imbalansense']) / 'raw_recordings'
    names = [f'{r.subj}/{r.recording}' for r in table.itertuples()]
    jobs = []
    for k, r in enumerate(table.itertuples()):
        j = at[r.recording]
        jobs.append((cfg, root / f'{r.recording}.txt', r.subj, r.recording,
                     dict(span=int(z['span']), ours=z['ours'][j], local_half=int(z['local_half']),
                          local_centre=int(z['local_centre'][j]), local_ours=z['local_ours'][j]), r._asdict(),
                     names[k - 1] if k else None, names[k + 1] if k + 1 < len(names) else None, out))
    with ProcessPoolExecutor(max_workers=physical_cores()) as pool:
        for n, _ in enumerate(pool.map(recording_page, jobs, chunksize=4), 1):
            if n % 200 == 0:
                print(f'  {n}/{len(jobs)} recording pages', flush=True)
    print(f'pages: {out / "index.html"}', flush=True)
