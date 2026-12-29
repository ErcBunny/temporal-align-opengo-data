"""Common display settings, diagnostics and tables for learned L/R pages."""

import html

import numpy as np
import pandas as pd


def apply_display(cfg):
    """audit_core's figure settings (params) from the config's figure and display sections."""
    from . import params as P
    f, d = cfg['figure'], cfg['display']
    P.apply(dict(ROW_HEIGHT_PX=f['row_height_px'], MIN_WIDTH_PX=f['min_width_px'], FIGURE_TITLE_PX=f['title_px'],
                 COLORBAR_SPACE_PX=f['colorbar_space_px'], VALIDATE_FIGURES=f['validate'], CURVES=d['curves'],
                 IMU_LOWPASS_HZ=0.0))


def p_text(v):
    return '–' if v is None or not np.isfinite(v) else f'{v:.2f}'


def roc(y, p):
    order = np.argsort(-p, kind='stable')
    y = y[order]
    return (np.concatenate([[0], np.cumsum(1 - y) / max((1 - y).sum(), 1)]),
            np.concatenate([[0], np.cumsum(y) / max(y.sum(), 1)]))


def num(v, fmt='{:.2f}'):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return ''
    out = fmt.format(v)
    return out[1:] if out.startswith('-') and float(out) == 0 else out


def write_session_index(out, cfg, table, title, notes):
    from . import indexpage
    columns = [('', ['Take']), ('Take', ['Subject', 'Condition', 'Timing']),
               ('P(desync) as exported', ['Logistic', 'Platt']),
               ('Our correction', ['Shift (ms)', 'Candidate', 'P(desync) after']),
               ('Right after left (ms)', ['Start', 'End'])]
    rows = []
    for r in table.itertuples(index=False):
        link = f'<a href="{html.escape(r.subject)}/{html.escape(r.condition)}.html">{html.escape(r.take)}</a>'
        cells = [[link], html.escape(str(r.subject)), html.escape(str(r.condition)), r.timing,
                 num(r.logit_before), num(r.platt_before), num(r.correction_ms, '{:.0f}'),
                 html.escape(r.candidate), num(r.logit_after), num(r.start_off_ms, '{:.0f}'),
                 num(r.end_off_ms, '{:.0f}')]
        undecidable = not np.isfinite(r.logit_before)
        rows.append((cells, [False] * 4 + [undecidable] * 5 + [False] * 2))
    indexpage.write_index(out, title, notes, columns, rows)


OUTPUT_COLORS = ['#636EFA', '#EF553B', '#00CC96', '#AB63FA', '#FFA15A', '#19D3F3']
MODEL_COLORS = {'ours': '#00CC96'}
SVG_MAX_POINTS = 20000


def recording_page(args, *, read, max_gap_frames, exported_clock='absolute time stamps',
                   unit='session', figure_title=None, destination=None, after_note=None,
                   mark_outside=False):
    """The session's page: before and after on the time axis, the shift search below on its own axis."""
    cfg, path, take, curves, row, prev_name, next_name, out = args
    import plotly.graph_objects as go
    from . import figures, pageshell, takefigure
    from . import params as P
    apply_display(cfg)
    L, R, bad, info = read(path, max_gap_frames)
    g = cfg['data']['grid_ms'] / 1000
    t = info['t0_s'] + np.arange(len(L)) * g
    c = row['correction_ms']
    c = None if c is None or not np.isfinite(c) else c
    left_bad, right_bad = (bad[:, 0], bad[:, 1]) if bad.ndim == 2 else (bad, bad)
    fL, fR = np.where(left_bad, np.nan, L[:, 0]), np.where(right_bad, np.nan, R[:, 0])
    panels = takefigure.Panels()
    p = panels.add('before', 1.3, (f"Before: both feet's total force as exported (OpenGo's {exported_clock})",
                                   f'{row["timing"]}: the right foot starts {info["start_off_ms"]:.0f} ms and ends '
                                   f'{info["end_off_ms"]:.0f} ms after the left (by the export\'s time stamps)'), 'N')
    p['lines'] += [figures.line(t, fL, 'left', figures.C0), figures.line(t, fR, 'right', figures.C1)]
    p['note'] = f'P(desync): logistic {p_text(row["logit_before"])}, Platt {p_text(row["platt_before"])}'
    if c is None:
        title, shift = ('After: no correction (no window where both feet move)',), 0.0
        note = 'P(desync) after: – (not scored)'
    else:
        how = f'{abs(c):.0f} ms {"later" if c < 0 else "earlier"}' if c else 'not at all'
        title = (f'After: the right foot moved {how} (our correction: {row["candidate"]})',
                 f'initial correction {row["initial_correction_ms"]:.0f} ms; candidate radius '
                 f'{row["refinement_ms"]:.0f} ms (limit {row["refinement_limit_ms"]:.0f} ms); '
                 f'{row["refinement_status"]}; raw score gain {num(row["score_gain"], "{:.3f}")}')
        shift = c / 1000
        note = f'P(desync) after: logistic {p_text(row["logit_after"])}, Platt {p_text(row["platt_after"])}'
    p = panels.add('after', 1.3, title, 'N', xlabel='time (s, the export\'s)')
    p['lines'] += [figures.line(t, fL, 'left', figures.C0),
                   figures.line(t - shift, fR, 'right (moved)', figures.C1)]
    p['note'] = note if after_note is None else after_note

    span, grid = curves['span'], cfg['data']['grid_ms']
    shifts = np.arange(-span, span + 1) * grid
    sw = cfg['session']['span_ms']
    w = panels.add('search', 1.5, ('Diagnostic shift sweep: the alignment score against the right foot\'s shift',
                                   f"the mean over the {unit}'s usable windows of the score of L[i] against "
                                   f'R[i + s]; P(desync) reads the sweep within ±{sw} ms (dotted)'),
                   'alignment score', col='wide', xlabel='right foot shift s (ms)')
    w['note'] = ('This plot averages the available windows independently at each shift (excluding long-gap frames '
                 'and their encoder receptive field); counts may vary. '
                 'Classifier features use fixed valid rows and common clean steps over their narrow read range. '
                 'Coarse proposals retain their own windows; specific final maps are compared separately on common windows.')
    xlim = (-shifts[-1], shifts[-1])
    local = np.isfinite(curves['local_ours']).any()
    if local:
        h, lc = curves['local_half'], curves['local_centre'] * grid
        xlim = (min(xlim[0], lc - h * grid), max(xlim[1], lc + h * grid))
        w['xlim'] = xlim
    if np.isfinite(curves['ours']).any():
        w['lines'].append(figures.line(shifts, curves['ours'], 'diagnostic mean', MODEL_COLORS['ours'], width=1.5))
    if local:
        h = curves['local_half']
        x = (curves['local_centre'] + np.arange(-h, h + 1)) * grid
        w['lines'].append(figures.line(x, curves['local_ours'], 'score (around the correction)', MODEL_COLORS['ours'],
                                       width=1.5, dash='dot'))
    w['vlines'] += [dict(x=x, color='#888888', ls='dot', width=1, label='') for x in (-sw, sw)]
    for x, name, ls in ((0.0, 'as exported', 'solid'), (info['start_off_ms'], 'head (+start offset)', 'dot'),
                        (info['end_off_ms'], 'tail (+end offset)', 'dash')):
        if xlim[0] <= x <= xlim[1]:
            w['vlines'].append(dict(x=x, color='#444444', ls=ls, width=1.2, label=name))
    initial = row['initial_correction_ms']
    if c is not None and np.isfinite(initial) and initial != c and xlim[0] <= initial <= xlim[1]:
        w['vlines'].append(dict(x=initial, color='#777777', ls='dash', width=2, label='initial correction'))
    if c is not None and (mark_outside or xlim[0] <= c <= xlim[1]):
        w['vlines'].append(dict(x=c, color='#FFA15A', ls='solid', width=3, label='correction'))

    timed = panels.timed()
    fig = figures.render_plotly(panels, figure_title or f'{info["subject"]} · {info["condition"]} · {row["duration_s"]:.0f} s · '
                                        f'{row["timing"]}', P.CURVES)
    fig.layout[f'xaxis{figures.axis_suffix(len(panels))}'].domain = (0, 1)
    fig = go.Figure([go.Scatter({k: v for k, v in tr.to_plotly_json().items() if k != 'type'}, **figures.checks())
                     if tr.type == 'scattergl' and len(tr.x) <= SVG_MAX_POINTS else tr for tr in fig.data],
                    fig.layout, _validate=P.VALIDATE_FIGURES)
    dest = destination or out / row['subject'] / f'{row["condition"]}.html'
    dest.parent.mkdir(parents=True, exist_ok=True)
    bar = pageshell.toolbar(take, len(timed), prev_name, next_name, None, P.CURVES, search=False)
    pageshell.write_figure(fig, dest, figures.autorange_script(panels), pageshell.head_html(), bar)
    return take


def summary_page(fig, path, title, *, dataset, label, note=''):
    from . import pageshell
    bar = ('<div style="font-family:sans-serif;font-size:14px;margin:6px 0 2px 8px"><a href="index.html">index</a> · '
           '<a href="training.html">training</a> · <a href="calibration.html">calibration</a> · '
           f'<a href="{dataset}.html">{label}</a> · <a href="report.md">report.md</a></div>')
    note = (f'<div style="font-family:sans-serif;font-size:13px;color:#555;max-width:1100px;'
            f'margin:2px 8px 6px 8px;line-height:1.35">{note}</div>') if note else ''
    fig.update_layout(title=dict(text=title, x=0.5), template='plotly_white', hovermode='closest')
    fig.write_html(path, include_plotlyjs=pageshell.plotlyjs_src(path, path.parent),
                   config={'responsive': True, 'scrollZoom': True})
    # plotly's own <head> has no icon: add the empty one (as the other pages have) so browsers do not request
    # /favicon.ico, which the plain file server answers with a 404.
    text = path.read_text().replace('</head>', pageshell.NO_FAVICON + '</head>', 1)
    path.write_text(text.replace('<body>', '<body>' + bar + note, 1))


def training_figure(model):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    m = pd.read_csv(model / 'metrics.csv')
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
    return fig, len(m), best


def calibration_figure(model, cfg, outputs, labels, *, threshold_format='g'):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    rows = pd.read_csv(model / 'sessions_test.csv', dtype={'subject': str})
    lab = rows[rows['label'] >= 0]
    rates = pd.read_csv(model / 'rates_by_shift.csv')
    s = cfg['session']
    fig = make_subplots(rows=2, cols=3, vertical_spacing=0.14, specs=[[{}, {}, {}], [{'colspan': 2}, None, {}]],
                        subplot_titles=('reliability', f'ROC (desynced >= {s["desync_min_ms"]:{threshold_format}} ms, synced <= '
                                        f'{s["synced_max_ms"]:{threshold_format}} ms)', 'share flagged against the injected shift',
                                        'zero-lag score per session', 'flagged at small shifts (zoom)'))
    for (mo, col), color in zip(outputs, OUTPUT_COLORS):
        name = labels[(mo, col)]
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
    return fig, n


def session_figure(out, cfg, table, *, dataset, outputs, labels):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    im = pd.read_csv(out / f'{dataset}.csv')
    d0 = im[(im['shift_ms'] == 0) & (im['n_windows'] > 0)]
    cd = pd.read_csv(out / f'{dataset}_corrected.csv')
    cd = cd[cd['model'] == 'ours']
    span = cfg['session']['span_ms']
    fig = make_subplots(rows=2, cols=2, vertical_spacing=0.14, subplot_titles=(
        f'as exported: the sweep\'s best shift against the end offset (|end offset| <= {span} ms)',
        'P(desync) (logistic) before and after our correction',
        'share flagged against the shift added to the export', 'the correction (candidates whose peak it is)'))
    for mo in ('ours',):
        g = d0[(d0['model'] == mo) & (d0['end_off_ms'].abs() <= span)]
        fig.add_trace(go.Scatter(x=g['end_off_ms'], y=g['best_ms'], mode='markers', name='best shift',
                                 marker=dict(color=MODEL_COLORS[mo], size=6, opacity=0.6), text=g['take'],
                                 hovertemplate='%{text}: end offset %{x:.0f} ms, best shift %{y:.0f} ms'), 1, 1)
    fig.add_trace(go.Scatter(x=[-span, span], y=[-span, span], mode='lines', name='best shift = end offset',
                             line=dict(dash='dash', color='#999999')), 1, 1)
    g = cd[cd['p_logit'].notna()]
    for when, color in (('before', '#EF553B'), ('after', '#00CC96')):
        fig.add_trace(go.Histogram(x=g[g['when'] == when]['p_logit'], name=f'P(desync) {when}', nbinsx=20,
                                   marker_color=color, opacity=0.6), 1, 2)
    for (mo, col), color in zip(outputs, OUTPUT_COLORS):
        gg = im[(im['model'] == mo) & (im['n_windows'] > 0)]
        k = gg.groupby(gg['shift_ms'].abs())[col].apply(lambda v: (v >= 0.5).mean())
        fig.add_trace(go.Scatter(x=k.index, y=k.values, name=labels[(mo, col)], mode='lines+markers',
                                 line_color=color), 2, 1)
    v = table['candidate'].replace('', 'no correction').value_counts()
    fig.add_trace(go.Bar(x=v.values, y=v.index, orientation='h', name='correction', marker_color='#636EFA',
                         showlegend=False), 2, 2)
    fig.update_layout(barmode='overlay', height=900)
    fig.update_xaxes(title_text='end offset (ms)', row=1, col=1)
    fig.update_yaxes(title_text='best shift (ms)', row=1, col=1)
    fig.update_xaxes(title_text='P(desync)', row=1, col=2)
    fig.update_xaxes(title_text='|added shift| (ms)', row=2, col=1)
    fig.update_yaxes(title_text='share flagged', row=2, col=1)
    fig.update_xaxes(title_text='sessions', row=2, col=2)
    return fig


def session_table(out, dataset, refinement_columns):
    """Preserve NPZ recording order and the existing before/after row projection."""
    cd = pd.read_csv(out / f'{dataset}_corrected.csv')
    cd = cd[cd['model'] == 'ours']
    z = np.load(out / f'{dataset}_curves.npz')
    order = [str(t) for t in z['take']]
    groups = {take: g for take, g in cd.groupby('take')}
    rows = []
    for take in order:
        g = groups[take]
        b = g[g['when'] == 'before'].iloc[0]
        a = g[g['when'] == 'after']
        rows.append(dict(take=take, subject=b['subject'], condition=b['condition'], duration_s=b['duration_s'],
                         timing=b['timing'], start_off_ms=b['start_off_ms'], end_off_ms=b['end_off_ms'],
                         gap_rows_l=b['gap_rows_l'], gap_rows_r=b['gap_rows_r'], omitted_rows=b['omitted_rows'],
                         long_gap_rows=b['long_gap_rows'], correction_ms=b['correction_ms'],
                         candidate='' if pd.isna(b['candidate']) else b['candidate'],
                         **{key: b[key] for key in refinement_columns},
                         platt_before=b['p_platt'], logit_before=b['p_logit'],
                         platt_after=a['p_platt'].iloc[0] if len(a) else np.nan,
                         logit_after=a['p_logit'].iloc[0] if len(a) else np.nan))
    return pd.DataFrame(rows), z


def curve_at(curves, index):
    """The existing wide and candidate-centred curves for one recording."""
    return dict(span=int(curves['span']), ours=curves['ours'][index],
                local_half=int(curves['local_half']), local_centre=int(curves['local_centre'][index]),
                local_ours=curves['local_ours'][index])


def write_recording_jobs(jobs, worker, workers, *, progress_every=20, unit='session'):
    """Write independent pages in worker processes, preserving job and progress order."""
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for n, _ in enumerate(pool.map(worker, jobs, chunksize=4), 1):
            if n % progress_every == 0:
                print(f'  {n}/{len(jobs)} {unit} pages', flush=True)


def session_jobs(cfg, out, table, curves, paths):
    """GaitVibe/Wipperman page arguments with their existing navigation order."""
    at = {str(take): k for k, take in enumerate(curves['take'])}
    names = [f'{r.subject}/{r.condition}' for r in table.itertuples(index=False)]
    return [(cfg, paths[r.take], r.take, curve_at(curves, at[r.take]), r._asdict(),
             names[k - 1] if k else None, names[k + 1] if k + 1 < len(names) else None, out)
            for k, r in enumerate(table.itertuples(index=False))]
