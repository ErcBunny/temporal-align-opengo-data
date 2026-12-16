"""Generate the report's index.html from the same dataset registry as the figures."""

import html

from . import reference

CSS = """
  :root {
    --paper: #ffffff;
    --ink: #1e1c19;
    --muted: #6e675d;
    --hairline: #ddd5c7;
    --ref: #2e5d7a;
    --lr: #b5651d;
  }
  * { box-sizing: border-box; }
  html { scroll-behavior: smooth; }
  body {
    margin: 0;
    background: var(--paper);
    color: var(--ink);
    font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
    font-size: 15px;
    line-height: 1.5;
  }
  .page { max-width: 1600px; margin: 0 auto; padding: 36px 24px 72px; }
  header { border-bottom: 2px solid var(--ink); padding-bottom: 18px; margin-bottom: 8px; }
  .eyebrow {
    color: var(--muted); font-size: 11px; letter-spacing: .12em;
    text-transform: uppercase; font-weight: 600;
  }
  h1 {
    font-family: "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, serif;
    font-size: 34px; line-height: 1.1; margin: 8px 0 6px;
  }
  .meta { color: var(--muted); font-size: 12.5px; }
  .nav { display: flex; flex-wrap: wrap; gap: 6px; margin: 16px 0 6px; }
  .nav a {
    color: var(--muted); text-decoration: none; font-size: 12px;
    border: 1px solid var(--hairline); border-radius: 999px; padding: 4px 9px;
  }
  .nav a:hover { color: var(--ink); border-color: #b9afa0; }
  .nav .part { color: var(--ink); font-weight: 700; padding: 4px 2px; }
  section { margin-top: 42px; }
  .section-head {
    display: flex; align-items: baseline; gap: 12px;
    border-bottom: 1px solid var(--hairline); padding-bottom: 8px;
  }
  .section-head h2 {
    font-family: "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, serif;
    font-size: 25px; margin: 0;
  }
  .section-head .tag {
    font-size: 10.5px; letter-spacing: .1em; text-transform: uppercase;
    font-weight: 700; color: var(--muted);
  }
  figure { margin: 34px 0 0; }
  figcaption {
    font-size: 13px; color: var(--muted); margin-bottom: 8px;
  }
  figcaption b { color: var(--ink); font-weight: 700; }
  .subfig { margin-top: 14px; }
  .subfig .label {
    font-size: 11px; letter-spacing: .08em; text-transform: uppercase;
    color: var(--muted); font-weight: 700; margin-bottom: 5px;
  }
  .evidence-head, .evidence-row {
    display: grid; grid-template-columns: 130px repeat(3, 1fr);
    gap: 12px; align-items: start;
  }
  .evidence-head { margin: 4px 0 8px; }
  .evidence-row {
    border-top: 1px solid var(--hairline);
    padding-top: 14px; margin-top: 14px;
  }
  .row-label {
    font-family: "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, serif;
    font-size: 16px; font-weight: 700; line-height: 1.15;
  }
  .col-head {
    font-size: 11px; letter-spacing: .08em; text-transform: uppercase;
    color: var(--muted); font-weight: 700;
  }
  .col-head span {
    display: block; margin-top: 2px; text-transform: none;
    letter-spacing: 0; font-weight: 500; font-size: 11px;
  }
  .ncc-scale { margin-top: 6px; width: 120px; }
  .ncc-bar {
    height: 8px; border-radius: 2px;
    background: linear-gradient(to right, #fde725, #5ec962, #21918c, #3b528b, #440154);
  }
  .ncc-ticks {
    display: flex; justify-content: space-between;
    font-size: 10px; color: var(--muted); margin-top: 1px;
  }
  .ncc-legend {
    display: flex; align-items: center; gap: 12px; flex-wrap: wrap;
    font-size: 12px; color: var(--muted); margin: 4px 0 12px;
  }
  .ncc-legend .ncc-scale { margin-top: 0; width: 150px; }
  .legend-line {
    font-size: 12px; color: var(--muted); margin: 4px 0 12px;
  }
  @media (max-width: 900px) {
    .evidence-head { display: none; }
    .evidence-row { grid-template-columns: 1fr; gap: 8px; }
  }
  img { width: 100%; height: auto; display: block; }
  footer {
    margin-top: 56px; padding-top: 16px; border-top: 1px solid var(--hairline);
    color: var(--muted); font-size: 11.5px;
  }
"""

REF_FIGURES = (
    ('fig2', '2 · force validation', '<b>Figure 2 — Force-device validation.</b> Color = fit-pair NCC after.',
     'fig_force_validation.png',
     'Force-device validation for WearGait-PD, Castellaz ADL and KEDL'),
    ('fig3', '3 · breakpoints',
     '<b>Figure 3 — Breakpoints.</b> |step|; upper row left foot, lower row right foot; connector colour = |Δt|.',
     'fig3_breakpoints.png', 'Breakpoint step by dataset'),
    ('fig4', '4 · take + search', '<b>Figure 4 — Representative take and search.</b>',
     'fig4_take_search.png',
     'PRISM representative take with acceleration, angular velocity, Newton validation and per-segment searches'),
    ('fig5', '5 · grid end',
     '<b>Figure 5 — Search grid boundary.</b> WHIP push-ups, fitted rate at the grid end.',
     'fig5_grid_end.png',
     'WHIP push-ups with fitted rate at the search grid end, acceleration, angular velocity, Newton validation and search'),
    ('fig6', '6 · two-peak search',
     '<b>Figure 6 — Two-peak search.</b> WHIP typing take; the selected correction sits in the saddle between two coarse peaks.',
     'fig6_search_multipeak.png', 'WHIP typing take with two peaks in the rate-offset search'),
)

LR_FIGURES = (
    ('fig7', '7 · training + score', '<b>Figure 7 — Sync-model training and held-out score.</b>',
     'fig7_training.png', 'Training corpus, training curves and held-out raw score'),
    ('fig8', '8 · logit head', '<b>Figure 8 — Logit head: held-out evaluation.</b>',
     'fig8_heldout.png', 'Logit-head detection and calibration on held-out test subjects'),
    ('fig9', '9 · application', '<b>Figure 9 — Application improvement.</b>',
     'fig9_application.png', 'Before–after P(desync), one panel per insole-only dataset'),
    ('fig10', '10 · correction', '<b>Figure 10 — Correction distribution.</b>',
     'fig10_hist.png', 'Left–right correction histograms'),
    ('fig11', '11 · take + score', '<b>Figure 11 — Representative take and score curve.</b>',
     'fig11_take_score.png', 'ImbalanSense representative take and score curve'),
    ('fig12', '12 · multi-peak', '<b>Figure 12 — Multi-peak score curve.</b> GaitVibe toe-walk take, with before–after force alignment.',
     'fig12_multipeak.png',
     'GaitVibe toe-walk multi-peak score curve with before–after left and right force curves'),
)


def _nav_link(fig_id, label):
    return f'    <a href="#{fig_id}">{html.escape(label)}</a>'


def _figure(fig_id, caption, image, alt):
    return (
        f'    <figure id="{fig_id}">\n'
        f'      <figcaption>{caption}</figcaption>\n'
        f'      <img src="assets/{image}" alt="{html.escape(alt, quote=True)}">\n'
        f'    </figure>'
    )


def _evidence_figure(datasets):
    rows = []
    for spec in datasets:
        name = html.escape(spec['name'])
        key = spec['key']
        rows.append(
            '      <div class="evidence-row">\n'
            f'        <div class="row-label">{name}</div>\n'
            f'        <img src="assets/panel_pair_{key}.png" alt="{name} NCC and RMS before–after">\n'
            f'        <img src="assets/panel_newton_{key}.png" alt="{name} Newton validation">\n'
            f'        <img src="assets/panel_offset_{key}.png" alt="{name} offset and rate">\n'
            '      </div>'
        )
    rows_html = '\n\n'.join(rows)
    return (
        '    <figure id="fig1">\n'
        '      <figcaption><b>Figure 1 — Per-dataset alignment evidence.</b></figcaption>\n'
        '      <div class="ncc-legend">\n'
        '        <span>Colour in Newton validation and offset–rate panels = fit-pair NCC after correction</span>\n'
        '        <div class="ncc-scale"><div class="ncc-bar"></div><div class="ncc-ticks"><span>0</span><span>0.5</span><span>1</span></div></div>\n'
        '      </div>\n'
        '      <div class="evidence-head">\n'
        '        <div></div>\n'
        '        <div class="col-head">Fit pair<span>NCC and RMS before–after</span></div>\n'
        '        <div class="col-head">Newton validation<span>COM, else proxy</span></div>\n'
        '        <div class="col-head">Offset–rate<span>○ left · □ right</span>\n'
        '          <span>black ring = take-foot with breakpoint</span>\n'
        '        </div>\n'
        '      </div>\n\n'
        f'{rows_html}\n'
        '    </figure>'
    )


def render_html(datasets=None):
    datasets = reference.DATASETS if datasets is None else datasets
    ref_nav = '\n'.join(
        [_nav_link('fig1', '1 · dataset rows')]
        + [_nav_link(fig_id, label) for fig_id, label, _, _, _ in REF_FIGURES]
    )
    lr_nav = '\n'.join(
        _nav_link(fig_id, label) for fig_id, label, _, _, _ in LR_FIGURES
    )
    ref_figures = '\n\n'.join(
        [_evidence_figure(datasets)]
        + [_figure(fig_id, caption, image, alt)
           for fig_id, _, caption, image, alt in REF_FIGURES]
    )
    lr_figures = '\n\n'.join(
        _figure(fig_id, caption, image, alt)
        for fig_id, _, caption, image, alt in LR_FIGURES
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>OpenGo temporal alignment audit figures</title>
<style>{CSS}</style>
</head>
<body>
<div class="page">

  <header>
    <div class="eyebrow">OpenGo temporal alignment audit</div>
    <h1>Alignment audit figures</h1>
    <div class="meta">Generated from the alignment files and the learned L/R model bundle of the current audit run.</div>
  </header>

  <nav class="nav" aria-label="Figure navigation">
    <span class="part">Ref</span>
{ref_nav}
    <span class="part">LR</span>
{lr_nav}
  </nav>

  <section id="ref">
    <div class="section-head"><span class="tag">Part 1</span><h2>Insole–reference audit</h2></div>

{ref_figures}
  </section>

  <section id="lr">
    <div class="section-head"><span class="tag">Part 2</span><h2>Left–right audit</h2></div>

{lr_figures}
  </section>

  <footer>All panels are generated from the current audit outputs.</footer>

</div>
</body>
</html>
"""


def write_index(out_dir, datasets=None):
    """Write ``<out_dir>/index.html``."""
    path = out_dir / 'index.html'
    path.write_text(render_html(datasets))
    print('wrote', path, flush=True)