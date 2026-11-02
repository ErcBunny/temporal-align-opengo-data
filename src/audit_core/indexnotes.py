"""The notes above the index table: one section per topic in reading order, each with its key definition
on one line and the details folded below it. The sections every audit has are built here from the run's
settings; each audit adds its own (column groups, checks, ...)."""

import html
import json

from . import figures
from . import params as P


def m(x):
    """``x`` set as maths."""
    return f'<span class="m">{x}</span>'


def section(title, line, details):
    """A note: ``title`` and its one-line definition, the ``details`` (list items) folded below."""
    body = ''.join(f'<li>{d}</li>' for d in details)
    return f'<details><summary><b>{title}</b>: {line}</summary><ul>{body}</ul></details>'


def coverage_sections(alignment):
    """The first notes, from the alignment file at ``alignment`` (alignfile.write()): Sources (the original data and
    the authors' code), Coverage (each stream of the dataset, its status and why) and Caveats (each kind: how many,
    what it means, what to do); none without the file."""
    if not alignment.exists():
        return []
    doc = json.loads(alignment.read_text())
    if 'coverage' not in doc:
        return []
    streams, items = doc['coverage']['streams'], doc['caveats']['items']
    count = {s: sum(x['status'] == s for x in streams) for s in ('corrected', 'reference', 'checked', 'not corrected')}
    src = doc.get('sources')
    out = [section('Sources', html.escape(src['dataset']), [
        f'<b>{k.replace("_", " ").capitalize()}</b>: {html.escape(src[k])}' for k in ('get', 'data_dir', 'authors_code')
    ])] if src else []
    out += [section('Coverage', ', '.join(f'{n} {s}' for s, n in count.items() if n) + ' (streams of the dataset); '
                   f'rebuild the corrected data with {alignment.parent.name}/reconstruct.py (standalone)',
                   [f'<b>{html.escape(x["stream"])}</b> ({x["status"]}): {html.escape(x["note"])}' for x in streams])]
    if items:
        out.append(section('Caveats', ', '.join(f'{html.escape(c["what"])} ({c["n"]})' for c in items) +
                           '; the takes are listed in the alignment file',
                           [f'<b>{html.escape(c["what"])}</b> ({c["n"]}): {html.escape(c["meaning"])} '
                            f'<i>What to do</i>: {html.escape(c["advice"])}' for c in items]))
    return out


def notes_html(title, n_takes, out_dir, alignment, sections):
    """The heading (the audit, the config copy, the alignment file, linked when it is under ``out_dir``, the
    served pages) and the notes: the alignment file's coverage and caveats (coverage_sections()), then
    ``sections``."""
    try:
        file = f'<a href="{alignment.resolve().relative_to(out_dir.resolve()).as_posix()}">{alignment.name}</a>'
    except ValueError:
        file = str(alignment)
    sections = coverage_sections(alignment) + list(sections)
    return (f'<h3>{title} ({n_takes} takes) <span class="sub">· settings: <a href="config.yaml">config.yaml</a> · '
            f'alignment file (all it takes to build the aligned data): {file} · search: a take’s correction '
            'search (NCC over offset x rate) · click a column header to sort · click a triangle below for '
            f'details</span></h3><div class="notes">{"".join(sections)}</div>')


# In the units the pages give: t in s, d in ms, ρ in ppm.
STEP = m('Δ<sub><i>k</i></sub> = <i>d</i><sub><i>k</i>+1</sub> + 10<sup>−3</sup> <i>ρ</i><sub><i>k</i>+1</sub>'
         '·(<i>t</i><sub>b</sub> − <i>t</i><sub><i>k</i>+1</sub>) − <i>d<sub>k</sub></i> − '
         '10<sup>−3</sup> <i>ρ<sub>k</sub></i>·(<i>t</i><sub>b</sub> − <i>t<sub>k</sub></i>)') + ' ms'


def split_tests_text():
    """The breakpoint search's split test, from the settings."""
    return ('Each candidate side selects the integer-frame shift maximizing multichannel NCC. '
            f'A split counts when it removes at least {P.CP_MIN_GAIN:.0%} of its segment’s minimum squared residual over constant shifts, the shift '
            f'jumps by at least {P.CP_MIN_SHIFT_MS:g} ms, and each side is at least {P.CP_MIN_SPLIT_S:g} s long with '
            f'an NCC of at least {P.CP_MIN_SIDE_NCC:g} at its own best shift; shifts searched within '
            f'±{P.CP_MAX_SHIFT_S:g} s. After candidate selection, each segment’s integer-frame shift is '
            'refitted by maximizing multichannel NCC in the same search window.')


def merge_text(what='A breakpoint'):
    """The merge of breakpoints that only split a steady drift (fitting.merge_drift()) and the misfit check of
    those left (fitting.misfit_check())."""
    return (f'{what} whose step is below {P.MERGE_MAX_STEP_MS:g} ms and without which the corrected NCC drops by at '
            f'most {P.MERGE_MAX_NCC_LOSS:g} is merged: a steady drift alone can pass the split tests, which give each '
            f'side a constant shift. The breakpoints left are kept only if they remove at least '
            f'{P.MIN_MISFIT_REMOVED:.0%} of the misfit 1 - NCC of the pair as one segment.')


def breaks_section(sensor='sensor', unit='frame', tests=None):
    """Break, Step. ``sensor``: what loses time at a negative step; ``unit``: what the residual is per;
    ``tests``: the details on how breakpoints are found (default: the split tests and the merge)."""
    return section('Break, Step', f'number of breakpoints (binary segmentation of the per-{unit} residual) and the '
                   'step at each in ms; with breakpoints, each further segment has a row of its own (↳ segment '
                   '<i>k</i>) with the step into it and its offset',
                   (tests or [split_tests_text(), merge_text()]) + [
        f'Step at breakpoint <i>k</i> (at time {m("<i>t</i><sub>b</sub>")}): the jump of the corrected offset '
        f'there, {STEP}, each side’s line (offset, centre and rate as below) taken at the breakpoint; '
        f'negative: the {sensor} lost that much time (a gap, shaded on the take’s page). It carries each '
        'side’s rate uncertainty times its distance from its centre.'])


def offset_rate_section(reference, sensor='sensor', sample=None, rate_note='', steps=None,
                        inactive='keeps its integer-lag NCC shift'):
    """Offset, Rate. ``reference``: the clock the sensor is put on (OMC, Xsens); ``sensor``: what is late at
    a positive offset; ``sample``: 'a sensor sample at <i>t</i>' (default from ``sensor``); ``rate_note``: a
    sentence on the rate; ``steps``: (coarse, fine) steps text of the search grids (default
    figures.coarse_steps_text() / fine_steps_text()); ``inactive``: what an inactive segment's offset is."""
    coarse, fine = steps or (figures.coarse_steps_text(), figures.fine_steps_text())
    sample = sample or f'a{"n" if sensor[0] in "aeiou" else ""} {sensor} sample at <i>t</i>'
    centre = m('<i>t<sub>j</sub></i> = Σ <i>w</i>(<i>t</i>) <i>t</i> / Σ <i>w</i>(<i>t</i>)')
    weight = m(f'<i>w</i>(<i>t</i>) = Σ<sub>channels</sub> (d<i>y</i><sub>{reference}</sub>/d<i>t</i>)'
               '<sup>2</sup>')
    return section(
        'Offset, Rate',
        m('<i>t</i>′ = <i>t</i> − <i>d<sub>j</sub></i> / 1000 − 10<sup>−6</sup> <i>ρ<sub>j</sub></i>·(<i>t</i> '
          '− <i>t<sub>j</sub></i>)') + f': {sample} in segment <i>j</i> belongs at {reference} time '
        f"<i>t</i>′ (<i>t</i>, <i>t</i>′, <i>t<sub>j</sub></i> in s, <i>d<sub>j</sub></i> in ms, "
        f"{m('<i>ρ<sub>j</sub></i>')} in ppm); {m('<i>ρ</i>')}: 1 ppm = 0.06 ms per minute (100 ppm = 6 ms/min)", [
            f"{m('<i>d<sub>j</sub></i>')} (Offset): offset of segment <i>j</i> (between breakpoints) in ms, one row "
            f'per segment; positive = the {sensor} is late. {m("<i>t<sub>j</sub></i>")}: the time in s it holds at '
            f'(the fitted excitation centre, in the alignment file and the take’s page). The index’s '
            'Segment offset anchor toggle defaults to the segment midpoint; it changes the displayed offsets, '
            'their sorting and histograms. Hover over an offset for its anchor time on the fitting grid. '
            f'{m("<i>ρ<sub>j</sub></i>")} (Rate): '
            f'the clock rate of segment <i>j</i> in ppm ({m("10<sup>−6</sup>")} s per s), one row per segment, '
            'the one of maximum NCC of the segment, always used: each segment is fitted on its own (a breakpoint can '
            'hide a small step or come with a change of the rate, so one rate for the take need not fit its '
            'segments); a short segment’s rate is poorly determined (its plateau, in the alignment file, is '
            f"wide). {rate_note}{' ' if rate_note else ''}{m('<i>t</i> = frame / <i>f</i><sub>s</sub>')}; segment "
            f"<i>j</i> is frames {m('[<i>a<sub>j</sub></i>, <i>b<sub>j</sub></i>)')} (from 0 to <i>N</i>, split at "
            'the breakpoints).',
            f'{m("<i>t<sub>j</sub></i>")}: {centre} over the segment’s frames, {weight} (where a small shift '
            f'changes the residual most): there a change of the rate leaves the best offset in place when {sensor} '
            f'and {reference} have the same waveform.',
            'Segment midpoint: '
            f'{m("<i>c<sub>j</sub></i> = (<i>a<sub>j</sub></i> + <i>b<sub>j</sub></i> − 1) / (2<i>f</i><sub>s</sub>)")}, '
            'halfway between the segment’s first and last sample times; the offset there is '
            f'{m("<i>d<sub>j</sub></i> + 10<sup>−3</sup><i>ρ<sub>j</sub></i>(<i>c<sub>j</sub></i> − <i>t<sub>j</sub></i>)")} '
            '(ms). This is the same fitted line at another anchor: the rate, breakpoint steps, correction, '
            'alignment file and search page stay the same.',
            f'The search takes the {coarse} first, then the {fine} over the smallest box around the coarse points '
            f'within {max(P.RATE_PLATEAU_TOL, P.ELLIPSE_FIT_DROP):g} of the segment’s best, a coarse step '
            'beyond it.',
            'The peak of each segment’s NCC over rate x offset is an ellipse (a quadratic fitted within '
            f'{P.ELLIPSE_FIT_DROP:g} of the maximum): the area of its contour {P.RATE_PLATEAU_TOL:g} below its top '
            '(ms x ppm, how large the peak is) and its tilt are in the alignment file and on the search page, with '
            f'the plateaus (the rates and the offsets within {P.RATE_PLATEAU_TOL:g} of the best, min and max).',
            f'* after an offset: a segment with less than {P.MIN_ACTIVE_S:g} s of motion (the reference changing by '
            f'more than {P.MIN_EXCITATION:g} m/s² RMS over {P.CP_MIN_SHIFT_MS:g} ms); it has no rate and '
            f'{inactive}.'])


def ncc_section(over, details=(), before='as released'):
    """NCC before / after / gain: zero-lag NCC ``before`` (as released) and corrected, ``over`` (the frames it
    is taken over), then ``details``."""
    return section('NCC before / after / ↑',
                   m('NCC ↑ = (NCC<sub>after</sub> − NCC<sub>before</sub>) / |NCC<sub>before</sub>|')
                   + ' in %', [f'Zero-lag NCC {before} and corrected, {over}.', *details])


def margin_section():
    """NCC margin (fitting.peak_margin())."""
    return section('NCC margin',
                   m('<i>r</i>(<i>L</i>*) − max<sub>|<i>L</i> − <i>L</i>*| ≥ '
                     f'{P.MARGIN_EXCLUDE_MS:g} ms</sub> <i>r</i>(<i>L</i>)') + ', smallest over the segments', [
        f"{m('<i>r</i>(<i>L</i>)')}: NCC of the corrected pair at whole-frame lag <i>L</i>, "
        f"{m('|<i>L</i>| ≤ ' + f'{P.MARGIN_RANGE_S:g} s')}; <i>L</i>* is the peak’s lag.",
        'Small = another lag, e.g. a gait cycle off, fits almost as well.'])


def rms_section(detail):
    """RMS before / after / drop; ``detail``: what is RMSed, over which frames."""
    return section('RMS before / after / ↓',
                   m('RMS ↓ = 1 − RMS<sub>after</sub> / RMS<sub>before</sub>') + ' in %', [detail])
