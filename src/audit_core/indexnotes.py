"""The notes above the index table: one section per topic in reading order, each with its key definition
on one line and the details folded below it. The sections every audit has are built here from the run's
settings; each audit adds its own (column groups, checks, ...)."""

import html
import json

from . import figures
from . import params as P
from .inertial import acceleration_description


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
    doc = json.loads(alignment.read_text(encoding='utf-8'))
    if 'coverage' not in doc:
        return []
    streams, items = doc['coverage']['streams'], doc['caveats']['items']
    count = {s: sum(x['status'] == s for x in streams) for s in ('corrected', 'reference', 'checked', 'not corrected')}
    src = doc.get('sources')
    out = [section('Sources', html.escape(src['dataset']), [
        f'<b>{k.replace("_", " ").capitalize()}</b>: {html.escape(src[k])}' for k in ('get', 'data_dir', 'authors_code')
    ])] if src else []
    out += [section('Coverage', ', '.join(f'{n} {s}' for s, n in count.items() if n) + ' (streams of the dataset); '
                   'rebuild the corrected data with the repository\'s src/reconstruct.py (standalone; it is not '
                   'copied into this release)',
                   [f'<b>{html.escape(x["stream"])}</b> ({x["status"]}): {html.escape(x["note"])}' for x in streams])]
    if items:
        out.append(section('Caveats', ', '.join(f'{html.escape(c["what"])} ({c["n"]})' for c in items) +
                           '; the takes are listed in the alignment file',
                           [f'<b>{html.escape(c["what"])}</b> ({c["n"]}): {html.escape(c["meaning"])} '
                            f'<i>What to do</i>: {html.escape(c["advice"])}' for c in items]))
    policy = doc.get('model', {}).get('preprocessing', {}).get('parameter_policy')
    if policy and policy['reference_roles']:
        effective = policy['effective_settings']
        filters = {k: effective[k] for k in ('smoothing', 'omc', 'xsens', 'methods', 'signals') if k in effective}
        out.append(section('Processing policy', policy['analysis_bandwidth'], [
            html.escape(doc['model']['preprocessing']['filter_passes']),
            'Stage roles: ' + html.escape(json.dumps(policy['reference_roles'])),
            'Effective filter settings: ' + html.escape(json.dumps(filters)),
            'Effective correction/search settings: ' + html.escape(json.dumps({k: effective[k]
                for k in ('breakpoints', 'correction', 'reporting') if k in effective})),
            *[html.escape(f'{x["parameter"]}: {x.get("value", "separate validation role")}. {x["reason"]}')
              for x in policy['exceptions']],
            'Optical/BVH poses use rotation-invariant Hampel processing; measured inertial and '
            'inertial-derived references retain their source observations without optical outlier replacement.'
        ]))
    return out


def notes_html(title, n_takes, out_dir, alignment, sections):
    """The heading (the audit, the config copy, the alignment file, linked when it is under ``out_dir``, the
    served pages) and the notes: the alignment file's coverage and caveats (coverage_sections()), then
    ``sections``."""
    try:
        file = f'<a href="{alignment.resolve().relative_to(out_dir.resolve()).as_posix()}">{alignment.name}</a>'
    except ValueError:
        file = str(alignment)
    sections = coverage_sections(alignment) + [section('Measured IMU acceleration', acceleration_description(), [
        'Selected by methods.insole_acc_signal: vqf_world (default), mahony_world, or body. '
        'World-frame methods rotate raw measured acceleration before the dataset component filter and norm; '
        'body filters the recorded components before the norm. Gravity is retained. '
        'The same selection covers insoles, Physilog, Xsens DorsalFoot and Delsys raw acceleration. '
        'Already-world and position-derived vectors retain their frames; angular speed uses body components. The released-curves view keeps the original sensor magnitudes.'
    ])] + list(sections)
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
    return ('The whole segment and each candidate side nominate integer lags by multichannel NCC on real '
            'pairs, using independent sensor/reference validity and omitting only filter edges. Reference '
            'queries may cross the numeric sensor-side boundary; endpoint copies are never scored. '
            'For each cut, the whole nomination and split nomination freeze their common sensor samples. '
            f'Each side needs at least {P.CP_MIN_COMMON_S:g} s of real pairs and common samples, and '
            f'{P.CP_LOCAL_SUPPORT_FRACTION:.0%} of that duration as real pairs in the window adjacent to '
            'the cut, so a sampling gap does not place it. '
            'The constant-lag null is refitted by minimum SSE among lags covering that entire common set. '
            f'The split-gain curve is median-filtered with a centre-anchored window of '
            f'{P.CP_MEDIAN_WINDOW_S:g} s; the chosen cut is the midpoint of its first plateau of exactly '
            'equal filtered maxima, and the unfiltered gain at that cut is tested. '
            f'A split needs at least {P.CP_MIN_GAIN:.0%} common-sample SSE reduction, a shift jump of '
            f'{P.CP_MIN_SHIFT_MS:g} ms, sides spanning {P.CP_MIN_SPLIT_S:g} s and common-sample side NCC '
            f'at least {P.CP_MIN_SIDE_NCC:g}; lag search is ±{P.CP_MAX_SHIFT_S:g} s around the inherited lag. '
            'Different cuts may have different common samples. Final segment lags are refitted by '
            'real-pair NCC. Fine correction freezes support in each box; reports use independent common-sample support; post-fit merge/misfit selection intersects the candidates\' original decision masks.')



def merge_text(what='A breakpoint'):
    """The drift merge, identifiability gate and misfit check of the remaining breakpoints."""
    from .fitting import SELECTION_POLICY
    return (f'{what} whose step is below {P.MERGE_MAX_STEP_MS:g} ms and without which the corrected NCC drops by at '
            f'most {P.MERGE_MAX_NCC_LOSS:g} is merged: a steady drift alone can pass the split tests, which give each '
            f'side a constant shift. A boundary next to an inactive segment, a weak-motion segment, or a segment '
            'whose active rate plateau reaches its search-grid end is dropped unconditionally; a higher corrected '
            'NCC cannot make an unidentified fit evidence of a timing change. '
            f'The breakpoints left are kept only if they remove at least '
            f'{P.MIN_MISFIT_REMOVED:.0%} of the misfit 1 - NCC of the pair as one segment. '
            'A perfect one-segment fit has no misfit to remove and keeps no breakpoints. ' + SELECTION_POLICY)


def breaks_section(sensor='sensor', unit='frame', tests=None):
    """Break, Step. ``sensor``: what loses time at a negative step; ``unit``: what the residual is per;
    ``tests``: the details on how breakpoints are found (default: the split tests and the merge)."""
    return section('Break, Step', 'number of breakpoints (NCC lag proposals with common-sample SSE split checks) and the '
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
            f'and {reference} have the same waveform. Derivatives and activity windows stay within valid '
            'reference runs; invalid frames and isolated samples contribute no weight or activity.',
            'Segment midpoint: '
            f'{m("<i>c<sub>j</sub></i> = (<i>a<sub>j</sub></i> + <i>b<sub>j</sub></i> − 1) / (2<i>f</i><sub>s</sub>)")}, '
            'halfway between the segment’s first and last sample times; the offset there is '
            f'{m("<i>d<sub>j</sub></i> + 10<sup>−3</sup><i>ρ<sub>j</sub></i>(<i>c<sub>j</sub></i> − <i>t<sub>j</sub></i>)")} '
            '(ms). This is the same fitted line at another anchor: the rate, breakpoint steps, correction, '
            'alignment file and search page stay the same.',
            f'The search takes the {coarse} first, then the {fine} over the smallest box around the coarse points '
            f'within {max(P.RATE_PLATEAU_TOL, P.ELLIPSE_FIT_DROP):g} of the segment’s best, a coarse step '
            f'beyond it. Coarse cells require at least {P.CP_MIN_COMMON_S:g} s of real pairs. Fine cells require '
            'the same minimum sample count and use one fixed sensor '
            'sample set valid throughout the box; the entire query interval must remain in one reference '
            'valid run. Offset/rate search and peak margin directly evaluate native-grid cubic polynomials '
            'without dense-grid linear interpolation. Original finite/quality masks define the native knots; '
            'recording-edge and query guards leave coefficients unchanged. Pair reports query the same native '
            'reference using frozen channel normalization and independent reporting support. '
            'Cubic interpolation never crosses gaps. Widening reselects samples and '
            'recomputes the whole box. Final parameters, plateaus and ellipse use this same support. '
            'Estimation excludes filter edges only. Display layers show deviations from their own maxima; '
            'coarse and fine absolute NCC are not interchangeable. '
            + (f'When the selected rate plateau has fewer than {P.RATE_REFINEMENT["min_points"]} contiguous '
               f'grid points, rate steps are halved locally until enough points are present or another halving '
               f'would fall below {P.RATE_REFINEMENT["min_step_ppm"]:g} ppm. All near-top rate basins plus '
               'one previous row on either side are retained; only new midpoint rows are scored on the '
               'original frozen samples. Earlier levels remain in the plot. rate_search records the final '
               'step and support box; rate grid unresolved flags a plateau still undersampled at the limit '
               'and its ellipse is withheld. The step floor may prevent the first halving; enabled=false '
               'explicitly disables adaptation. Resolved denotes sampling density; a global range edge is '
               'flagged independently. '
               if P.RATE_REFINEMENT['enabled'] else 'Adaptive rate refinement is disabled. ')
            + 'If new midpoint NCC is undefined, the last finite grid is retained on the same samples. '
            'If sub-grid evaluation is undefined, its best evaluated rate/offset grid point is used. '
            'A partially undefined initial common grid keeps its best finite cell. '
            'rate refinement undefined and rate_search.failures record these fallbacks; their ellipse is '
            'withheld, while the valid correction remains active. '
            + 'Separate near-optimal basins are retained; '
            'their plateau spans describe the selected peak locally and no single ellipse is reported.',
            'Where one local quadratic describes the peak, its ellipse is fitted within '
            f'{max(P.ELLIPSE_FIT_DROP, P.RATE_PLATEAU_TOL):g} of the maximum, using that same region for connectivity: the area of its contour {P.RATE_PLATEAU_TOL:g} below its top '
            '(ms x ppm, how large the peak is) and its tilt are in the alignment file and on the search page, with '
            f'the selected peak’s local plateau spans (rates and offsets within {P.RATE_PLATEAU_TOL:g} of the best, min and max). '
            'No ellipse is reported for disconnected regions, fewer than 10 near-top cells, or a quadratic without '
            'a valid peak. Inactive segments have no completed fine search and no ellipse.',
            '* after an offset: an inactive segment with uncomputable normalization, insufficient common '
            f'samples or undefined NCC; it has no fitted local rate and {inactive}. fit_status records the reason. '
            f'Physical motion below correction.motion_thresholds for fewer than {P.MIN_ACTIVE_S:g} s is weak '
            'evidence, recorded as weak motion; finite segments remain applied, but adjacent breakpoints are not retained.'])


def reporting_window():
    return (f'identical common samples, with empirical native-recording edges {P.REPORT_EDGE_S:g} s '
            'and original missing observations excluded; internal gaps are not extended. No search-radius crop. '
            'Support counts, duration and coverage are in tooltips, take notes and alignment metadata. '
            'Quality flags use the selected model\'s own decision scores; after the identifiability veto, '
            'merge/misfit compares candidates on their intersected decision support')


def ncc_section(over, details=(), before='as released'):
    """Both gain views describe the same paired-support report."""
    return section('NCC before / after / gain',
        m('ΔNCC = NCC<sub>after</sub> − NCC<sub>before</sub>') + '; toggle relative gain (%)',
        [f'Zero-lag NCC {before} and corrected, {over}.',
         'Relative gain = (after − before) / |before|; undefined for a zero baseline. '
         'ΔNCC is the default. Switching changes sorting and histograms too.', *details])


def ncc_delta_section(max_gap_s):
    """The shared diagnostic gap policy; independent of reported alignment metrics."""
    return section('NCC delta', 'windowed timing diagnostic', [
        f'Internal missing runs up to {max_gap_s * 1000:g} ms may be interpolated for this diagnostic only. '
        'Original sensor and reference validity is retained, including values filled earlier for processing. '
        'Larger gaps and missing recording ends remain unsupported; filtering does not cross them. '
        'Windows touching unsupported samples have undefined delta and their lines break. '
        'Gray shading marks the union of unavailable window-centre intervals across the plotted comparisons; '
        'other valid lines remain. Fitting, reported NCC/RMS, validation scores and reconstruction are unchanged.'])


def margin_section():
    """NCC margin (fitting.peak_margin())."""
    return section('NCC margin',
                   m('<i>r</i>(<i>L</i>*) − max<sub>|<i>L</i> − <i>L</i>*| ≥ '
                     f'{P.MARGIN_EXCLUDE_MS:g} ms</sub> <i>r</i>(<i>L</i>)') + ', smallest over the segments', [
        f"{m('<i>r</i>(<i>L</i>)')}: NCC of the corrected pair at whole-frame lag <i>L</i>, "
        f"{m('|<i>L</i>| ≤ ' + f'{P.MARGIN_RANGE_S:g} s')}; <i>L</i>* is the peak’s lag.",
        'All lags use one fixed set of finite sensor samples per segment; each sample’s entire lag-query '
        'interval must stay within one valid reference run. Cubic interpolation never crosses gaps. '
        'Undefined when no segment has enough common samples or a defined peak and competing NCC.',
        'Small = another lag, e.g. a gait cycle off, fits almost as well.'])


def rms_section(detail):
    """RMS before / after / drop; ``detail``: what is RMSed, over which frames."""
    return section('RMS before / after / ↓',
                   m('RMS ↓ = 1 − RMS<sub>after</sub> / RMS<sub>before</sub>') +
                   ' in %; toggle absolute reduction', [detail,
        'Absolute reduction = RMS before − RMS after, in the same units as the residual RMS. '
        'Relative reduction = 1 − RMS after / RMS before; undefined for a zero baseline. '
        'Percentage is the default. The RMS toggle changes sorting and histograms independently '
        'of the NCC gain and offset anchor controls. Negative reduction means the residual increased.'])
