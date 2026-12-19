"""Castellaz author-baseline index and portable per-pair alignment release."""

import numpy as np

from audit_core import alignfile, figures, indexnotes, indexpage, reporting, sigproc, fitting
from . import settings as S
from .settings import NEWTON_DESCRIPTIONS
from .results import validation_flags, validation_pairs

ALIGNMENT_FILE = 'castellaz_alignment.json'
ALIGNMENT_MODEL = {
    **alignfile.model('author-synchronized ForceShoe'), 'flags': alignfile.FLAGS,
    'time': 'Before follows the published resample_data.m + synchronize_data.m algorithm, translated to '
        'Python, with Moticon rows placed on the native 100 Hz timestamp grid: 100 Hz ForceShoe reference, '
        'missing timestamp rows reinserted as empty NaN frames (gaps preserved), first/last 10% finddelay, '
        'exact one-based Init:NN+Init-1 crop, then interp1(t+linspace(0,Final,NN),x,t). Left-foot force '
        'determines both insole maps; left-foot accelerometer determines the shared MVN map. '
        'All residual pairs are on this author-synchronized 100 Hz grid: '
        'q=t-offset_ms/1000-rate_ppm*1e-6*(t-centre_s).',
    'reference': 'Author-synchronized MVN model, not optical motion capture. The insole pair uses the '
        'UnderPressure heel-to-toe sole point pHeelFoot + f*(toe-pHeelFoot), toe = jBallFoot + pToe. '
        'The ForceShoe pair uses pHeelCenter + d*unit(pHeelCenter-jAnkle). Both points are the record\'s '
        'own MVNX pos_b offsets; the sole point and the heel extension are assumed sensor locations.',
    'validation': 'Neither force nor CoM selects the residual corrections. The author baseline itself '
        'uses left-foot Moticon/ForceShoe force and left-foot ForceShoe acceleration, so the checks are '
        'relative to that baseline and are not independent of it. Insole and ForceShoe are fitted '
        'independently to MVN. Each Newton check applies its own stream\'s correction to its force; '
        'the insole-vs-ForceShoe check keeps the ForceShoe force at its author-synchronized placement. '
        'Original NaN cells, reinserted missing timestamp frames and extrapolated queries are excluded '
        'from paired reporting. Missing timestamp rows stay empty frames on the native 100 Hz grid: gaps '
        'are preserved and never interpolated into observed data; linear fills support filtering, '
        'orientation and delay search only.',
    'validation_flags': 'Corrected validation NCC below quality.min_ncc, or undefined NCC, is highlighted '
        'per comparison. These are waveform-screening caveats, not IMU timing-quality decisions.',
}


def index_notes(n, out_dir, alignment):
    sections = [indexnotes.section('Column groups',
        'Insole vs MVN · ForceShoe vs MVN · Newton (insole and ForceShoe) · insole vs ForceShoe', [
        indexpage.foot_channels_html('MVN model'),
        f'All {n} available AllTrials continuous recordings, covering TUG, free walking, stairs, slow and fast '
        'treadmill walking. Before is the author synchronization, including its offset and drift; '
        'all preparation, transitions and seated periods remain included.',
        'Insole reference point: UnderPressure heel-to-toe sole point, '
        f'f={S.INSOLE_FOOT_POINT:g}. ForceShoe reference point: pHeelCenter extended by '
        f'{S.FORCESHOE_HEEL_EXTENSION_M:g} m. Both are body-frame points from the record\'s MVNX and are '
        'assumed sensor locations, not measured insole/shoe IMU positions.',
        f'MVN foot references use {S.OMC_LP_HZ:g} Hz derivatives. MVN is an inertial kinematic model, '
        'not optical ground truth.',
        'Insole and ForceShoe each have their own per-foot offset/rate/breakpoint correction to MVN; '
        'the two pairs do not share correction parameters. ForceShoe uses the posterior IMU; the anterior '
        'IMU only contributes to the force sum. The author synchronization still uses ForceShoe as its '
        '100 Hz reference grid.',
        'Dropped timestamp rows counts missing TXT rows reinserted as NaN frames on the native 100 Hz '
        'grid; gaps are preserved, not interpolated, and excluded from paired reporting. Validation '
        'checks highlight corrected NCC below '
        f'{S.QUALITY_MIN_NCC:g}, or undefined NCC; these flags never change an IMU fit.',
        'Newton: each stream\'s force follows its own correction and is compared with author-synchronized '
        'MVN CoM g+a_z. Insole vs ForceShoe keeps the ForceShoe force at its author placement. External '
        'forces through seats, hands or rails are not measured.',
        f'All force checks use {S.NCC_LP_HZ:g} Hz native-source low-pass and identical observed '
        'author-synchronized frames. Pressure, force and CoP follow the correction for their own insole; '
        'ForceShoe columns follow the posterior sensor\'s foot correction.']),
        indexnotes.breaks_section(), indexnotes.offset_rate_section('author-synchronized ForceShoe',
            rate_note='Both states include the author offset and drift; the displayed correction is residual.',
            steps=(figures.coarse_steps_text(sites='no additional IMU sites'),
                   figures.fine_steps_text(sites='no additional IMU sites'))),
        indexnotes.ncc_section(indexnotes.reporting_window(), before='author synchronization'),
        indexnotes.ncc_delta_section(S.NCC_MAX_GAP_S),
        indexnotes.margin_section(), indexnotes.rms_section(
            'RMS of ' + indexpage.fitted_difference_html('MVN model') + '.')]
    return indexnotes.notes_html('Castellaz ADL alignment audit', n, out_dir, alignment, sections)


def _correction(s):
    offsets = indexpage.offset_cells(s)
    rates = [f'{r:.0f}' if np.isfinite(r) else '' for r in s['rates']]
    steps = [''] + [f'{x:.1f}' for x in fitting.breakpoint_steps(s)]
    return [str(len(s['breakpoints'])), steps, offsets, rates]


def write_index(out_dir, results, alignment):
    columns = indexpage.index_columns()
    columns += [(f'{figures.PAIR_LABELS[f]} Acc + Ang Vel',
                 indexpage.CORRECTION_COLUMNS + indexpage.NCC_COLUMNS + indexpage.MARGIN_COLUMNS
                 + indexpage.RMS_COLUMNS) for f in S.FORCESHOE_PAIRS]
    columns += [('ForceShoe Newton (MVN CoM)', indexpage.NCC_COLUMNS)]
    columns += [(f'Insole vs ForceShoe ({figures.PAIR_LABELS[foot]})', indexpage.NCC_COLUMNS)
                for foot in sigproc.FEET]
    columns += [('Observation notes', ['Dropped timestamp rows', 'Validation checks'])]
    table = []
    for _, name, trial, s in sorted(results, key=lambda r: r[1]):
        cells = indexpage.index_cells(name, trial, s)
        for f in S.FORCESHOE_PAIRS:
            p = s[f]
            cells += _correction(p) + indexpage.ncc_cells(*p['ncc'],
                metric=p.get('reporting', {}).get('pair'))
            cells += [f'{p["margin"]:.2f}'] + indexpage.rms_cells(*p['rms'])
        cells += indexpage.ncc_cells(*s['Newton_ForceShoe']['forceshoe'],
            metric=s.get('reporting', {}).get('Newton_ForceShoe'))
        for foot in sigproc.FEET:
            cells += indexpage.ncc_cells(*s['InsoleForceShoe'][foot],
                metric=s.get('reporting', {}).get('InsoleForceShoe.' + foot))
        cells += [indexpage.NumericCell(s['missing_rows'], '.0f'),
                  '; '.join(f'{key}: {flag}' for key, flag in validation_flags(s).items()) or 'none']
        table.append((cells, None))
    indexpage.write_index(out_dir, 'Castellaz ADL alignment audit',
                          index_notes(len(results), out_dir, alignment), columns, table)


def write_alignment(path, results, config):
    takes = {}
    for _, name, trial, s in sorted(results, key=lambda r: r[1]):
        takes[name] = dict(trial=trial, **{k: s[k] for k in (
            'file', 'fps', 'reference_fps', 'n_frames', 'n_frames_reference', 'time_origin_s',
            'missing_rows', 'author_sync', 'n_frames_insole_raw', 'n_frames_mvn_raw', 'n_frames_shoes',
            'forceshoe_serials', 'mass_kg')},
            pairs={key: dict(alignfile.pair_json(s[key], s['fps']), fps=s['fps'],
                             flags=alignfile.pair_flags(s[key])) for key in S.PAIRS},
            newton_ncc={'insole': alignfile.ncc(s['Newton']['com']),
                        'forceshoe': alignfile.ncc(s['Newton_ForceShoe']['forceshoe'])},
            insole_forceshoe_ncc={foot: alignfile.ncc(s['InsoleForceShoe'][foot])
                                  for foot in sigproc.FEET},
            validation_flags=validation_flags(s))
    alignfile.add_reporting(takes, results)
    pairs = [(name + ' ' + key, p) for name, t in takes.items() for key, p in t['pairs'].items()]
    caveats = alignfile.flag_caveats([(n, p['flags']) for n, p in pairs]) + alignfile.segment_caveats(pairs)
    for key in sorted({key for take in takes.values() for key in take['validation_flags']}):
        affected = [name for name, take in takes.items() if key in take['validation_flags']]
        caveats.append(alignfile.caveat(key + ': weak validation waveform agreement', affected,
            f'Corrected validation NCC is undefined or below {S.QUALITY_MIN_NCC:g}. This comparison '
            'depends on the author force-based baseline and may be affected by model error, sensor values '
            'or unmeasured contacts.',
            'Inspect this recording and its before/after force curves. This caveat does not identify a '
            'timing fault and never changes the residual correction or IMU quality flags.'))
    caveats += [alignfile.caveat('Model reference, assumed sensor points and external contacts', list(takes),
        'MVN kinematics and CoM are inertial-model estimates; the insole sole point and ForceShoe heel '
        'extension are assumed sensor locations. Preparatory and seated periods remain included. '
        'Insoles and shoes measure only foot contacts; shoe-local Fz is not world vertical force.',
        'Inspect both IMU channels, author synchronization parameters and validation waveforms. Interpret '
        'force NCC as waveform evidence, not absolute force accuracy or a timing certificate.')]
    alignfile.write(path, config, alignfile.source(
        'Castellaz et al. 2025, Estimating 3D Ground Reaction Forces During Daily Activities: '
        'A Reduced Sensor Setup and Virtual Pivot Point Approach.',
        'Dataset for Multi-Sensor Analysis of Kinetics and Kinematics of Healthy Adults during Activities '
        'of Daily Living (ADL), 4TU.ResearchData: https://doi.org/10.4121/3a5923e1-bf6b-4825-bc43-2a73bb7006cd.',
        'DATA_DIR contains Subject*/raw/{PI,MVN,FS}/dataFiles and metadataSubject.csv. Running the audit '
        'additionally requires published getSubjectData.m beside Data/; standalone reconstruction does not.',
        'Python translation of the distributed resample_data.m and synchronize_data.m defines before, '
        'except that missing Moticon timestamp rows stay NaN frames on the native 100 Hz grid instead of '
        'being compressed in row order; MATLAB is not required.'),
        [alignfile.stream('Author-synchronized ForceShoe clock', 'reference',
                          'Author 100 Hz ForceShoe row grid; the common time base.'),
         *[alignfile.stream(f + ' Moticon sampled columns', 'corrected',
                            'Own insole vs MVN map; all pressure, force and CoP columns follow.') for f in sigproc.FEET],
         *[alignfile.stream(f + ' ForceShoe sampled columns', 'corrected',
                            'Posterior ForceShoe IMU vs MVN map; anterior and posterior columns follow the foot map.')
           for f in sigproc.FEET],
         alignfile.stream('Insole force vs MVN CoM and ForceShoe force vs MVN CoM', 'checked',
                          'Paired checks after author synchronization; the baseline uses left-foot force.'),
         alignfile.stream('Insole force vs ForceShoe force', 'checked',
                          'Cross-check per foot; the ForceShoe force stays at its author placement.'),
         alignfile.stream('Other raw MVN IMU TXT files', 'not corrected',
                          'Outside this insole/ForceShoe audit; MVNX already supplies the reference.')],
        caveats, description='Castellaz ADL: independent per-foot insole/MVN and ForceShoe/MVN timing, '
        'author-baseline Newton and force checks.',
        model=dict(ALIGNMENT_MODEL, reference_points=dict(
            insole=dict(method='UnderPressure heel-to-toe', foot_point=S.INSOLE_FOOT_POINT),
            forceshoe=dict(method='pHeelCenter extension', extension_m=S.FORCESHOE_HEEL_EXTENSION_M))),
        newton_references=NEWTON_DESCRIPTIONS,
        streams={f: dict(applies_to=[side + ' ']) for f, side in zip(sigproc.FEET, ('left', 'right'))},
        takes=takes)


def print_summary(results):
    print(f'Castellaz: {len(results)} continuous recordings', flush=True)
    for key in S.PAIRS:
        print(f'{key}: ' + reporting.cohort_text(np.array([r[3][key]['ncc'] for r in results])))
    print('Newton insole MVN CoM: ' + reporting.cohort_text(
        np.array([r[3]['Newton']['com'] for r in results])))
    print('Newton ForceShoe MVN CoM: ' + reporting.cohort_text(
        np.array([r[3]['Newton_ForceShoe']['forceshoe'] for r in results])))
    for foot in sigproc.FEET:
        print(f'Insole vs ForceShoe {foot}: ' + reporting.cohort_text(
            np.array([r[3]['InsoleForceShoe'][foot] for r in results])))
    for _, name, _, summary in sorted(results, key=lambda r: r[1]):
        flags = validation_flags(summary)
        for comparison, pair in validation_pairs(summary):
            if comparison in flags:
                print(f'Validation check {name} {comparison}: {pair[0]:.3f} -> {pair[1]:.3f}; '
                      f'{flags[comparison]}')
