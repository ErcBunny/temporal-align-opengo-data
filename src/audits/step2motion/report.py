"""Standard index columns, self-contained alignment release and terminal summary."""

import numpy as np

from audit_core import reporting, alignfile, figures, indexnotes, indexpage, sigproc
from . import settings as S
from .settings import NEWTON_DESCRIPTIONS

ALIGNMENT_FILE = 'step2motion_alignment.json'
ALIGNMENT_MODEL = {
    **alignfile.model('BVH'), 'flags': alignfile.FLAGS,
    'time': 'Sensor t = frame / fps, frame zero at the first exported timestamp. BVH time q = '
            't - delta_s before correction, and q = t - d(t) - delta_s after correction. '
            'delta_s = JSON start_calibration_ISO minus TXT header start time minus first timestamp; '
            'the exact origin is not rounded to a frame. Segment centres and offsets use the sensor t axis.',
    'reference': 'BVH channel-order forward kinematics in metres, Y up. Acceleration reference: '
                 'P = ToeBase + R @ omc.foot_offset_m, default [-0.035,0,-0.035] m; '
                 'x = unit(ToeBase - Foot), y = unit((Leg - Foot) cross x), z = x cross y; '
                 'R has columns x,y,z. Angular speed retains BVH Foot world rotations. Differentiation and angular speed '
                 'are computed on native BVH frames before interpolation to query times. '
                 'Interpolation adds no independent motion observations.',
    'metrics': 'ncc and rms: nominal JSON/header placement and corrected, on measured sensor frames '
               'on identical valid before/after samples, with independent empirical reporting guards. Each state requires '
               'finite reference support at its query times. ncc_channels reports acc and angvel '
               'separately. newton_ncc: force sum vs Hips g+a_y on identical finite native BVH frames '
               'before/after; force does not enter fitting. newton_support_frames is that frame count. '
               'display_force_scale retains nominal mean g+a_y / nominal mean force on the original decision frames; '
               'it is only a plot scale, not measured mass or absolute force validation.',
}


def index_notes(n, out_dir, alignment):
    feet = ' / '.join(indexpage.group_heading(f) for f in sigproc.FEET)
    sections = [
        indexnotes.section('Column groups', feet + ' · Newton (Hips joint), validation', [
            indexpage.foot_channels_html('BVH'),
            f'Foot acceleration reference: ToeBase + R · '
            f'({", ".join(f"{v * 1000:g}" for v in S.FOOT_OFFSET_M)}) mm; '
            'x forward along Foot → ToeBase, y = unit((Leg − Foot) × x), z = x × y; '
            f'native BVH derivatives, {S.OMC_LP_HZ:g} Hz low-pass. Foot world rotations supply |ω|.',
            'Before means nominal placement from the exact JSON/header time difference, not the authors’ '
            'duration-matched training tensors. Native insole timestamps and gaps are retained.',
            'Newton: each foot’s force is low-passed on its own native grid, moved by its IMU correction '
            'and summed on native BVH frames. Compare with Hips g+a_y on identical valid before/after frames; '
            'no force or Hips signal enters the IMU fit. Hips is a centre-of-mass proxy. '
            'No measured mass is available; force normalization is for display only.',
            'Scope: same-name BVH/TXT/JSON recordings under DATA_DIR. The separate Dancing dataset is not included.']),
        indexnotes.breaks_section(),
        indexnotes.offset_rate_section('nominal BVH',
            rate_note='t′ uses the sensor-origin plot axis; BVH frame time is q = t′ − delta_s.',
            steps=(figures.coarse_steps_text(sites='no additional IMU sites'),
                   figures.fine_steps_text(sites='no additional IMU sites'))),
        indexnotes.ncc_section(indexnotes.reporting_window(),
                               ['Missing sensor observations and unsupported reference queries do not score.']),
        indexnotes.ncc_delta_section(S.NCC_MAX_GAP_S),
        indexnotes.margin_section(),
        indexnotes.rms_section('RMS of ' + indexpage.fitted_difference_html('BVH') + ', over the NCC frames.'),
    ]
    return indexnotes.notes_html('STEP2MOTION alignment audit', n, out_dir, alignment, sections)


def write_index(out_dir, results, alignment):
    table = [(indexpage.index_cells(name, trial, summary), None)
             for _, name, trial, summary in sorted(results, key=lambda r: r[1])]
    indexpage.write_index(out_dir, 'STEP2MOTION alignment audit', index_notes(len(results), out_dir, alignment),
                          indexpage.index_columns(), table)


def sources():
    return alignfile.source(
        'Ponton et al. 2026, Step2Motion: Locomotion Reconstruction from Pressure Sensing Insoles, Eurographics.',
        'Registration and approval at https://gvv-assets.mpi-inf.mpg.de/step2motion/.',
        'DATA_DIR contains <recording>/<take>.bvh and same-name .txt and .json files.',
        'https://github.com/JLPM22/Step2Motion; its preprocessing is not needed for reconstruction.')


def coverage():
    return [alignfile.stream('BVH skeleton and synchronization JSON', 'reference',
                            'Native BVH frames define the target clock; JSON defines the nominal calibration origin.'),
            *[alignfile.stream(foot + ': all sampled insole channels', 'corrected',
                'Acceleration and angular-speed magnitudes jointly fit one time map per foot; '
                'pressure, total force and CoP follow their own foot’s IMU map.') for foot in sigproc.FEET],
            alignfile.stream('Force sum against BVH Hips g+a_y', 'checked',
                             'Held-out waveform validation; Hips is a CoM proxy, with no measured mass.'),
            alignfile.stream('Dancing dataset', 'not corrected', 'Separate dataset, outside this audit scope.')]


def write_alignment(path, results, config):
    takes = {}
    for _, name, trial, s in sorted(results, key=lambda r: r[1]):
        takes[name] = dict(trial=trial, **{k: s[k] for k in ('file', 'fps', 'reference_fps', 'n_frames',
            'n_frames_reference', 'time_origin_s', 'delta_s', 'missing_rows', 'newton_support_frames', 'display_force_scale')},
            pairs={f: dict(alignfile.pair_json(s[f], s['fps']), fps=s['fps'], flags=alignfile.pair_flags(s[f]))
                   for f in sigproc.FEET}, newton_ncc={r: alignfile.ncc(v) for r, v in s['Newton'].items()})
    pairs = [(name + ' ' + f, v) for name, t in takes.items() for f, v in t['pairs'].items()]
    caveats = alignfile.flag_caveats([(name, v['flags']) for name, v in pairs]) + alignfile.segment_caveats(pairs)
    caveats += [alignfile.caveat('Skeletal reference and Newton proxy', list(takes),
        'The configured ToeBase-fixed three-point offset approximates the insole location; Hips approximates whole-body CoM. '
        'No spatial IMU calibration, full-body CoM model or measured body mass is used.',
        'Inspect individual channels and Newton waveforms; interpret the check as timing support, not absolute force validation.')]
    alignfile.add_reporting(takes, results)
    alignfile.write(path, config, sources(), coverage(), caveats,
        description='STEP2MOTION per-foot acc + angular-speed timing against native BVH, with held-out Hips Newton validation.',
        model=ALIGNMENT_MODEL, newton_references=NEWTON_DESCRIPTIONS,
        streams={f: dict(applies_to=[side + ' '], note='All sampled columns with this foot prefix; exported units retained.')
                 for f, side in zip(sigproc.FEET, ('left', 'right'))}, takes=takes)


def print_summary(results):
    print(f'STEP2MOTION: {len(results)} recordings', flush=True)
    for foot in sigproc.FEET:
        ncc = np.array([r[3][foot]['ncc'] for r in results])
        print(f'{figures.PAIR_LABELS[foot]}: ' + reporting.cohort_text(ncc))
    ncc = np.array([r[3]['Newton']['hips'] for r in results])
    print('Newton (Hips joint): ' + reporting.cohort_text(ncc))
