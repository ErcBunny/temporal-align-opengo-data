"""WHIP index, coverage and self-contained alignment release."""

import numpy as np

from audit_core import alignfile, figures, indexnotes, indexpage, sigproc, reporting
from . import settings as S
from .settings import NEWTON_DESCRIPTIONS

ALIGNMENT_FILE = 'whip_alignment.json'
REFERENCE = ('Three-point frame with origin ToeBase: x = unit(ToeBase - Foot), '
             'y = unit((Leg - Foot) cross x), z = x cross y; R has columns x,y,z. '
             'P = ToeBase + R @ omc.foot_offset_m, default (-0.035,0,-0.035) m. '
             'World coordinates are metres, Y up. Acceleration is |d²P/dt² + (0,g,0)|; '
             'angular speed comes from successive three-point frames, not released joint rotations. '
             'Both derivatives use the published 30 Hz motion grid.')
ALIGNMENT_MODEL = {
    **alignfile.model('published motion'), 'flags': alignfile.FLAGS,
    'time': 't = frame / fps, fps = 30, common published frame zero. Before means the released '
            'placement after the authors’ preprocessing, not native sensor timestamps. '
            'Corrections estimate residual timing on this published grid only.',
    'reference': REFERENCE,
    'metrics': 'NCC/RMS before and after use identical measured published insole frames, with empirical '
               'recording-edge protection and no additional internal-gap widening or search-radius crop. '
               'ncc_channels records acceleration and angular speed separately. '
               'Each foot has its own correction; no force or other sensor enters fitting. '
               'newton_ncc compares the force sum, after each foot follows its own IMU map, with '
               'Hips g+a_y on identical valid published motion frames; newton_support_frames records '
               'that common frame count. Hips is a CoM proxy. display_force_scale is a nominal '
               'mean-reference/mean-force plot scale, not measured body mass or a fitted force calibration.',
    'missing': 'Nonfinite sensor IMU rows do not score. Nonfinite, zero or degenerate Leg/Foot/ToeBase '
               'poses and omc.dropout_margin_s around them are excluded from reference support. '
               'Interpolated positions and orientations are processing inputs only; missing support '
               'is restored before fitting. Reference endpoints outside measured support remain missing.',
    'newton': 'Held-out waveform validation only: g+a_y of Hips (joint 0) on published 30 Hz motion '
              'frames, derived with the configured OMC filters; nonfinite/all-zero Hips and '
              'omc.dropout_margin_s around missing poses stay unsupported. Each foot force is '
              'low-passed on its own grid at signals.ncc_lowpass_hz before applying that foot map. '
              'Reporting retains finite source observations and empirical recording-end protection, '
              'without extra internal-gap widening. Force and Hips never select an IMU correction. '
              'Hips is not full-body CoM, and insoles omit forces through hands, seats or other contacts; '
              'this is not an absolute Newton-law or timing-accuracy certification.',
}


def index_notes(n, out_dir, alignment):
    offset = ', '.join(f'{v * 1000:g}' for v in S.FOOT_OFFSET_M)
    sections = [
        indexnotes.section('Column groups', ' / '.join(indexpage.group_heading(f) for f in sigproc.FEET)
                           + ' · Newton (Hips joint), validation', [
            indexpage.foot_channels_html('three-point foot'),
            f'Origin ToeBase; x along Foot → ToeBase, z in the Leg/Foot/ToeBase plane toward the knee, '
            f'y completes a right-handed frame. P = ToeBase + R · ({offset}) mm. '
            f'Reference derivatives: {S.OMC_LP_HZ:g} Hz low-pass.',
            'All published action archives, including held-out actors/actions; each archive is one take. '
            'Both insoles and motion are already on the released 30 Hz grid. Before means that released placement.',
            'Pressure, force and CoP follow the timing correction of their own foot. '
            'Phone, watch and headset are outside this audit.',
            'Newton: each foot force is low-passed, moved by its own IMU correction, then summed '
            'and compared with Hips g+a_y on identical valid published motion frames. '
            'Force and Hips never enter fitting. The Hips joint is a CoM proxy, not a full-body model. '
            'A single nominal mean ratio scales force for display; no measured body mass is used. '
            'Hands, seats and other external contacts are not measured by the insoles.',
            f'Missing/degenerate three-point poses exclude {S.DROPOUT_MARGIN_S:g} s around the missing frames. '
            'Sensor processing fills never become observations.']),
        indexnotes.breaks_section(),
        indexnotes.offset_rate_section('published motion', steps=(
            figures.coarse_steps_text(sites='no additional IMU sites'),
            figures.fine_steps_text(sites='no additional IMU sites'))),
        indexnotes.ncc_section(indexnotes.reporting_window(),
                               ['Missing sensor values and unsupported reference queries do not score.']),
        indexnotes.ncc_delta_section(S.NCC_MAX_GAP_S), indexnotes.margin_section(),
        indexnotes.rms_section('RMS of ' + indexpage.fitted_difference_html('three-point foot') + '.'),
    ]
    return indexnotes.notes_html('WHIP alignment audit', n, out_dir, alignment, sections)


def write_index(out_dir, results, alignment):
    table = [(indexpage.index_cells(name, trial, summary), None)
             for _, name, trial, summary in sorted(results, key=lambda r: r[1])]
    indexpage.write_index(out_dir, 'WHIP alignment audit', index_notes(len(results), out_dir, alignment),
                          indexpage.index_columns(), table)


def write_alignment(path, results, config):
    takes = {name: dict(trial=trial, file=s['file'], fps=s['fps'], n_frames=s['n_frames'],
                newton_ncc={r: alignfile.ncc(v) for r, v in s['Newton'].items()},
                newton_support_frames=s['newton_support_frames'],
                display_force_scale=s['display_force_scale'],
                pairs={f: dict(alignfile.pair_json(s[f], s['fps']), fps=s['fps'], flags=alignfile.pair_flags(s[f]))
                       for f in sigproc.FEET}) for _, name, trial, s in sorted(results, key=lambda r: r[1])}
    alignfile.add_reporting(takes, results)
    pairs = [(name + ' ' + foot, value) for name, take in takes.items() for foot, value in take['pairs'].items()]
    caveats = alignfile.flag_caveats([(name, p['flags']) for name, p in pairs]) + alignfile.segment_caveats(pairs)
    caveats += [alignfile.caveat('Published grid and approximate IMU position', list(takes),
        'The release has already resampled and aligned modalities at 30 Hz. The three-point reference '
        'uses a fixed assumed sensor offset; it is not a measured spatial calibration. '
        'Sub-frame fits and plateaus do not recover native observations or establish timing accuracy.',
        'Inspect both channel NCCs, the take curves, search peaks and quality flags before using a correction.')]
    caveats += [alignfile.caveat('Hips Newton proxy and external contacts', list(takes),
        'Hips is a pelvis proxy rather than whole-body CoM; no measured body mass is used. '
        'Forces through hands, seats or other contacts bypass the insoles. '
        'The force sum is held out from fitting and display-scaled by one nominal mean ratio.',
        'Use the paired Newton NCC and curves as supporting waveform evidence only; '
        'do not interpret them as absolute force validation or proof of timing accuracy.')]
    alignfile.write(path, config,
        alignfile.source('Boscolo Camiletto et al. 2026, Towards Real-World Wearable Motion Reconstruction, ECCV.',
            'WHIP dataset: https://doi.org/10.17617/3.ZGVC7M.',
            'DATA_DIR is the published data/ root: <sequence>/actions/<action>.tar.',
            'https://github.com/abcamiletto/whip; author code is not required for reconstruction.'),
        [alignfile.stream('body_tracking/joints_3D.npz', 'reference', 'Published 30 Hz motion, world metres, Y up.'),
         *[alignfile.stream(f'insoles/readings.npz/{side}', 'corrected',
            'All sampled fields follow this foot’s acc + angular-speed map; exported units and coordinates retained.')
           for side in ('left', 'right')],
         alignfile.stream('Force sum against published Hips g+a_y', 'checked',
                          'Held-out waveform validation on common 30 Hz motion frames; Hips is a CoM '
                          'proxy, without measured body mass or forces through other contacts.'),
         alignfile.stream('imu/phone_left, phone_right, watch_left, watch_right; vr/poses', 'not corrected',
                          'Outside this per-foot audit; no timing validation is claimed.')], caveats,
        description='WHIP per-foot acc + angular-speed NCC alignment against three-point motion references, '
                    'with held-out Hips Newton validation.',
        model=ALIGNMENT_MODEL, newton_references=NEWTON_DESCRIPTIONS,
        streams={f: dict(applies_to=[side], note='All per-foot sampled NPZ fields.')
                                      for f, side in zip(sigproc.FEET, ('left', 'right'))}, takes=takes)


def print_summary(results):
    print(f'WHIP: {len(results)} action takes', flush=True)
    for foot in sigproc.FEET:
        ncc = np.array([r[3][foot]['ncc'] for r in results])
        print(f'{figures.PAIR_LABELS[foot]}: ' + reporting.cohort_text(ncc))
    ncc = np.array([r[3]['Newton']['hips'] for r in results])
    print('Newton (Hips joint): ' + reporting.cohort_text(ncc))
