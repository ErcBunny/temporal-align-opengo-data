"""The outputs over all PRISM takes: the index (notes and table), the alignment file and the summary printed at the
end."""

import numpy as np

from audit_core import alignfile, figures, fitting, indexnotes, indexpage, sigproc

from . import settings as S
from .settings import NEWTON_DESCRIPTIONS, missing_com_note


def index_notes(n_takes, out_dir, alignment):
    """The notes above the index table (indexnotes), from the settings of this run. ``alignment``: the
    alignment file."""
    m = indexnotes.m
    sensor = 'smoothed like OMC' if S.MATCH_OMC else 'as released'
    newton = ' / '.join(indexpage.newton_heading(r) for r in S.NEWTON_REFS)
    refs = '; '.join(f'<i>{figures.NEWTON_LABELS[r]}</i>: {NEWTON_DESCRIPTIONS[r]}' for r in S.NEWTON_REFS)
    if missing_com_note():
        refs += f' ({missing_com_note()})'
    feet = ' / '.join(indexpage.group_heading(f) for f in sigproc.FEET)
    sites = ' / '.join(indexpage.group_heading(s) for s in S.XSENS_SITES)
    acc = f"insole IMU {m('|<i>a</i>|·<i>g</i>')} vs OMC/SMPL foot {m('|<i>a</i> + <i>g</i><i>ẑ</i>|')}"
    sections = [
        indexnotes.section('Column groups', f'{feet} · {newton} (validation) · {sites}', [
            f'<b>{feet}</b>: {acc}, per foot.{indexpage.foot_channels_html("OMC")}',
            f"<b>{newton}</b>: Newton’s second law at the centre of mass, "
            f"{m('<i>F</i><sub>L</sub> + <i>F</i><sub>R</sub>')} (N/kg) vs {m('<i>g</i> + <i>a<sub>z</sub></i>')} "
            f'of each OMC reference, {refs}. Both sides get a {S.NCC_LP_HZ:g} Hz zero-phase low-pass. Each '
            'foot’s correction is applied to its force and nothing is fitted, so the change is an independent '
            'check of the foot corrections.',
            f'<b>{sites}</b>: Xsens acc vs OMC/SMPL acc at the same site, x / y / z.']),
        indexnotes.breaks_section(),
        indexnotes.offset_rate_section('OMC'),
        indexnotes.ncc_section(f'over the take without {S.CP_MAX_SHIFT_S + S.EDGE_S:g} s at either end',
                               [f'The sensor side {sensor}; Xsens NCC is multichannel over x / y / z.']),
        indexnotes.ncc_delta_section(S.NCC_MAX_GAP_S),
        indexnotes.margin_section(),
        indexnotes.rms_section(f'RMS of {indexpage.fitted_difference_html("OMC")} in m/s², insole {sensor}, over '
                               'the same frames as the NCC.'),
    ]
    return indexnotes.notes_html('PRISM alignment audit', n_takes, out_dir, alignment, sections)


def write_index(out_dir, results, alignment):
    """<out-dir>/index.html: the notes and per take a group of rows, one per segment (indexpage.index_cells())."""
    table = [(indexpage.index_cells(name, trial, summary), None)
             for _, name, trial, summary in sorted(results, key=lambda r: r[1])]
    indexpage.write_index(out_dir, 'PRISM alignment audit', index_notes(len(results), out_dir, alignment),
                          indexpage.index_columns(), table)


ALIGNMENT_FILE = 'prism_alignment.json'

ALIGNMENT_MODEL = {
    'time': 't = frame / fps in s, frame 0 = the first sample of the take as released; the same for the '
            'sensor stream and the OMC reference, which share their frame index as released.',
    **alignfile.model('OMC'),
    'flags': alignfile.FLAGS,
    'metrics': 'ncc: zero-lag NCC of the pair as released / corrected; ncc_peak_margin: the NCC peak over the best '
               'NCC at least correction.margin_exclude_ms away (small: another lag fits almost as well); rms: the '
               'residual RMS as released / corrected (m/s^2); newton_ncc: per Newton reference '
               '(newton_references), the NCC of the insole force sum vs g + a_z, as released / corrected (each '
               "foot's correction applied to its force).",
}
# The data the correction of each pair applies to, as paths in the PRISM take pickles.
ALIGNMENT_STREAMS = {
    'L_Foot': dict(applies_to=['imu/L_Foot', 'insole/L_Foot/force', 'insole/L_Foot/forces', 'insole/L_Foot/CoP',
                               'insole/L_Foot/contacts'],
                   note='the insole IMU and the pressure insole of the left foot, one device and clock (the force '
                        'improves with the IMU correction, see newton_ncc). Not insole/L_Foot/force_world, '
                        'CoP_world or insole/combined: they combine the insole with the OMC foot pose (or both '
                        'feet), half on either clock.'),
    'R_Foot': dict(applies_to=['imu/R_Foot', 'insole/R_Foot/force', 'insole/R_Foot/forces', 'insole/R_Foot/CoP',
                               'insole/R_Foot/contacts'],
                   note='as L_Foot, for the right foot.'),
    'Pelvis': dict(applies_to=['imu/Pelvis'],
                   note='the Xsens Pelvis sensor; the other Xsens sensors share its system but were not checked.'),
    'L_Knee': dict(applies_to=['imu/L_Knee'], note='the Xsens L_Knee sensor.'),
    'R_Knee': dict(applies_to=['imu/R_Knee'], note='the Xsens R_Knee sensor.'),
}


def sources():
    """The original PRISM data and the authors' code (alignfile.source())."""
    return alignfile.source(
        'PRISM, released with GRIP: Hori et al. 2026, Ground Reaction Inertial Poser: Physics-based Human Motion '
        'Capture from Sparse IMUs and Insole Pressure Sensors, CVPR 2026 (supplementary section 7); '
        'https://github.com/RyosukeHori/PRISM.',
        'by request: the Google form linked from https://github.com/RyosukeHori/PRISM (no DOI). The download is the '
        'per-take pickles (6 subjects, 150 takes).',
        'the folder holding <subj>/<take>.pkl (e.g. subj001/take002.pkl): pass it as DATA_DIR.',
        "github.com/RyosukeHori/PRISM (data description, data_viewer.py) and github.com/RyosukeHori/GRIP (the "
        'downstream method, which uses the Xsens pelvis sensor only). Not needed to rebuild: the pickles load with '
        "Python's pickle and NumPy.")


def coverage():
    """Every stream of a PRISM take and what the audit did with it (alignfile.stream())."""
    s = alignfile.stream
    sites = [p for p in fitting.pairs() if p not in sigproc.FEET]
    unchecked = [p for p in ('Pelvis', 'L_Knee', 'R_Knee') if p not in sites]
    return ([s('OMC: smpl_params, imu_gt', 'reference',
               'OptiTrack motion capture (as the SMPL fit): the time base, t = frame / fps.')]
            + [s(f'{foot}: imu/{foot}, insole/{foot}/force, forces, CoP, contacts', 'corrected',
                 'the Moticon insole and its built-in IMU, one device and one clock per foot: fitted on the IMU '
                 'against the OMC foot; the pressures and force move with it.') for foot in sigproc.FEET]
            + [s(f'imu/{p}', 'corrected', 'Xsens MTw: fitted on its acc against the OMC at its body point.')
               for p in sites]
            + ([s(', '.join(f'imu/{p}' for p in unchecked), 'not corrected',
                  'Xsens MTw, not audited: the audit checks the Xsens system on ' + ', '.join(sites) + ' only. These '
                  "sensors are presumably on the same Xsens system, so that correction is the best estimate for "
                  'them, but it is not verified; as released they carry the authors\' alignment (below).')]
               if unchecked else [])
            + [s('imu/L_Wrist, imu/R_Wrist (Apple Watch), imu/Head and slam (Meta Aria)', 'not corrected',
                 "not audited, as released: the authors aligned each device to the SMPL by the three jumps at the "
                 'start of each take, an offset only (no clock rate). Some Apple Watch frames are synthesized from '
                 'the SMPL (info.data_info.synth_imu_frames).'),
               s('insole/<foot>/force_world, CoP_world, insole/combined', 'not corrected',
                 "derived by the authors from the insole and the OMC foot pose (or both feet): half on either clock, "
                 'so no single correction applies. Rebuild them from the corrected insole and the OMC pose if '
                 'needed.')])


def caveats(takes):
    """The caveats of the alignment file (alignfile.caveat()) from its ``takes``."""
    pairs = [(f'{name} {p}', v) for name, t in takes.items() for p, v in t['pairs'].items()]
    return alignfile.flag_caveats([(label, v['flags']) for label, v in pairs]) + alignfile.segment_caveats(pairs)


def write_alignment(path, results, config):
    """``path``: the alignment file (alignfile): the correction model (ALIGNMENT_MODEL), the data each pair's
    correction applies to, the Newton references, the settings of the run (``config``) and per take and pair
    its correction and metrics (alignfile.pair_json()), and per take the Newton NCC per reference."""
    takes = {name: dict(trial=trial, fps=float(summary['fps']), n_frames=int(summary['n_frames']),
                        pairs={p: dict(alignfile.pair_json(summary[p], summary['fps']),
                                       flags=alignfile.pair_flags(summary[p])) for p in fitting.pairs()},
                        newton_ncc={ref: alignfile.ncc(summary['Newton'][ref]) for ref in S.NEWTON_REFS})
             for _, name, trial, summary in sorted(results, key=lambda r: r[1])}
    alignfile.write(path, config, sources(), coverage(), caveats(takes),
                    description='PRISM time alignment of the insoles and Xsens sensors to the OMC reference, per take: '
                                'all it takes to build the aligned data (see model).',
                    model=ALIGNMENT_MODEL, streams={p: ALIGNMENT_STREAMS[p] for p in fitting.pairs()},
                    newton_references={ref: NEWTON_DESCRIPTIONS[ref] for ref in S.NEWTON_REFS}, takes=takes)


def print_summary(results):
    """The takes with breakpoints, per pair; the OMC frame rate check; per Newton reference the median NCC as
    released / corrected; per pair, over the takes without breakpoints, the median rate and the median and
    90th percentile of its plateau width."""
    flagged = sorted((r for r in results if any(r[3][name]['breakpoints'] for name in fitting.pairs())),
                     key=lambda r: r[1])
    print('\n' + '=' * 100)
    print(f'Breakpoints in {len(flagged)}/{len(results)} takes '
          + ', '.join(f'({figures.PAIR_LABELS[name]}: {sum(bool(r[3][name]["breakpoints"]) for r in results)})'
                      for name in fitting.pairs()))
    for _, name, trial, summary in flagged:
        parts = [f'{figures.PAIR_LABELS[p]} ' + ', '.join(f'{ts:.2f} s {d2 - d1:.0f} ms'
                                                           for ts, d1, d2, _ in summary[p]['breakpoints'])
                 for p in fitting.pairs() if summary[p]['breakpoints']]
        print(f'  {name:16s} {trial:22s} ' + '; '.join(parts))
    fps = [r[3]['fps_check'] for r in results]
    print(f'Frame rate of the OMC derivatives (from imu_gt position / velocity): [{min(fps):.4f}, {max(fps):.4f}] fps')
    for ref in S.NEWTON_REFS:
        ncc = np.array([r[3]['Newton'][ref] for r in results])
        print(f'Newton ({figures.NEWTON_LABELS[ref]}): median NCC {np.median(ncc[:, 0]):.3f} -> '
              f'{np.median(ncc[:, 1]):.3f}, '
              f'lower after correction in {int((ncc[:, 1] < ncc[:, 0]).sum())}/{len(ncc)} takes')
    parts = []
    for name in fitting.pairs():
        one = [r[3][name] for r in results if len(r[3][name]['rates']) == 1 and np.isfinite(r[3][name]['rates'][0])]
        rate, width = [s['rates'][0] for s in one], [s['rate_widths'][0] for s in one]
        if one:
            parts.append(f'{figures.PAIR_LABELS[name]} {np.median(rate):.0f} ppm '
                         f'(plateau width {np.median(width):.0f}, '
                         f'90% {np.percentile(width, 90):.0f}; {len(one)} takes)')
    print('Rates of the takes without breakpoints (medians): ' + ', '.join(parts))
    print('=' * 100)
