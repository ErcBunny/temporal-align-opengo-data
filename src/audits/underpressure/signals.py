"""The signals of a UnderPressure take: the sensor and reference series of each pair, the Newton check's references."""

import numpy as np
from scipy.spatial.transform import Rotation

from audit_core import deleva, figures, inertial, sigproc

from . import settings as S
from .settings import FEET, NEWTON_REFS, SIDES
from .data import read_insole, read_mvnx, read_sync


def rotate(q, v):
    """v (3,) in the body frame of the unit quaternions q (n, 4; w, x, y, z) to the global frame, (n, 3)."""
    w, x, y, z = q.T
    return np.column_stack([
        (1 - 2 * (y * y + z * z)) * v[0] + 2 * (x * y - w * z) * v[1] + 2 * (x * z + w * y) * v[2],
        2 * (x * y + w * z) * v[0] + (1 - 2 * (x * x + z * z)) * v[1] + 2 * (y * z - w * x) * v[2],
        2 * (x * z - w * y) * v[0] + 2 * (y * z + w * x) * v[1] + (1 - 2 * (x * x + y * y)) * v[2]])


# de Leva's CM positions are along the segments' longitudinal axes: these landmarks, surface points in front
# of the chest, are taken at their heights on the T8 segment's axis.
ON_AXIS = ('SUPR', 'XYPH')


def landmark(name, side):
    """The Xsens (segment, point) standing for a de Leva landmark ({side}: Right or Left). Approximations:
    the omphalion (navel) by the L4/L3 joint, the mid-gonion by the C1/head joint, the third metacarpale by
    the hand's palm point."""
    return {'VERT': ('Head', 'pTopOfHead'), 'MIDG': ('Head', 'jC1Head'), 'SUPR': ('T8', 'pIJ'),
            'XYPH': ('T8', 'pPX'), 'OMPH': ('L3', 'jL4L3'), 'MIDH': ('Pelvis', 'pHipOrigin'),
            'SJC': (f'{side}UpperArm', f'j{side}Shoulder'), 'EJC': (f'{side}ForeArm', f'j{side}Elbow'),
            'WJC': (f'{side}Hand', f'j{side}Wrist'), 'MET3': (f'{side}Hand', f'p{side}HandPalm'),
            'HJC': (f'{side}UpperLeg', f'j{side}Hip'), 'KJC': (f'{side}LowerLeg', f'j{side}Knee'),
            'AJC': (f'{side}Foot', f'j{side}Ankle'), 'HEEL': (f'{side}Foot', f'p{side}HeelFoot'),
            'TTIP': (f'{side}Toe', f'p{side}Toe')}[name]


def centre_of_mass(mv, sex):
    """The whole-body centre of mass (n, 3) from the Xsens segments by de Leva's segmental method
    (deleva.DE_LEVA): per segment its CM at its de Leva fraction from the origin landmark to the other,
    weighted by its mass fraction for ``sex`` (M or F). Each landmark is its segment's origin plus its
    rotated body offset (for ON_AXIS, the offset's longitudinal component only)."""
    def at(name, side):
        seg, label = landmark(name, side)
        j = mv['segments'].index(seg)
        offset = mv['points'][(seg, label)] * ([0, 0, 1] if name in ON_AXIS else 1)
        return mv['pos'][:, j] + rotate(mv['q'][:, j], offset)

    k = {'F': 2, 'M': 3}[sex]
    total, weight = 0.0, 0.0
    for segment, row in deleva.DE_LEVA.items():
        mass, cm = row[k]
        for side in (('Right', 'Left') if segment in deleva.DE_LEVA_BILATERAL else ('Right',)):
            origin, other = at(row[0], side), at(row[1], side)
            total = total + mass * (origin + cm * (other - origin))
            weight += mass
    return total / weight


def insole_point(points, side):
    """The insole IMU's offset in the {side}Foot segment's body frame: FOOT_POINT of the way from the back of
    the heel (pHeelFoot) to the toe tip (pToe), on the sole. The toe tip is taken with the toes straight
    (the ball joint plus the toe segment's offset: the segment frames coincide in the neutral pose), so the
    point does not move with the toes."""
    heel = points[(f'{side}Foot', f'p{side}HeelFoot')]
    toe = points[(f'{side}Foot', f'j{side}BallFoot')] + points[(f'{side}Toe', f'p{side}Toe')]
    return heel + S.FOOT_POINT * (toe - heel)


def second_derivative(x, fps):
    """The acc of a position series (along axis 0): per differentiation a zero-phase low-pass at
    XSENS_LP_HZ, then a central difference. Unlike the optical references of the PRISM and HUMAPS audits, no
    glitch filter (sigproc.hampel_steps()): inertial mocap loses no markers, and at 240 fps the filter would only
    cut real impacts."""
    for _ in range(2):
        x = np.gradient(sigproc.lowpass(x, fps, S.XSENS_LP_HZ, S.XSENS_LP_ORDER), axis=0) * fps
    return x


def matched(x, fps, diffs=2):
    """The insole side of the difference and the NCCs: low-passed as the Xsens position (the
    XSENS_LP_HZ filtfilt once per differentiation: twice for the acc, once for the gyro) if
    MATCH_REFERENCE, else as read."""
    if S.MATCH_REFERENCE:
        for _ in range(diffs):
            x = sigproc.lowpass(x, fps, S.XSENS_LP_HZ, S.XSENS_LP_ORDER)
    return x


def angular_speed(q, fps):
    """The |angular velocity| (rad/s) of a segment from its orientations q (n, 4; w, x, y, z):
    sigproc.body_angular_velocity() (no glitch filter, as second_derivative()), its components then low-passed like
    one differentiation of the acc (one XSENS_LP_HZ filtfilt)."""
    w = sigproc.body_angular_velocity(Rotation.from_quat(q[:, [1, 2, 3, 0]]), fps, robust=False)
    return np.linalg.norm(sigproc.lowpass(w, fps, S.XSENS_LP_HZ, S.XSENS_LP_ORDER), axis=1)


def official_map(sync, key):
    """The official alignment of one insole (preprocess.parse_sequence): Xsens frame = m0 + (frame - i0) *
    (m1 - m0) / (i1 - i0), the straight line through the sync.csv start and stop of the mocap (m0, m1)
    and of the insole (i0, i1, frames). Returns a function of the frames (any, also outside [i0, i1])."""
    (m0, m1), (i0, i1) = sync['mocap'], sync[key]
    return lambda frames: m0 + (np.asarray(frames, np.float64) - i0) * (m1 - m0) / (i1 - i0)


def at_times(x, t, tau):
    """x (on the times t) interpolated linearly at the times tau; NaN beyond t. For the smooth Xsens
    references only."""
    out = np.interp(tau, t, x)
    out[(tau < t[0]) | (tau > t[-1])] = np.nan
    return out


def newton_heights(mv, sex):
    """Per reference in NEWTON_REFS the height (m, per Xsens frame) whose vertical acc it is: the whole-body
    centre of mass (centre_of_mass()) and the pelvis origin."""
    return {'com': centre_of_mass(mv, sex)[:, 2], 'pelvis': mv['pos'][:, mv['segments'].index('Pelvis'), 2]}


def extract(files, weight, sex):
    """The signals of one take on Xsens time (s, from its frame 0): per foot the insole samples at
    their officially mapped times (official_map() of the frames, extrapolated), the Xsens foot acc on
    its frames and interpolated at the insole times, the insole |gyro| and the Xsens foot's
    |angular velocity| (angular_speed(), on its frames), the force; the Newton check's force sum and
    references on the Xsens frames (``sex``: M or F, for the centre of mass; the low-passed force sum NaN at the
    Xsens frames next to a frame the repaired axis put back); and what the pages and the
    alignment file report on the take. The authors' sync rows (rows of the file) are taken to the frames
    of the repaired axis (read_insole()'s row_of: the same instants, with the time the file misses between
    them kept)."""
    ins, mv, sync_rows = read_insole(files['txt']), read_mvnx(files['mvnx']), read_sync(files['sync'])
    sync = dict(sync_rows, **{key: tuple(int(ins['row_of'][r]) for r in sync_rows[key])
                              for key in ('left_insole', 'right_insole')})
    fi, fx = ins['fps'], mv['fps']
    tx = np.arange(len(mv['pos'])) / fx
    frames = np.arange(len(ins['data']))
    (m0, m1) = sync['mocap']
    displayed = ((lambda x: sigproc.lowpass(x, fi, S.IMU_LOWPASS_HZ, S.IMU_LOWPASS_ORDER)) if S.IMU_LOWPASS_HZ > 0
                 else (lambda x: x))
    sig = dict(t_xsens=tx, window=(m0 / fx, m1 / fx), fps_insole=fi, fps_xsens=fx, sync=sync, sync_rows=sync_rows,
               gaps=ins['gaps'], n_rows=len(ins['row_of']))
    force_lp, force_raw = [], []
    for foot, (side, Side, key) in SIDES.items():
        t = official_map(sync, key)(frames) / fx
        acc = ins[side]['acc']
        seg = mv['segments'].index(f'{Side}Foot')
        point = mv['pos'][:, seg] + rotate(mv['q'][:, seg], insole_point(mv['points'], Side))
        a = second_derivative(point, fx)
        a[:, 2] += S.G
        ref = np.linalg.norm(a, axis=1)
        i0, i1 = sync[key]
        force = ins[side]['force'] / weight
        gyr = np.deg2rad(ins[side]['gyr'])
        sig[foot] = dict(
            t=t, acc=np.linalg.norm(displayed(acc), axis=1) * S.G,
            acc_matched=inertial.insole_acc_magnitude(acc * S.G, gyr, fi, lambda a: matched(a, fi)),
            xsens_acc=ref, ref_at=at_times(ref, tx, t),
            angvel=np.linalg.norm(displayed(gyr), axis=1), angvel_matched=np.linalg.norm(matched(gyr, fi, 1), axis=1),
            xsens_angvel=angular_speed(mv['q'][:, seg], fx),
            force=force, filled=ins[side]['filled'], data=ins['data'], imu_data=ins[side]['imu_data'],
            acc_data=ins[side]['acc_data'], gyr_data=ins[side]['gyr_data'],
            sync_frames=(i0, i1),
            rate_ppm=((m1 - m0) / fx / ((i1 - i0) / fi) - 1) * 1e6)
        on_rows = np.interp(tx, t, ins['data'].astype(float)) > 1 - 1e-9
        force_lp.append(np.where(on_rows, np.interp(tx, t, sigproc.lowpass(force, fi), left=np.nan, right=np.nan),
                                 np.nan))
        force_raw.append(np.interp(tx, t, force, left=np.nan, right=np.nan))
    sig['newton_refs'] = {ref: S.G + second_derivative(h, fx) for ref, h in newton_heights(mv, sex).items()}
    sig['force_sum_lp'] = force_lp[0] + force_lp[1]
    sig['force_sum_raw'] = force_raw[0] + force_raw[1]
    sig['newton_refs_lp'] = {ref: sigproc.lowpass(y, fx) for ref, y in sig['newton_refs'].items()}
    return sig


def newton_frames(sig):
    """The Xsens frames the legacy Newton decision NCCs use: those both insoles reach as officially aligned (the
    sync window and the extrapolated parts), without EDGE_S (the filter edges) at either end; zero lag only,
    so no room for shifts."""
    reached = np.flatnonzero(np.isfinite(sig['force_sum_lp']))
    margin = int(round(S.EDGE_S * sig['fps_xsens']))
    return slice(reached[0] + margin, reached[-1] + 1 - margin)


def newton_nccs(sig, force_sum_lp):
    """Per reference in NEWTON_REFS the NCC of a force sum (on the Xsens frames) against it over
    newton_frames() (where the force sum is defined)."""
    sl = newton_frames(sig)
    fs = force_sum_lp[sl]
    ok = np.isfinite(fs)
    return {ref: sigproc.ncc0(fs[ok], sig['newton_refs_lp'][ref][sl][ok]) for ref in NEWTON_REFS}


def metrics(sig):
    """Per foot the NCC as officially aligned (insole matched() vs Xsens at the insole times) over the rows of
    the file inside the sync window [i0, i1] and outside it (NaN without enough rows) and the fraction of
    frames the parser filled, and per Newton reference the NCC of the force sum as officially aligned
    (newton_nccs()). These are legacy diagnostics; public Newton values come from correction()."""
    out = {}
    nan_ncc = lambda a, b: sigproc.ncc0(a, b) if np.isfinite(b).sum() > 10 else float('nan')
    for foot in FEET:
        s = sig[foot]
        i0, i1 = s['sync_frames']
        inside = np.zeros(len(s['t']), bool)
        inside[i0:i1 + 1] = True
        ok = np.isfinite(s['ref_at']) & s['data']
        out[foot] = dict(ncc_in=nan_ncc(s['acc_matched'][inside & ok], s['ref_at'][inside & ok]),
                         ncc_out=nan_ncc(s['acc_matched'][~inside & ok], s['ref_at'][~inside & ok]),
                         empty_frac=float(s['filled'].mean()))
    out['Newton'] = newton_nccs(sig, sig['force_sum_lp'])
    return out


def ncc_delta_pairs(sig):
    """(label, insole as displayed, insole as used for alignment, reference) of the NCC delta subplot on a
    common grid at the insole frame rate over the time both systems cover (the insole samples interpolated
    there too: only for this windowed diagnostic), keyed by PAIR_COLORS keys, the force sum against the first
    Newton reference (one version: None); and the grid (s)."""
    tx, fi = sig['t_xsens'], sig['fps_insole']
    lo = max(tx[0], *(sig[f]['t'][0] for f in FEET))
    hi = min(tx[-1], *(sig[f]['t'][-1] for f in FEET))
    grid = lo + np.arange(int(np.floor((hi - lo) * fi)) + 1) / fi
    def on_grid(foot, key, t):
        valid = (sigproc.valid_on_grid(sig[foot]['imu_data'], t, grid) if key != 'xsens_{}'
                 else np.ones(len(grid), bool))
        return {c: np.where(valid, np.interp(grid, t, sig[foot][key.format(c)]), np.nan)
                for c in sigproc.FOOT_CHANNEL_NAMES}
    out = {foot: (figures.PAIR_LABELS[foot], *sigproc.foot_channels(on_grid(foot, '{}', sig[foot]['t']),
                                                                    on_grid(foot, '{}_matched', sig[foot]['t']),
                                                                    on_grid(foot, 'xsens_{}', tx))) for foot in FEET}
    force = sum(np.where(sigproc.valid_on_grid(~sig[f]['filled'], sig[f]['t'], grid),
                          np.interp(grid, sig[f]['t'], sig[f]['force']), np.nan) for f in FEET)
    ref = NEWTON_REFS[0]
    out['Force'] = (f'force sum vs {figures.NEWTON_LABELS[ref]}', force, None,
                    np.interp(grid, tx, sig['newton_refs'][ref]))
    return out, grid

def on_frames(tx, tau, y, segs):
    """A sensor series ``y`` whose samples belong at the times ``tau`` (s), interpolated onto the Xsens
    times ``tx`` within each segment only (frames [a, b) of y): NaN where no segment reaches, the later
    segment where two do. For low-passed series only (the forces; unfiltered only for display)."""
    out = np.full(len(tx), np.nan)
    for a, b in segs:
        inside = (tx >= tau[a]) & (tx <= tau[b - 1])
        out[inside] = np.interp(tx[inside], tau[a:b], y[a:b])
    return out
