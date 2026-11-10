"""Native OpenGo timestamps, exact calibration origin and BVH forward kinematics."""

import json
import re
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation


INSOLE_FPS = 100.0
JOINTS = ('Hips', 'LeftLeg', 'LeftFoot', 'LeftToeBase', 'RightLeg', 'RightFoot', 'RightToeBase')


def iter_takes(root, subject=None, take=None):
    """Complete same-name BVH/TXT/JSON triplets; the directory identifies a recording."""
    for path in sorted(root.glob('*/*.bvh')):
        if subject is not None and path.parent.name != subject:
            continue
        if take is not None and path.stem != take:
            continue
        if all(path.with_suffix(ext).is_file() for ext in ('.txt', '.json')):
            yield path.parent.name, path.stem, path


def read_insole(path):
    """All sampled columns on the native 100 Hz timestamp grid; missing rows stay NaN.

    The return value contains the header start time, the original timestamp origin,
    the row-to-frame map, and all per-foot channels in their exported units.
    """
    with open(path, encoding='utf-8') as f:
        start = None
        for line in f:
            if line.startswith('# Start time:'):
                start = datetime.strptime(line.split(': ', 1)[1].strip(), '%d.%m.%Y %H:%M:%S.%f')
            if line.startswith('# time'):
                header = line[2:].rstrip('\r\n').split('\t')
                break
        else:
            raise ValueError('No OpenGo column header')
    if start is None:
        raise ValueError('No OpenGo start time')
    table = pd.read_csv(path, sep='\t', comment='#', header=None, index_col=False)
    table = table.iloc[:, :len(header)]
    table.columns = header
    stamp = table['time'].to_numpy(float)
    if not len(stamp) or not np.isfinite(stamp).all():
        raise ValueError('Empty or non-finite insole time axis')
    frame = np.rint((stamp - stamp[0]) * INSOLE_FPS).astype(int)
    if (np.diff(frame) <= 0).any() or np.max(np.abs((stamp - stamp[0]) - frame / INSOLE_FPS)) > 1e-5:
        raise ValueError('Insole timestamps are not increasing on the 100 Hz grid')
    full = table.set_axis(frame).reindex(np.arange(frame[-1] + 1))
    full['time'] = stamp[0] + np.arange(len(full)) / INSOLE_FPS
    insoles = {}
    for foot, side in (('L_Foot', 'left'), ('R_Foot', 'right')):
        cols = [c for c in header if c.startswith(side + ' ')]
        values = full[cols].to_numpy(float)
        get = lambda names: full[[side + ' ' + name for name in names]].to_numpy(float)
        insoles[foot] = dict(columns=cols, values=values,
                            acc=get([f'acceleration {a}[g]' for a in 'XYZ']),
                            gyr=get([f'angular {a}[dps]' for a in 'XYZ']),
                            force=get(['total force[N]'])[:, 0])
    return dict(start=start, time_origin_s=float(stamp[0]), frame=frame, n_frames=len(full), insoles=insoles)


def read_bvh(path, wanted=JOINTS):
    """BVH channel-order forward kinematics; world positions in metres, Y up.

    Offsets and translations in these files are millimetres. Each channel is a
    local transform in its declared order; rotations are not reconstructed from
    three joint positions. End sites have no channels and are not references.
    """
    with open(path, encoding='utf-8') as f:
        hierarchy = []
        for line in f:
            if line.strip() == 'MOTION':
                break
            hierarchy.append(line)
        else:
            raise ValueError('BVH has no MOTION section')
        n = int(next(f).split(':', 1)[1])
        dt = float(next(f).split(':', 1)[1])
        samples = np.loadtxt(f, ndmin=2)
    tokens = iter(re.findall(r'[{}]|[^\s{}]+', ''.join(hierarchy)))
    if next(tokens) != 'HIERARCHY':
        raise ValueError('Invalid BVH hierarchy')
    nodes, channel_count = [], 0

    def joint(kind, parent):
        nonlocal channel_count
        name = next(tokens)  # joint name, or Site for an End Site
        if next(tokens) != '{' or next(tokens) != 'OFFSET':
            raise ValueError('Invalid BVH joint offset')
        offset = np.array([float(next(tokens)) for _ in range(3)])
        if kind == 'End':
            if next(tokens) != '}':
                raise ValueError('Invalid BVH end site')
            return
        index = len(nodes)
        if next(tokens) != 'CHANNELS':
            raise ValueError('BVH joint has no CHANNELS')
        channels = [next(tokens) for _ in range(int(next(tokens)))]
        nodes.append((name, parent, offset, channels, channel_count))
        channel_count += len(channels)
        for token in tokens:
            if token == '}':
                return
            if token not in ('JOINT', 'End'):
                raise ValueError('Invalid BVH child joint')
            joint(token, index)
        raise ValueError('Unclosed BVH joint')

    if next(tokens) != 'ROOT':
        raise ValueError('BVH has no ROOT')
    joint('ROOT', None)
    if list(tokens) or samples.shape != (n, channel_count) or not np.isfinite(samples).all() or dt <= 0:
        raise ValueError('BVH frame count, channels or frame time is invalid')
    names = [node[0] for node in nodes]
    if len(set(names)) != len(names) or set(wanted) - set(names):
        raise ValueError('Missing or duplicate BVH joints')
    needed = set()
    for name in wanted:
        j = names.index(name)
        while j is not None:
            needed.add(j)
            j = nodes[j][1]
    world, poses = {}, {}
    for j, (name, parent, offset, channels, begin) in enumerate(nodes):
        if j not in needed:
            continue
        pos = np.broadcast_to(offset, (n, 3)).copy()
        rot = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
        for k, channel in enumerate(channels):
            axis = 'XYZ'.index(channel[0])
            values = samples[:, begin + k]
            if channel[1:] == 'position':
                pos += rot[:, :, axis] * values[:, None]
            elif channel[1:] == 'rotation':
                rot = rot @ Rotation.from_euler(channel[0], values[:, None], degrees=True).as_matrix()
            else:
                raise ValueError('Unsupported BVH channel')
        if parent is not None:
            pp, pr = world[parent]
            pos, rot = pp + np.einsum('nij,nj->ni', pr, pos), pr @ rot
        world[j] = pos, rot
        if name in wanted:
            poses[name] = pos / 1000, rot
    return dict(fps=1 / dt, n_frames=n, poses=poses)


def load_take(path):
    """Sensor frame zero is its first timestamp; BVH zero is at delta_s on that axis."""
    ins = read_insole(path.with_suffix('.txt'))
    sync = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
    calibration = datetime.fromisoformat(sync['insoles']['start_calibration_ISO'])
    delta = (calibration - ins['start']).total_seconds() - ins['time_origin_s']
    ref = read_bvh(path)
    if not 0 <= delta < ins['n_frames'] / INSOLE_FPS:
        raise ValueError('Calibration origin lies outside the insole recording')
    return dict(fps=INSOLE_FPS, reference_fps=ref['fps'], poses=ref['poses'], insoles=ins['insoles'],
                delta_s=delta, info=dict(file=f'{path.parent.name}/{path.stem}.txt',
                n_frames=ins['n_frames'], n_frames_reference=ref['n_frames'],
                time_origin_s=ins['time_origin_s'], missing_rows=int(ins['n_frames'] - len(ins['frame']))))
