"""Readers for the release's raw exports and published synchronization metadata."""

import csv
import re
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

FPS = 100.0
# README and getSubjectData.m: right posterior is 01322260, right anterior 01322316
# (metadataFS.csv swaps the right-foot labels; the acc/MVN point match confirms this).
SHOES = {'L_Foot': ('01321169', '01322259'), 'R_Foot': ('01322316', '01322260')}
FORCESHOE_POSTERIOR = {'L_Foot': '01322259', 'R_Foot': '01322260'}
FORCESHOE_ANTERIOR = {'L_Foot': '01321169', 'R_Foot': '01322316'}


def iter_takes(root, subject=None, take=None):
    for path in sorted(root.glob('Subject*/raw/PI/dataFiles/AllTrials.txt')):
        name = path.parents[3].name
        if (subject is None or subject == name) and (take is None or take == 'AllTrials'):
            yield name, 'AllTrials', path


def read_insole(path):
    """All sampled columns on the native 100 Hz timestamp grid; missing rows stay NaN frames."""
    with open(path, encoding='utf-8') as stream:
        header = next(s for s in stream if s.startswith('# time'))[2:].rstrip('\r\n').split('\t')
    table = pd.read_csv(path, sep='\t', comment='#', header=None, index_col=False).iloc[:, :len(header)]
    table.columns = header
    stamp = table['time'].to_numpy(float)
    if not len(stamp) or not np.isfinite(stamp).all():
        raise ValueError('Empty or non-finite Moticon time axis')
    frame = np.rint((stamp - stamp[0]) * FPS).astype(int)
    if (np.diff(frame) <= 0).any() or np.max(
            np.abs(stamp - stamp[0] - frame / FPS)) > 1e-5:
        raise ValueError('Moticon timestamps must increase on a 100 Hz grid')
    full = table.set_axis(frame).reindex(np.arange(frame[-1] + 1))
    feet = {}
    for foot, side in zip(SHOES, ('left', 'right')):
        cols = [c for c in header if c.startswith(side + ' ')]
        get = lambda names: full[[side + ' ' + c for c in names]].to_numpy(float)
        feet[foot] = dict(columns=cols, values=full[cols].to_numpy(float),
            acc=get([f'acceleration {a}[g]' for a in 'XYZ']),
            gyr=get([f'angular {a}[dps]' for a in 'XYZ']), force=get(['total force[N]'])[:, 0])
    return dict(insoles=feet, n_frames=len(full), time_origin_s=float(stamp[0]),
                missing_rows=int(frame[-1]+1-len(table)))


def read_shoes(directory):
    """Unwrap 16-bit packet counters; all four synchronized sensors must agree.

    Fz is the exported shoe-local axial force. Individual sampled columns retain
    their units and coordinates; the author right-force offset applies to the
    summed validation reference only.
    """
    sensors, common = {}, None
    for serial in sum(SHOES.values(), ()):
        table = pd.read_csv(directory / (serial + '.txt'), sep='\t', comment='/', index_col=False)
        counter = table.Counter.to_numpy(np.int64)
        if not len(counter):
            raise ValueError('Empty ForceShoe packet counter')
        step = np.diff(counter) % 65536
        if (step == 0).any() or (step > 32768).any():
            raise ValueError('Invalid ForceShoe packet counter')
        ticks = np.r_[counter[0], counter[0] + np.cumsum(step)]
        if common is not None and not np.array_equal(ticks, common):
            raise ValueError('ForceShoe sensors do not share identical packet counters')
        common = ticks
        frame = ticks - ticks[0]
        cols = [c for c in table if not c.startswith('Unnamed') and c != 'Counter']
        values = np.full((int(frame[-1]) + 1, len(cols)), np.nan)
        values[frame] = table[cols].to_numpy(float)
        get = lambda names: values[:, [cols.index(c) for c in names]]
        sensors[serial] = dict(columns=cols, values=values, gyr=get(['Gyr_' + a for a in 'XYZ']),
                               acc=get(['Acc_' + a for a in 'XYZ']), force=get(['Fz'])[:, 0])
    return dict(sensors=sensors, counter_origin=int(common[0]), n_frames=len(values),
                missing_rows=int(len(values)-len(common)))


def read_mvnx(path):
    """Stream normal MVNX frames, discarding calibration poses and private XML attributes.

    Model positions are metres, Z up; orientations are body-to-world w,x,y,z.
    Nominal frame rate defines the grid (integer XML milliseconds are rounded).
    Segment points (``<points><point><pos_b>``) are collected from the header; the
    foot/toe points are the subject's own body-frame offsets.
    """
    labels, sensors, pos, quat, com, left_free = [], [], [], [], [], []
    points, current_segment = {}, None
    fps = None
    for event, node in ET.iterparse(path, events=('start', 'end')):
        tag = node.tag.rsplit('}', 1)[-1]
        if event == 'start':
            if tag == 'subject':
                fps = float(node.attrib['frameRate'])
            elif tag == 'segment' and 'id' in node.attrib:
                current_segment = node.attrib['label']
                labels.append(current_segment)
            elif tag == 'sensor' and 'label' in node.attrib:
                sensors.append(node.attrib['label'])
            continue
        if tag == 'point':
            label = node.attrib.get('label')
            if current_segment is not None and label:
                text = next((c.text for c in node if c.tag.rsplit('}', 1)[-1] == 'pos_b'), None)
                if text:
                    points[(current_segment, label)] = np.fromstring(text, sep=' ')
            node.clear()
            continue
        if tag == 'segment':
            current_segment = None
            node.clear()
            continue
        if tag != 'frame':
            continue
        if node.attrib.get('type') == 'normal':
            if len(sensors) != 8 or sensors[7] != 'LeftFoot' or sensors.count('LeftFoot') != 1:
                raise ValueError('Author synchronization requires MVNX sensor 8 to be uniquely labelled LeftFoot')
            if int(node.attrib['index']) != len(com):
                raise ValueError('MVNX normal frame indices must start at zero and be consecutive')
            fields = {c.tag.rsplit('}', 1)[-1]: c.text for c in node}
            ix = [labels.index(s) for s in ('LeftFoot', 'RightFoot')]
            pos.append(np.fromstring(fields['position'], sep=' ').reshape(-1, 3)[ix])
            quat.append(np.fromstring(fields['orientation'], sep=' ').reshape(-1, 4)[ix])
            values = np.fromstring(fields['centerOfMass'], sep=' ')
            if len(values) != 9:
                raise ValueError('MVNX must release CoM position, velocity and acceleration')
            com.append(values)
            free = np.fromstring(fields['sensorFreeAcceleration'], sep=' ').reshape(-1, 3)
            if len(free) != len(sensors):
                raise ValueError('MVNX sensorFreeAcceleration count does not match sensor labels')
            left_free.append(free[7])
        node.clear()
    if fps is None or fps <= 0 or len(com) < 2:
        raise ValueError('No valid MVNX motion frames')
    return dict(fps=fps, position=np.asarray(pos), quaternion=np.asarray(quat), com=np.asarray(com),
                points=points, left_sensor_free_acc=np.asarray(left_free))


def author_force_offset(raw):
    """Read the published estimator's force offset without embedding participant records."""
    subject = int(re.search(r'\d+', raw.parent.name).group())
    try:
        code = (raw.parents[2] / 'getSubjectData.m').read_text()
    except FileNotFoundError:
        raise ValueError('Castellaz audit requires published getSubjectData.m beside the Data/ directory; '
                         'extract the complete author package and set data.dir to Data/') from None
    block = re.search(rf'case\s+{subject}\s+(.*?)(?=case\s+\d+|otherwise)', code, re.S)
    offset = re.search(r'params.offset\s*=\s*\[([^]]+)\]', block.group(1)) if block else None
    if offset is None:
        raise ValueError('Published getSubjectData.m has no force-offset metadata for this recording')
    value = np.fromstring(offset.group(1), sep=' ')
    if value.shape != (3,) or not np.isfinite(value).all() or np.any(value[:2]):
        raise ValueError('Expected published vertical-only ForceShoe offset')
    return float(value[2])


def load_take(path):
    raw = path.parents[2]
    force_offset = author_force_offset(raw)
    ins = read_insole(path)
    motion = read_mvnx(raw / 'MVN/dataFiles/AllTrials.mvnx')
    shoes = read_shoes(raw / 'FS/dataFiles')
    with open(raw / 'metadataSubject.csv', newline='', encoding='utf-8-sig') as stream:
        masses = [float(row[-1]) for row in csv.reader(stream, delimiter=';') if row and row[0] == 'Weight']
    if len(masses) != 1 or not np.isfinite(masses[0]) or masses[0] <= 0:
        raise ValueError('Missing positive measured body mass')
    data = dict(fps=FPS, reference_fps=motion['fps'], motion=motion, insoles_rows=ins['insoles'], shoes=shoes,
        right_force_offset_n=force_offset, points=motion['points'],
        mass_kg=masses[0], info=dict(file=f'{raw.parent.name}/raw/PI/dataFiles/AllTrials.txt',
        n_frames=ins['n_frames'], n_frames_reference=len(motion['com']),
        time_origin_s=ins['time_origin_s'], missing_rows=ins['missing_rows'],
        forceshoe_serials={f: dict(anterior=FORCESHOE_ANTERIOR[f], posterior=FORCESHOE_POSTERIOR[f])
                           for f in SHOES}))
    from .author_sync import synchronize
    insoles, reference, synchronization = synchronize(data)
    data.update(insoles=insoles, motion=reference, reference_fps=FPS, author_sync=synchronization)
    data['info'].update(n_frames=shoes['n_frames'], n_frames_reference=shoes['n_frames'],
                        n_frames_shoes=shoes['n_frames'],
                        n_frames_insole_raw=ins['n_frames'], n_frames_mvn_raw=len(motion['com']))
    return data
