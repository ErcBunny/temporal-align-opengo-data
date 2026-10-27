"""The Grouvel 2023 files: the sessions, and a session's insole (.go) and Physilog (.BIN) recordings, each stream on its
own wall clock."""

import datetime
import re
from pathlib import Path
from zoneinfo import ZoneInfo

import h5py
import numpy as np
import pandas as pd

from . import settings as S
from .settings import FEET, GO_SIDE, PHYSILOG_TICK_HZ, PHYSILOG_TICKS_PER_SAMPLE


def clock_text(epoch, tz):
    """'17:28:12.521': the local wall-clock time of ``epoch`` (s)."""
    return datetime.datetime.fromtimestamp(epoch, ZoneInfo(tz)).strftime('%H:%M:%S.%f')[:-3]


def sessions(data_dir, subject=None):
    """The sessions under ``data_dir`` (PXX_S01 with a RAW_DATA folder), sorted; only ``subject`` if given."""
    return sorted(p.parent.name for p in Path(data_dir).glob('P*_S*/RAW_DATA')
                  if subject is None or p.parent.name == subject)


def session_files(data_dir, session):
    """A session's RAW_DATA streams: its insole recording (.go, or None) and its Physilog files {site: path}."""
    raw = Path(data_dir) / session / 'RAW_DATA'
    go = sorted(raw.glob('*_Sensor_insoles.go'))
    bins = {m[1]: p for p in raw.glob('*_Inertial_sensor.BIN')
            if (m := re.search(r'_([A-Z]{2})_Inertial_sensor', p.name))}
    return dict(go=go[0] if go else None, bins=bins)


INERTIAL_SHEET = ('Grouvel_2022_Supplementary File 2_Inertial sensors.xlsx', 'Outputs - Inertial sensors info')


def load_masters(data_dir):
    """{session: site} of the Physilog the authors name the network's master per session (their Excel on the
    inertial sensors, Method[Master])."""
    df = pd.read_excel(Path(data_dir) / INERTIAL_SHEET[0], sheet_name=INERTIAL_SHEET[1])
    return {f'{p}_{s}': str(m).strip() for p, s, m in
            zip(df['Sample Name[sample name]'], df['Session Name[session name]'], df['Method[Master]'])}


def go_long(value):
    """An integer the .go file stores as a pickled Python long (b'L1624461469039L\\n.')."""
    return int(re.search(rb'-?\d+', value)[0])


def load_insoles(path):
    """The session's insole recording (.go, Moticon's HDF5): per foot its samples on its own clock, each at its
    start_time (Unix ms) plus its time column (ms): ``t`` (s since the epoch), acc (g, includes gravity), gyr
    (deg/s), force (its total force, N) and ``compared`` (compared()). The time column is the insole's clock: it
    advances ~10.01 ms per sample, unevenly (Moticon's text export instead puts the samples 10 ms apart, which is
    off by tens of ms within a session); each sample is placed at its own time stamp."""
    out = {}
    with h5py.File(path, 'r') as f:
        root = f[next(k for k in f.keys() if k != '__video__')]['data']
        for foot in FEET:
            g = root[GO_SIDE[foot]]
            ms = g['time'][:].astype(np.float64)
            if not (np.diff(ms) > 0).all():
                raise ValueError(f'{path}: the {GO_SIDE[foot]} time column is not increasing')
            vec = lambda name: np.stack([g[f'{name}[{k}]'][:] for k in range(3)], axis=1).astype(np.float64)
            acc, gyr = vec('acceleration'), vec('angular')
            out[foot] = dict(t=go_long(g.attrs['start_time']) / 1000 + ms / 1000, acc=acc, gyr=gyr,
                             force=g['total_force'][:].astype(np.float64), compared=compared(acc, gyr, S.INSOLE_FPS))
    return out


def physilog_header_time(header, tag, tz):
    """A wall-clock time (s since the epoch) of a Physilog header: the field ff fe 50 35 03 <tag> 07 followed by
    second, minute, hour, day, month and the year (2 bytes, big-endian); the device's local time, to the
    second. Tag 0: the recording's start, 6: its end."""
    k = header.find(bytes([0xFF, 0xFE, 0x50, 0x35, 0x03, tag, 0x07]))
    if k < 0:
        return None
    s, m, h, day, month = header[k + 7:k + 12]
    year = int.from_bytes(header[k + 12:k + 14], 'big')
    return datetime.datetime(year, month, day, h, m, s, tzinfo=ZoneInfo(tz)).timestamp()


def clipped(v):
    """Per sample whether any axis of ``v`` (samples, axes) is at that axis's extreme value of the recording
    (maximum or minimum) where the recording reaches it more than once: the sensor's own ceiling (the Physilog
    acc stops at 32764 LSB, short of the int16 range)."""
    out = np.zeros(len(v), bool)
    for c in range(v.shape[1]):
        col = v[:, c]
        for ext in (np.nanmax(col), np.nanmin(col)):
            if np.sum(col == ext) > 1:
                out |= col == ext
    return out


def compared(acc, gyr, fps):
    """The samples a stream's NCC compares: present, not clipped (clipped()) and not within smoothing.clip_margin_s
    of a clipped one (a clipped impact loses most of its impulse)."""
    bad = clipped(acc) | clipped(gyr)
    m = int(round(S.CLIP_MARGIN_S * fps))
    bad = np.convolve(bad.astype(float), np.ones(2 * m + 1), 'same') > 0
    return ~bad & np.isfinite(acc).all(axis=1) & np.isfinite(gyr).all(axis=1)


def load_physilog(path, tz):
    """A Physilog 6S .BIN file (GaitUp's format, not published; decoded here): a 512-byte header with the
    recording's start (physilog_header_time()), then 8-byte records: type, tick offset, three big-endian int16.
    Each 512-byte block opens with a type-0 record whose last 4 bytes are the block's 512 Hz tick count (from 0
    at the start of the recording); a sample's tick is that plus its record's tick offset. Acc (type 0x13) and
    gyro (0x14) come every 2 ticks (256 Hz). Returns the start (s since the epoch: the header's start, taken as
    the first acc sample's time), fps, acc (g) and gyr (deg/s) on the 256 Hz grid of the ticks (NaN where no
    sample is; the nominal scales physilog.acc_lsb_per_g, gyro_lsb_per_dps: the header's per-sensor
    calibration is not decoded), ``compared`` (compared()) and ``sync``: the radio synchronization with the
    network's master, (own s, master s) per type 0x1a record of a slave (about one a minute: its own tick / 512
    and, in its bytes 2-5 big-endian, the master's tick count, / 512); empty in the master's file."""
    b = np.fromfile(path, dtype=np.uint8)
    header = b[:0x200].tobytes()
    start = physilog_header_time(header, 0x00, tz)
    if start is None:
        raise ValueError(f'{path}: no start time in the header')
    rec = b[0x200:0x200 + ((len(b) - 0x200) // 8) * 8].reshape(-1, 8)
    tag = rec[:, 0]
    heads = np.flatnonzero(tag == 0)
    if len(heads) == 0 or heads[0] != 0:
        raise ValueError(f'{path}: the data does not start with a block record')
    block = rec[heads, 4:8].astype(np.int64) @ np.array([1 << 24, 1 << 16, 1 << 8, 1])
    tick = block[np.searchsorted(heads, np.arange(len(tag)), side='right') - 1] + rec[:, 1]
    values = rec[:, 2:].copy().view('>i2').reshape(-1, 3).astype(np.float64)
    acc_ticks = tick[tag == 0x13]
    first = int(acc_ticks[0])
    n = int((acc_ticks[-1] - first) // PHYSILOG_TICKS_PER_SAMPLE) + 1
    out = dict(start=start + first / PHYSILOG_TICK_HZ, fps=PHYSILOG_TICK_HZ / PHYSILOG_TICKS_PER_SAMPLE)
    for name, t, scale in (('acc', 0x13, S.PHYSILOG_ACC_LSB_PER_G), ('gyr', 0x14, S.PHYSILOG_GYR_LSB_PER_DPS)):
        k = (tick[tag == t] - first) // PHYSILOG_TICKS_PER_SAMPLE
        ok = (k >= 0) & (k < n)
        arr = np.full((n, 3), np.nan)
        arr[k[ok]] = values[tag == t][ok] / scale
        out[name] = arr
    out['compared'] = compared(out['acc'], out['gyr'], out['fps'])
    k = tag == 0x1a
    out['sync'] = ((tick[k] - first) / PHYSILOG_TICK_HZ,
                   (rec[k, 2:6].astype(np.int64) @ np.array([1 << 24, 1 << 16, 1 << 8, 1])) / PHYSILOG_TICK_HZ)
    return out


def wall_epoch(date, time, tz):
    """Seconds since the epoch of a local wall-clock time: ``date`` '2021-06-23', ``time`` '17:28:12.521'."""
    return datetime.datetime.fromisoformat(f'{date.strip()} {time.strip()}').replace(tzinfo=ZoneInfo(tz)).timestamp()


def read_c3d(path, tz):
    """A QTM recording's c3d: its markers {label: (frames, 3) m, NaN where missing}, its frames, its uncropped
    frames (PROCESSING:Uncropped_Measurement_Frames; where a crop starts is not recorded), QTM's wall-clock start
    (TRIAL:DATE/TIMECAPTURESTART, local, to the ms: the start of the recording before it was cropped) and its force
    plates (None without): their vertical force (analog samples x plates, N, positive under load: the c3d's Fz is
    the force on the plate), the analog rate and each plate's box (x min, x max, y min, y max, m: its corners)."""
    import ezc3d
    c = ezc3d.c3d(str(path))
    p = c['parameters']
    value = lambda g, k: p[g][k]['value'] if g in p and k in p[g] else None
    rate = float(value('POINT', 'RATE')[0])
    if abs(rate - S.OMC_FPS) > 1e-6:
        raise ValueError(f'{path}: POINT:RATE {rate} is not {S.OMC_FPS:g}')
    pts = c['data']['points'][:3].transpose(1, 2, 0) / 1000.0
    uncropped = value('PROCESSING', 'Uncropped_Measurement_Frames')
    alabels = list(value('ANALOG', 'LABELS') or [])
    plates = None
    n_plates = int(np.ravel(value('FORCE_PLATFORM', 'USED'))[0]) if value('FORCE_PLATFORM', 'USED') is not None else 0
    if n_plates and all(f'Fz{k}' in alabels for k in range(1, n_plates + 1)):
        an = c['data']['analogs'][0]
        corners = np.asarray(value('FORCE_PLATFORM', 'CORNERS')).reshape(3, 4, n_plates) / 1000.0
        plates = dict(fz=-np.stack([an[alabels.index(f'Fz{k}')] for k in range(1, n_plates + 1)], 1).astype(float),
                      fps=float(value('ANALOG', 'RATE')[0]),
                      boxes=[(corners[0, :, k].min(), corners[0, :, k].max(), corners[1, :, k].min(),
                              corners[1, :, k].max()) for k in range(n_plates)])
    return dict(markers={name: pts[k] for k, name in enumerate(value('POINT', 'LABELS'))}, frames=pts.shape[1],
                uncropped=int(np.ravel(uncropped)[0]) if uncropped is not None else pts.shape[1], plates=plates,
                start=wall_epoch(value('TRIAL', 'DATECAPTURESTART')[0], value('TRIAL', 'TIMECAPTURESTART')[0], tz))


def qtm_recordings(data_dir, session, tz):
    """A session's QTM recordings (RAW_DATA/*.c3d) in recording order, each read_c3d() with its name, whether it was
    cropped and its kind: 'rod' (no foot markers: the rod impacts, two markers on the rod), 'trial' (the body's
    markers with the Physilogs' 4-marker clusters) or 'jump' (the body's markers without the clusters: the
    Synchronization recordings within a session, one or two vertical jumps); a trial or jump also with its feet's OMC
    references and plate forces (signals.trial_feet()), a jump with its plates' vertical force summed on its frames
    (``plates_fz``, N; None without plates), a rod impact with its OMC and plates (signals.rod_impact()). The Static
    trials (0.5 s) are left out; the markers are kept for the trials, jumps and uncropped rod impacts (the anchors
    and the crop starts), the plates' samples for none."""
    from .signals import plates_on_frames, rod_impact, trial_feet
    out = []
    for path in sorted((Path(data_dir) / session / 'RAW_DATA').glob('*.c3d')):
        name = path.stem[len(session) + 1:]
        if name.startswith('Static'):
            continue
        rec = read_c3d(path, tz)
        feet = all(f'{s}{m}' in rec['markers'] for s in 'LR' for m in ('HEE', 'TOE', 'FMH'))
        clusters = any(all(f'{site}{k}' in rec['markers'] for k in range(1, 5)) for site in S.PHYSILOG_SITES)
        kind = 'rod' if not feet else 'trial' if clusters else 'jump'
        rec.update(name=name, cropped=rec['frames'] < rec['uncropped'], kind=kind)
        if kind == 'jump':
            fz = plates_on_frames(rec)
            rec['plates_fz'] = None if fz is None else np.nan_to_num(fz).sum(axis=1)
        if feet:
            rec['feet'] = trial_feet(rec)
        else:
            rec['rod'] = rod_impact(rec)
        rec['plates'] = None
        if rec['cropped'] and not feet:
            rec['markers'] = None
        out.append(rec)
    return sorted(out, key=lambda r: r['start'])


def load_session(data_dir, session, tz):
    """A session's insole recording (load_insoles(); None without one) and its Physilogs {site: load_physilog()}."""
    files = session_files(data_dir, session)
    return (load_insoles(files['go']) if files['go'] else None,
            {site: load_physilog(path, tz) for site, path in files['bins'].items()})
