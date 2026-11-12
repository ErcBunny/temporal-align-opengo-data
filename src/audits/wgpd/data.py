"""The WearGait-PD files: finding the takes and reading one."""

import filecmp
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation
from scipy.spatial.transform import Rotation

from audit_core import runner, sigproc

from . import settings as S
from .settings import FEET, FPS, SIDE, SITES, XSENS_ALL


TAKE_RE = re.compile(r'^([A-Z]+\d+)(s\d)?( \(control\))?_(.+)\.csv$')


def file_key(path):
    """What identifies a file's content for the cache: its size and modification time (ns)."""
    st = Path(path).stat()
    return [st.st_size, st.st_mtime_ns]


def same_files(pairs, root, cache_dir=None):
    """Per (path, path) pair whether the two files are byte-identical; compared in threads (I/O bound, the files are
    tens of MB), the answers kept in <cache_dir>/v2_copies.json per pair (by the paths relative to ``root``) with
    both files' file_key() (a pair whose files changed is compared again)."""
    store = Path(cache_dir) / 'v2_copies.json' if cache_dir else None
    known = json.loads(store.read_text()) if store and store.exists() else {}
    key = lambda a, b: f'{Path(a).relative_to(root).as_posix()}|{Path(b).relative_to(root).as_posix()}'
    stats = [(file_key(a), file_key(b)) for a, b in pairs]
    todo = [i for i, (a, b) in enumerate(pairs)
            if known.get(key(a, b), {}).get('stats') != [stats[i][0], stats[i][1]]]
    with ThreadPoolExecutor(max_workers=runner.physical_cores()) as pool:
        for i, same in zip(todo, pool.map(lambda i: filecmp.cmp(*pairs[i], shallow=False), todo)):
            known[key(*pairs[i])] = dict(stats=[stats[i][0], stats[i][1]], same=same)
    if store and todo:
        store.parent.mkdir(parents=True, exist_ok=True)
        store.write_text(json.dumps(known))
    return [known[key(a, b)]['same'] for a, b in pairs]


def iter_takes(data_dir, subject=None, task=None, cache_dir=None):
    """(subject, task, CSV path, info) of the takes under ``data_dir``, sorted; only ``subject`` / ``task``
    if given. The subject is the participant ID, with the session (s1, s2) for Version 2; a Version 2 file
    byte-identical to the Version 1 file of the same participant and task is left out (same_files(), cached in
    ``cache_dir``). 'Freewalk' is taken as 'FreeWalk' (two files are named so)."""
    data_dir = Path(data_dir)
    found, v1 = [], {}
    for path in sorted(data_dir.glob('Version */**/*.csv')):
        m = TAKE_RE.match(path.name)
        if not m:
            continue
        version = 'V2' if path.relative_to(data_dir).parts[0].startswith('Version 2') else 'V1'
        pid, session, t = m[1], m[2] or '', 'FreeWalk' if m[4] == 'Freewalk' else m[4]
        info = dict(pid=pid, site=SITES[re.match(r'[A-Z]+', pid)[0]], version=version, session=session,
                    group='control' if m[3] or 'CONTROL' in str(path) else 'PD',
                    file=path.relative_to(data_dir).as_posix())
        found.append((pid + session if version == 'V2' else pid, t, path, info))
        if version == 'V1':
            v1[(pid, t)] = path
    twins = [(k, v1[(info['pid'], t)]) for k, (_, t, path, info) in enumerate(found)
             if info['version'] == 'V2' and (info['pid'], t) in v1]
    same = same_files([(found[k][2], p) for k, p in twins], data_dir, cache_dir)
    copies = {k for (k, _), s in zip(twins, same) if s}
    for k, (subj, t, path, info) in sorted(enumerate(found), key=lambda x: (x[1][0], x[1][1])):
        if k not in copies and (subject is None or subj == subject) and (task is None or t == task):
            yield subj, t, path, info


def load_weights(data_dir):
    """{participant ID: weight kg} from the Version 1 demographic tables (Version 2 has none)."""
    out = {}
    for path in Path(data_dir).glob('Version 1*/*Demographic+Clinical*.csv'):
        df = pd.read_csv(path, header=1, low_memory=False)
        weights = pd.to_numeric(df['Weight (kg)'], errors='coerce')
        for pid, w in zip(df['Subject ID'].astype(str).str.strip(), weights):
            if np.isfinite(w):
                out[pid] = float(w)
    return out


def take_columns(side):
    """The CSV columns one foot is audited on: insole acc / gyro / total force, Xsens DorsalFoot acc / gyro,
    walkway foot pressure."""
    return dict(acc=[f'{side}insole:Acc_{ax}' for ax in 'XYZ'], gyr=[f'{side}insole:Gyr_{ax}' for ax in 'XYZ'],
                force=[f'{side}TotalForce'], xacc=[f'{side}_DorsalFoot_Acc_{ax}' for ax in 'XYZ'],
                xgyr=[f'{side}_DorsalFoot_Gyr_{ax}' for ax in 'XYZ'], walkway=[f'{side} Foot Pressure'],
                ankle=[f'{side}_Ankle_Gyr_{ax}' for ax in 'XYZ'], shank=[f'{side}_LatShank_Gyr_{ax}' for ax in 'XYZ'])


def orientation_columns(site):
    """The CSV columns of an Xsens site's orientation (Roll / Pitch / Yaw, deg) and its orientation increment over
    each sample (OriInc_q0..q3), for the continuity check (xsens_continuity())."""
    return [f'{site}_{a}' for a in ('Roll', 'Pitch', 'Yaw')], [f'{site}_OriInc_q{i}' for i in range(4)]


WANTED = ({'Time', 'LowerBack_FreeAcc_U'}
          | {c for side in 'LR' for cols in take_columns(side).values() for c in cols}
          | {c for site in XSENS_ALL for cols in orientation_columns(site) for c in cols})


CACHE_VERSION = 3           # bump when WANTED or the cached form changes: every take is read from its CSV again


def orientation_deviation(cols):
    """The sites' orientation columns (orientation_columns()) replaced by what xsens_continuity() needs of them,
    which no setting changes: per site present, 'deviation:<site>' (float64 per frame): the rotation between
    consecutive Roll / Pitch / Yaw ('xyz' extrinsic) minus the frame's own increment OriInc, in deg, NaN where the
    frame or the one before lacks either; and 'deviation:has' (bool per frame): some site has both there."""
    orientation = {c for site in XSENS_ALL for names in orientation_columns(site) for c in names}
    out = {k: v for k, v in cols.items() if k not in orientation}
    n = len(next(iter(cols.values())))
    has = np.zeros(n, bool)
    for site in XSENS_ALL:
        euler_cols, inc_cols = orientation_columns(site)
        if not all(c in cols for c in euler_cols + inc_cols):
            continue
        e = np.column_stack([cols[c] for c in euler_cols]).astype(np.float64)
        q = np.column_stack([cols[c] for c in inc_cols]).astype(np.float64)
        ok = np.isfinite(e).all(axis=1) & np.isfinite(q).all(axis=1)
        has |= ok
        rot = Rotation.from_euler('xyz', np.where(ok[:, None], e, 0.0), degrees=True)
        step = np.degrees((rot[:-1].inv() * rot[1:]).magnitude())
        inc = np.degrees(2 * np.arccos(np.clip(np.abs(q[1:, 0]), 0, 1)))
        dev = np.full(n, np.nan)
        dev[1:] = np.where(ok[1:] & ok[:-1], np.abs(step - inc), np.nan)
        out[f'deviation:{site}'] = dev
    out['deviation:has'] = has
    return out


def read_columns(path):
    """{column: array} of the WANTED columns a take's CSV has (not Time; float32), the orientation columns replaced
    by their deviation (orientation_deviation()). From <CACHE_DIR>/<the CSV's path under DATA_DIR>.npz when it was
    written from a CSV of the same file_key() and CACHE_VERSION; else read from the CSV (its Time column checked:
    the 10 ms grid from 0, else raises) and cached. Only needed columns are cached;
    the walkway's full strings need not be retained."""
    source = np.array(file_key(path) + [CACHE_VERSION], np.int64)
    cached = S.CACHE_DIR / Path(path).relative_to(S.DATA_DIR).with_suffix('.npz') if S.CACHE_DIR else None
    if cached is not None and cached.exists():
        try:
            with np.load(cached) as z:
                if np.array_equal(z['__source__'], source):
                    return {k: z[k] for k in z.files if k != '__source__'}
        except (OSError, ValueError, KeyError):
            pass
    df = pd.read_csv(path, usecols=lambda c: c in WANTED, low_memory=False)
    time = pd.to_numeric(df['Time'].astype(str).str.replace(' sec', '', regex=False), errors='coerce').to_numpy()
    if not np.abs(time - np.arange(len(df)) / FPS).max() <= S.GRID_TOL_S:
        raise ValueError(f'{path}: the Time column is not the 10 ms grid from 0')
    cols = orientation_deviation({c: pd.to_numeric(df[c], errors='coerce').to_numpy(np.float32)
                                  for c in df.columns if c != 'Time'})
    if cached is not None:
        cached.parent.mkdir(parents=True, exist_ok=True)
        tmp = cached.with_name(cached.stem + f'.{os.getpid()}.tmp.npz')
        np.savez(tmp, __source__=source, **cols)
        tmp.replace(cached)
    return cols


def xsens_continuity(cols, n):
    """The Xsens recording's continuity, from the 13 sites' orientations: per site and frame the rotation between
    consecutive Roll / Pitch / Yaw (ZYX) against the frame's own increment OriInc. The two agree closely; where
    samples are lost and the stream is joined up, the orientation jumps while the increment does not. A splice is a
    frame where at least SPLICE_MIN_SENSORS sites disagree by more than SPLICE_MIN_DEG (one site alone can be an
    Euler-angle artefact); not in the recording's first second (the orientation filter settles). Also the holes,
    runs of frames where every site is NaN inside the recording, and the end
    of the recording (its last frame with any site). Returns dict(splices=[frame], holes=[(frame, n_frames)],
    end_frame, sites). ``cols``: read_columns()'s, the orientations as their deviation (orientation_deviation())."""
    devs = [cols[f'deviation:{site}'] for site in XSENS_ALL if f'deviation:{site}' in cols]
    has, sites = cols['deviation:has'], len(devs)
    disagree = np.sum([d > S.SPLICE_MIN_DEG for d in devs], axis=0, dtype=np.int16) if devs else np.zeros(n, np.int16)
    if not has.any():
        return dict(splices=[], holes=[], end_frame=None, sites=sites)
    a, b = int(np.argmax(has)), int(n - np.argmax(has[::-1]))
    disagree[:a + int(FPS)] = 0              # the orientation filter settles in its first second
    return dict(splices=[int(i) for i in np.flatnonzero(disagree >= S.SPLICE_MIN_SENSORS)],
                holes=[(a + i, k) for i, k in sigproc.runs(~has[a:b])], end_frame=b - 1, sites=sites)


def range_errors(x, limit):
    """Frames of a 1-D Xsens series beyond the sensor's range (|x| > limit: data errors) and the frames left out
    with them (XSENS_ERROR_MARGIN_S either side): (n errors, bool mask to leave out)."""
    error = np.isfinite(x) & (np.abs(x) > limit)
    margin = int(round(S.XSENS_ERROR_MARGIN_S * FPS))
    return int(error.sum()), binary_dilation(error, iterations=margin) if margin and error.any() else error


def load_take(path, *, take=None):
    """One take: per foot the insole acc (m/s^2) and gyro (rad/s) vectors, total force (N) and which frames
    are its data, the Xsens DorsalFoot acc / gyro vectors and which frames are error-free, the walkway foot
    pressure, the shank's two Xsens gyros; the LowerBack FreeAcc_U (error frames NaN) with its error count;
    the Xsens continuity (xsens_continuity()); the reason it cannot be audited (None if it can).
    The columns come from read_columns() (the cache)."""
    cols = read_columns(path)
    n = len(next(iter(cols.values())))
    num = lambda names: (np.column_stack([cols[c] for c in names]).astype(np.float64)
                         if all(c in cols for c in names) else None)
    margin = int(round(S.XSENS_ERROR_MARGIN_S * FPS))
    spread = lambda error: binary_dilation(error, iterations=margin) if margin else error
    data = dict(n=n, feet={}, native_units=[], reason=None, take=take)
    for foot in FEET:
        side = SIDE[foot]
        c = {k: num(cols) for k, cols in take_columns(side).items()}
        if c['acc'] is None or c['gyr'] is None or c['force'] is None:
            data['reason'] = data['reason'] or 'no insole columns'
            continue
        if c['xacc'] is None or c['xgyr'] is None:
            data['reason'] = data['reason'] or 'no DorsalFoot Xsens'
            continue
        acc, gyr, force = c['acc'], c['gyr'], c['force'][:, 0]
        from audit_core.reporting import imu_observations
        observed = imu_observations(acc, gyr)
        has = np.logical_and.reduce([observed[c] for c in S.FOOT_CHANNELS])
        force_data = np.isfinite(force)
        if has.sum() < S.MIN_DATA_S * FPS:
            data['reason'] = data['reason'] or 'too little insole data'
            continue
        if np.median(np.linalg.norm(acc[has], axis=1)) < S.NATIVE_ACC_MAX:
            acc, gyr = acc * S.G, np.deg2rad(gyr)
            data['native_units'].append(side)
        xacc, xgyr = c['xacc'], c['xgyr']
        xdata = np.isfinite(xacc).all(axis=1) & np.isfinite(xgyr).all(axis=1)
        error = xdata & ((np.linalg.norm(xacc, axis=1) > S.XSENS_MAX_ACC) | (np.linalg.norm(xgyr, axis=1) > S.XSENS_MAX_GYR))
        xobserved = {c: np.isfinite(v).all(axis=1) & ~spread(np.linalg.norm(v, axis=1) > ceiling)
                     for c, v, ceiling in [('acc', xacc, S.XSENS_MAX_ACC), ('angvel', xgyr, S.XSENS_MAX_GYR)]}
        if S.INSOLE_ACC_SIGNAL != 'body':
            xobserved['acc'] &= xobserved['angvel']
        ok = np.logical_and.reduce([xobserved[c] for c in S.FOOT_CHANNELS])
        if (ok & has).sum() < S.MIN_DATA_S * FPS:
            data['reason'] = data['reason'] or 'too little Xsens data'
            continue
        a, b = int(np.argmax(has)), int(n - np.argmax(has[::-1]))
        data['feet'][foot] = dict(acc=acc, gyr=gyr, force=force, force_data=force_data,
                                  insole_observed=observed, data=has, xacc=xacc,
                                  xgyr=xgyr, xsens_ok=ok, xsens_observed=xobserved,
                                  xsens_bad=xdata & ~ok, xsens_errors=int(error.sum()),
                                  walkway=None if c['walkway'] is None else c['walkway'][:, 0],
                                  ankle=c['ankle'], shank=c['shank'],
                                  gaps=[(a + i, k) for i, k in sigproc.runs(~has[a:b])])
    u = num(['LowerBack_FreeAcc_U'])
    errors = 0
    data['lowerback_observed'] = None if u is None else np.isfinite(u[:, 0])
    if u is not None:
        errors, bad = range_errors(u[:, 0], S.XSENS_MAX_ACC)
        u = np.where(bad, np.nan, u[:, 0])
    data['lowerback'], data['lowerback_errors'] = u, errors
    data['continuity'] = xsens_continuity(cols, n)
    return data
