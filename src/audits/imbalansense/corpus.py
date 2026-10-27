"""The positive corpus: per audited dataset its takes with both insoles moved onto the reference clock by their audit
corrections, resampled onto one 10 ms grid: left and right in sync by construction.

Every alignment file shares the correction model: a sample of a foot's insole at frame i (t = i / fps) of segment j
belongs at t' = t - offset_ms / 1000 - rate_ppm * 1e-6 * (t - centre_s) on the reference clock (rate 0 when null), plus
a per-dataset origin (hgom: the foot's insole_origin_s on the master Physilog's clock; kedl: minus delta_s on QTM's;
underpressure: the segment's exact line xsens_time_s). Each dataset's reader returns per foot its frames' six channels
(data.channels; NaN where the frame has no sample) and per frame its time t' (NaN outside every segment).

Units are OpenGo's: force N, acc g (gravity included), CoP -0.5..0.5 of the insole. WearGait-PD's acc in m/s^2 is
divided by g; PRISM's force (N/kg) multiplied by the subject's weight, its acc's x and y swapped (its standing
means and spreads per axis are OpenGo's with x and y exchanged; its CoP's are not).

Each foot is interpolated onto the common grid within its segments (never across a breakpoint, a frame without data
breaking it); gaps up to corpus.max_gap_frames bridged; the runs where both feet have data, at least corpus.min_run_s
long, are kept. One .npz per dataset: L, R (frames, 6) float32 concatenated over the runs, and the runs' table."""

import json
import pickle
import warnings
from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np
import pandas as pd

from .settings import physical_cores, resolve

G = 9.81
FEET = ('L_Foot', 'R_Foot')
TXT_SIDE = {'L_Foot': 'left', 'R_Foot': 'right'}


# --------------------------------------------------------------------------------------------------------------------
# The correction
# --------------------------------------------------------------------------------------------------------------------
def corrected_times(segments, n, fps, origin=0.0):
    """Per frame its time on the reference clock (s; NaN outside every segment), and its segment's index (-1)."""
    t = np.arange(n) / fps
    out, seg = np.full(n, np.nan), np.full(n, -1)
    for k, s in enumerate(segments):
        a, b = int(s['start_frame']), min(int(s['end_frame']), n)
        if 'xsens_time_s' in s and s['xsens_time_s']:
            line = s['xsens_time_s']
            out[a:b] = line['intercept'] + line['per_frame'] * np.arange(a, b)
        else:
            rate = s['rate_ppm'] or 0.0
            tt = t[a:b]
            out[a:b] = origin + tt - s['offset_ms'] / 1000 - rate * 1e-6 * (tt - s['centre_s'])
        seg[a:b] = k
    return out, seg


def good_pair(feet, min_ncc, ignore_flags=()):
    """Both feet corrected (segments), corrected NCC >= min_ncc, no quality flag but those in ``ignore_flags``."""
    for f in FEET:
        p = feet.get(f) if feet else None
        if not p or not p.get('segments') or set(p.get('flags') or ()) - set(ignore_flags):
            return False
        ncc = p.get('ncc') or {}
        if (ncc.get('corrected') or 0) < min_ncc:
            return False
    return True


# --------------------------------------------------------------------------------------------------------------------
# Readers: per foot (channels (n, 6), fps) on the frames the alignment file counts
# --------------------------------------------------------------------------------------------------------------------
def txt_columns(side):
    return ([f'{side} total force[N]'] + [f'{side} acceleration {a}[g]' for a in 'XYZ']
            + [f'{side} center of pressure {a}[-0.5...+0.5]' for a in 'XY'])


def read_hgom(data_dir, name, take):
    """The .go of the session: per foot its samples on the 100 Hz grid of its .go clock (audits.hgom.fit.
    insole_frames(): frame k at T0 + k / 100, the sample nearest it within half a frame)."""
    session = name.replace('/', '_')
    path = resolve(data_dir) / session / 'RAW_DATA' / take['pairs']['L_Foot']['file']
    from audits.hgom.data import go_long
    out = {}
    with h5py.File(path, 'r') as f:
        root = f[next(k for k in f.keys() if k != '__video__')]['data']
        for foot, side in (('L_Foot', 'left'), ('R_Foot', 'right')):
            g = root[side]
            t = go_long(g.attrs['start_time']) / 1000 + g['time'][:].astype(np.float64) / 1000
            x = np.column_stack([g['total_force'][:]] + [g[f'acceleration[{k}]'][:] for k in range(3)]
                                + [g[f'cop[{k}]'][:] for k in range(2)]).astype(np.float64)
            T0 = np.ceil(t[0] * 100) / 100
            T = T0 + np.arange(int(np.floor((t[-1] - T0) * 100)) + 1) / 100
            j = np.clip(np.searchsorted(t, T), 1, len(t) - 1)
            j = np.where(np.abs(t[j - 1] - T) < np.abs(t[j] - T), j - 1, j)
            held = np.abs(t[j] - T) <= 0.005
            out[foot] = (np.where(held[:, None], x[j], np.nan), 100.0)
    return out


def read_humaps(data_dir, name, take):
    subj, seq = name.split('/')
    df = pd.read_csv(resolve(data_dir) / 'Pressure' / subj / seq / 'insoles.csv', sep=';')
    time = df['Time'].to_numpy(np.float64)
    fps = 1.0 / float(np.median(np.diff(time)))
    frame = np.rint((time - time[0]) * fps).astype(int)
    out = {}
    for foot in FEET:
        x = np.full((frame[-1] + 1, 6), np.nan)
        x[frame] = df[txt_columns(TXT_SIDE[foot])].to_numpy(np.float64)
        out[foot] = (x, fps)
    return out


def read_kedl(data_dir, name, take):
    """The insole text file: per foot its samples on the 100 Hz grid of its own clock from its first sample (frame k at
    its first time stamp + 10 k ms, the sample nearest within half a frame), as audits.kedl.data.read_insole()."""
    from audits.kedl.data import take_files
    subj, trial = name.split('/')
    a = np.loadtxt(take_files(resolve(data_dir), subj, trial)['insole'], skiprows=1)
    out = {}
    for foot, side_id in (('L_Foot', 0), ('R_Foot', 1)):
        r = a[a[:, 1] == side_id]
        t = r[:, 0] - r[0, 0]
        n = int(np.floor(t[-1] / 10)) + 1
        T = np.arange(n) * 10.0
        j = np.clip(np.searchsorted(t, T), 1, len(t) - 1)
        j = np.where(np.abs(t[j - 1] - T) < np.abs(t[j] - T), j - 1, j)
        held = np.abs(t[j] - T) <= 5
        x = np.column_stack([r[:, 24], r[:, 18:21], r[:, 25:27]])[j]
        out[foot] = (np.where(held[:, None], x, np.nan), 100.0)
    return out


def read_prism(data_dir, name, take):
    subj, t = name.split('/')
    with open(resolve(data_dir) / subj / f'{t}.pkl', 'rb') as f, warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=DeprecationWarning)
        d = pickle.load(f)
    weight = float(d['info']['subj_info']['weight'])
    fps = float(d['info']['data_info']['fps'])
    out = {}
    for foot in FEET:
        ins, imu = d['insole'][foot], d['imu'][foot]
        acc = imu['acc_local_raw'][:, [1, 0, 2]]       # PRISM's insole frame has x and y swapped against OpenGo's
        out[foot] = (np.column_stack([ins['force'][:, 0] * weight, acc, ins['CoP']]).astype(np.float64), fps)
    return out


def read_underpressure(data_dir, name, take):
    """The text export on its repaired axis (audits.underpressure.data.read_insole(): rows placed by their time
    stamps on the snapped frame rate, the missing rows back as empty frames). S3's export labels its CoP columns [%]
    for the same -0.5..+0.5 values (their range and spread as the other subjects')."""
    from audits.underpressure.data import take_files
    subj, t = name.split('/')
    path = take_files(resolve(data_dir), subj, t)['txt']
    with open(path, encoding='utf-8') as f:
        header = next(line for line in f if line.startswith('# time'))[2:].rstrip('\r\n').split('\t')
    header = [h.replace('[%]', '[-0.5...+0.5]') if 'center of pressure' in h else h for h in header]
    df = pd.read_csv(path, sep='\t', comment='#', header=None, names=header + ['_trailing'], index_col=False)
    time = df['time'].to_numpy(np.float64)
    step = float(np.diff(time).mean())
    fps = min((50.0, 100.0), key=lambda fr: abs(1 / step - fr))
    row_of = np.round((time - time[0]) * fps).astype(int)
    if not all(c in df.columns for f in FEET for c in txt_columns(TXT_SIDE[f])):
        raise ValueError('no CoP columns in the export')
    out = {}
    for foot in FEET:
        x = np.full((row_of[-1] + 1, 6), np.nan)
        x[row_of] = df[txt_columns(TXT_SIDE[foot])].to_numpy(np.float64)
        out[foot] = (x, fps)
    return out


WGPD_COLUMNS = {f: [f'{s}TotalForce'] + [f'{s}insole:Acc_{a}' for a in 'XYZ'] + [f'{s}CoP_{a}' for a in 'XY']
                for f, s in (('L_Foot', 'L'), ('R_Foot', 'R'))}


def read_wgpd(data_dir, name, take):
    cols = WGPD_COLUMNS['L_Foot'] + WGPD_COLUMNS['R_Foot']
    df = pd.read_csv(resolve(data_dir) / take['file'], usecols=cols, low_memory=False)
    out = {}
    for foot in FEET:
        x = df[WGPD_COLUMNS[foot]].apply(pd.to_numeric, errors='coerce').to_numpy(np.float64).copy()
        if foot[0] not in take.get('native_units', []):
            x[:, 1:4] /= G
        out[foot] = (x, 100.0)
    return out


READERS = dict(hgom=read_hgom, humaps=read_humaps, kedl=read_kedl, prism=read_prism, underpressure=read_underpressure,
               wgpd=read_wgpd)


def take_pairs(dataset, take):
    """The take's two insole pairs in its alignment entry, and each foot's time origin on the reference clock."""
    if dataset == 'hgom':
        p = take.get('pairs') or {}
        return p, {f: p[f]['insole_origin_s'] for f in p if f in FEET}
    if dataset == 'kedl':
        p = take.get('feet') or {}
        return p, {f: -p[f]['delta_s'] for f in FEET if p.get(f)}
    if dataset == 'wgpd':
        st = take.get('status') or {}
        if st.get('label') != 'corrected':
            return {}, {}
        return take.get('feet') or {}, {}
    if dataset == 'humaps' and take.get('withheld'):
        return {}, {}
    return take.get('feet') or take.get('pairs') or {}, {}


# --------------------------------------------------------------------------------------------------------------------
# One take onto the grid
# --------------------------------------------------------------------------------------------------------------------
def on_grid(x, times, seg, grid):
    """A foot's frames (x (n, 6), their reference times, their segment) interpolated at ``grid`` within each segment;
    NaN where no segment reaches or a neighbouring frame lacks data."""
    out = np.full((len(grid), x.shape[1]), np.nan)
    ok_all = np.isfinite(x).all(axis=1)
    for k in np.unique(seg[seg >= 0]):
        idx = np.flatnonzero(seg == k)
        tt = times[idx]
        if len(idx) < 2 or not (np.diff(tt) > 0).all():
            continue
        inside = (grid >= tt[0]) & (grid <= tt[-1])
        ok = ok_all[idx]
        if ok.sum() < 2:
            continue
        near = np.interp(grid[inside], tt, ok.astype(float)) > 1 - 1e-9
        vals = np.column_stack([np.interp(grid[inside], tt[ok], x[idx][ok, c]) for c in range(x.shape[1])])
        out[np.flatnonzero(inside)[near]] = vals[near]
    return out


def bridge(x, max_gap):
    """Interior NaN runs of at most ``max_gap`` frames (any channel) filled linearly."""
    bad = ~np.isfinite(x).all(axis=1)
    if not bad.any():
        return x
    x = x.copy()
    d = np.diff(np.concatenate([[0], bad.astype(int), [0]]))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    for a, b in zip(starts, ends):
        if a > 0 and b < len(x) and b - a <= max_gap:
            w = (np.arange(a, b) - (a - 1)) / (b - (a - 1))
            x[a:b] = x[a - 1] + w[:, None] * (x[b] - x[a - 1])
    return x


def take_runs(cfg, dataset, name, take):
    """The take's runs on the common grid: [(L (m, 6), R (m, 6), t0 on the reference clock)]; and a note."""
    pairs, origin = take_pairs(dataset, take)
    if not good_pair(pairs, cfg['corpus']['min_ncc'], cfg['corpus']['ignore_flags']):
        return [], 'not both feet corrected cleanly'
    ds = cfg['corpus']['datasets'][dataset]
    feet = READERS[dataset](ds['data'], name, take)
    step = cfg['data']['grid_ms'] / 1000
    tf = {}
    for f in FEET:
        x, fps = feet[f]
        tf[f] = corrected_times(pairs[f]['segments'], len(x), fps, origin.get(f, 0.0))
    lo = max(np.nanmin(tf[f][0]) for f in FEET)
    hi = min(np.nanmax(tf[f][0]) for f in FEET)
    if not hi - lo > cfg['corpus']['min_run_s']:
        return [], 'too short'
    grid = np.arange(np.ceil(lo / step), np.floor(hi / step) + 1) * step
    gap = cfg['corpus']['max_gap_frames']
    L, R = (bridge(on_grid(feet[f][0], tf[f][0], tf[f][1], grid), gap) for f in FEET)
    ok = np.isfinite(L).all(axis=1) & np.isfinite(R).all(axis=1)
    d = np.diff(np.concatenate([[0], ok.astype(int), [0]]))
    min_n = int(cfg['corpus']['min_run_s'] / step)
    runs = [(L[a:b].astype(np.float32), R[a:b].astype(np.float32), float(grid[a]))
            for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)) if b - a >= min_n]
    return runs, None


def job(args):
    cfg, dataset, name, take = args
    try:
        runs, note = take_runs(cfg, dataset, name, take)
        return dataset, name, runs, note
    except Exception as exc:                             # noqa: BLE001
        return dataset, name, [], f'{type(exc).__name__}: {exc}'


def build(cfg, datasets=None):
    """Write <paths.corpus>/<dataset>.npz for every dataset (``datasets``: only these) and return the runs' table."""
    out = resolve(cfg['paths']['corpus'])
    out.mkdir(parents=True, exist_ok=True)
    tables = []
    for dataset, ds in cfg['corpus']['datasets'].items():
        if datasets and dataset not in datasets:
            continue
        takes = json.load(open(resolve(ds['alignment'])))['takes']
        jobs = [(cfg, dataset, name, take) for name, take in takes.items()]
        n_jobs = cfg['corpus']['jobs'] or physical_cores()
        rows, Ls, Rs, notes, at = [], [], [], {}, 0
        with ProcessPoolExecutor(max_workers=max(1, min(n_jobs, len(jobs)))) as pool:
            for dset, name, runs, note in pool.map(job, jobs, chunksize=1):
                if note:
                    notes[note.split(':')[0]] = notes.get(note.split(':')[0], 0) + 1
                for k, (L, R, t0) in enumerate(runs):
                    rows.append(dict(dataset=dset, subject=name.split('/')[0], take=name, run=k, start=at,
                                     length=len(L), t0_s=t0))
                    Ls.append(L)
                    Rs.append(R)
                    at += len(L)
        table = pd.DataFrame(rows, columns=['dataset', 'subject', 'take', 'run', 'start', 'length', 't0_s'])
        np.savez(out / f'{dataset}.npz', L=np.concatenate(Ls) if Ls else np.zeros((0, 6), np.float32),
                 R=np.concatenate(Rs) if Rs else np.zeros((0, 6), np.float32))
        table.to_csv(out / f'{dataset}.csv', index=False)
        hours = table['length'].sum() * cfg['data']['grid_ms'] / 3.6e6 if len(table) else 0
        print(f'{dataset}: {table["take"].nunique() if len(table) else 0}/{len(takes)} takes, {len(table)} runs, '
              f'{hours:.1f} h; left out: {notes}', flush=True)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def load(cfg):
    """{dataset: (L, R, table)} from the cache."""
    out = {}
    root = resolve(cfg['paths']['corpus'])
    for dataset in cfg['corpus']['datasets']:
        z = np.load(root / f'{dataset}.npz')
        out[dataset] = (z['L'], z['R'], pd.read_csv(root / f'{dataset}.csv', dtype={'subject': str, 'take': str}))
    return out
