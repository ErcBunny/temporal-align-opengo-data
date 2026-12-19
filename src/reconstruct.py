"""Rebuild the time-aligned data of one take from the dataset's original files and its alignment file.

Standalone: Python 3 with NumPy and pandas (h5py for hgom's .go files); nothing else from the audit's code. It lives
at src/reconstruct.py in the repository and is not copied into the audit output; run it with an alignment file
(<dataset>_alignment.json) as ALIGNMENT_JSON. It is meant to be read as much as run: each dataset has one function,
rebuild_<dataset>(), that states which files it reads, how it puts their samples on frames and how it applies the
correction; the two shared steps are segment_times() and resample().

The audits share their OpenGo format and segment-interpolation helpers internally.
This script keeps its own implementations so a release has no repository-package
dependency; reconstruction tests check their frame grids and saved mappings together.

For the reference-based audits with segment mappings (castellaz, hgom, humaps, kedl, prism, underpressure, wgpd, step2motion, whip),
the model.breakpoint_search and model.fine_search descriptions and the breakpoints.min_common_s setting document
how the audit estimated its segments. Reconstruction applies the saved segment mappings; it does not rerun that search.
Per-segment rate_search records adaptive grid spacing, plateau sampling and the original frozen support box.
Breakpoint location diagnostics describe timing sensitivity with saved lines fixed;
they are advisory and do not change the saved segment mappings reconstructed here.
Learned-model preprocessing keeps separate left/right unavailable-sample masks;
this reconstruction reads and resamples the original channels independently.
These diagnostics and the rate-grid quality flag do not alter reconstruction: only the saved final mapping is applied.
model.measured_acc_signal records the shared measured-IMU acceleration method used to estimate those mappings
(offlineVQF world frame, Mahony world frame, or body-frame component filtering before the norm).
model.ncc_delta, when present, describes display-only gap interpolation and shading;
these diagnostic windows do not change the saved time mappings or missing-data reconstruction.
model.reference_interpolation describes direct native-grid cubic evaluation in offset/rate search and
peak margins (CPU and CUDA). Pair reports and candidate decisions query the same native coefficients;
dataset-specific inputs, masks and edge guards may differ. An alignment may also record
settings.correction.reference_upsample as estimator metadata. These estimator details do not
change the saved time mapping or this script's segment-local linear resampling of original sensor fields.
Take-level reporting and decision_metrics are descriptive metadata; reconstruction ignores their layout.
KEDL's LM-first/MM-fallback three-point foot frame (origin M) and HGOM's HEE/AJC/TOE frame (origin TOE)
use P = origin + R @ omc.foot_offset_m for optical acceleration. Their omc_point descriptions
are estimator metadata; reconstruction reads the saved maps and original sensor fields.
Triangle/step guards, temporally resolved HGOM dorsal polarity, geometric-median foot deglitching and
physical motion diagnostics accompany finite estimates; they do not transform the original reconstructed fields.
WHIP's held-out Hips Newton check also leaves its saved per-foot maps and raw-field reconstruction unchanged;
reconstruction does not read body-tracking data or require body mass for that check.
Reconstruction preserves the released sensor values and coordinates and applies the saved time mappings;
it does not estimate orientation and does not require VQF or AHRS.
rate_search.failures explains undefined midpoint/sub-grid evaluations and the retained valid grid. These fallbacks
also use the saved final offset_ms and rate_ppm; reconstruction never attempts to repeat the failed search.

    python src/reconstruct.py ALIGNMENT_JSON DATA_DIR TAKE [--recording NAME] [--out FILE.csv]
    python src/reconstruct.py ALIGNMENT_JSON --list            # the takes in the file

DATA_DIR is the dataset's own root, as downloaded and extracted (the alignment file's "sources" says where to get the
dataset, how to lay it out and what the authors' code is; none of it is needed here):

    prism          .../prism                    (subjNNN/takeNNN.pkl)
    castellaz      DATA_DIR                    (Subject*/raw/{PI,MVN,FS}/dataFiles; extracted Data/ root)
    whip           DATA_DIR                    (<sequence>/actions/<action>.tar; published data/ root)
    step2motion    .../step2motion              (<recording>/<take>.txt, same-name .json and .bvh)
    humaps         .../humaps                   (Pressure/, IMU/, Motion_Capture/)
    underpressure  .../underpressure            (S1-insoles/, S1-mocap-mvnx/, ...)
    wgpd           .../wgpd                     (the take's "file" is relative to it)
    kedl           .../Processed_data           (SubjNN/Insole, SubjNN/Xsens; Raw_data next to it for Subj05)
    hgom           .../researchdata             (PNN_S01/RAW_DATA)
    imbalansense   .../imbalansense             (raw_recordings/)
    wipperman      .../wipperman_digital_wearable_insole_ML (data/Moticon_timeseries/raw/*.txt)
    gaitvibe       .../GaitVibe                 (Stage 2_.../P<k>/Pressure Insole/<condition>.txt)

ImbalanSense, GaitVibe and Wipperman refinement diagnostics (initial_correction_ms, refinement_status, stride_ms,
rescue_status, rescue_vote_fraction, etc.) explain the search. Reconstruction applies only the final correction_rows,
including when it differs from the initial correction.

The output is one table on the reference clock's frames (time_s, or for hgom time_epoch_s on QTM's clock): every
column of every corrected stream, resampled within each of its segments (never across a breakpoint), empty where the
stream has no data. Before using it, read the alignment file's "coverage" (which streams are corrected, which are
not and why) and "caveats" (the takes to treat with care).

The correction (every dataset): a sample of a stream at frame i (t = i / fps) of segment j belongs at reference time
t' = t - offset_ms / 1000 - rate_ppm * 1e-6 * (t - centre_s) (rate_ppm 0 where null), plus a dataset's own origin
(hgom: insole_origin_s; kedl and step2motion: -delta_s). UnderPressure gives each segment's exact line instead (xsens_time_s).
Castellaz first places the Moticon rows on the native 100 Hz timestamp grid (missing rows stay NaN frames), then reproduces
the saved one-based author crop and linear drift and applies the per-foot insole correction to the Moticon columns and
the per-foot ForceShoe correction to both ForceShoe sensors' columns. The author-synchronized 100 Hz grid stays the
reference; ForceShoe is no longer left at a fixed placement.

Reporting and decision_metrics describe audit diagnostics. Reconstruction uses the original frame
grids and correction fields, and accepts releases with or without that metadata.
"""

import argparse
import json
import io
import tarfile
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------------------------------------------------
# The two shared steps
# ----------------------------------------------------------------------------------------------------------------------
def segment_times(segments, n, fps, origin=0.0):
    """Per frame of a stream (n frames at fps) its time on the reference clock (s) and its segment's index; NaN and
    -1 outside every segment. ``segments``: the alignment file's list for that stream."""
    t = np.arange(n) / fps
    out, seg = np.full(n, np.nan), np.full(n, -1)
    for k, s in enumerate(segments):
        a, b = int(s['start_frame']), min(int(s['end_frame']), n)
        line = s.get('xsens_time_s')
        if line:                                               # UnderPressure: the exact line per frame
            out[a:b] = line['intercept'] + line['per_frame'] * np.arange(a, b)
        else:
            rate = s['rate_ppm'] or 0.0
            out[a:b] = origin + t[a:b] - s['offset_ms'] / 1000 - rate * 1e-6 * (t[a:b] - s['centre_s'])
        seg[a:b] = k
    return out, seg


def resample(values, times, seg, grid, *, endpoint_tolerance=True, missing='neighbors'):
    """``values`` (frames, columns; NaN where a frame has no data) whose frames belong at ``times`` (segment_times())
    onto the reference times ``grid``: per column, linear interpolation within each segment only; NaN where no
    segment reaches, or next to a frame without data (nothing is made up across a gap). Where two segments reach the
    same times (a positive step), the later one wins. ``endpoint_tolerance=False`` selects strict interval
    bounds; ``missing='propagate'`` also preserves NaN neighbours and isolated exact knots, matching the
    shared audit warp's default endpoint tolerance. The default retains older releases' neighbour policy."""
    if missing not in ('neighbors', 'propagate'):
        raise ValueError('Unknown reconstruction missing-sample policy')
    values = np.asarray(values, np.float64).reshape(len(values), -1)
    out = np.full((len(grid), values.shape[1]), np.nan)
    for k in np.unique(seg[seg >= 0]):
        idx = np.flatnonzero(seg == k)
        tt = times[idx]
        # Origin/offset subtraction can put an endpoint a few ulps away from
        # its identical output-grid time. Include that sample without extrapolation.
        eps = 32 * np.finfo(float).eps * max(1.0, np.max(np.abs(tt))) if endpoint_tolerance else 0.
        inside = np.flatnonzero((grid >= tt[0] - eps) & (grid <= tt[-1] + eps))
        query = np.clip(grid[inside], tt[0], tt[-1])
        out[inside] = np.nan  # a later segment owns even its missing observations
        for c in range(values.shape[1]):
            v = values[idx, c]
            ok = np.isfinite(v)
            if not ok.any():
                continue
            if ok.sum() == 1:
                j = np.flatnonzero(ok)[0]
                exact = np.abs(query-tt[j]) <= eps
                out[inside[exact], c] = v[j]
                continue
            if missing == 'propagate':
                out[inside, c] = np.interp(query, tt, v)
                continue
            near = np.interp(query, tt, ok.astype(float)) > 1 - 1e-9
            out[inside[near], c] = np.interp(query[near], tt[ok], v[ok])
    return out


def resample_rotations(matrices, times, seg, grid):
    """Rotation matrices (frames, 3, 3) as resample(), each result made a rotation again (the nearest one, by SVD):
    fine between frames a few degrees apart."""
    m = resample(np.asarray(matrices).reshape(len(matrices), 9), times, seg, grid).reshape(-1, 3, 3)
    ok = np.isfinite(m).all(axis=(1, 2))
    u, _, vt = np.linalg.svd(m[ok])
    r = u @ vt
    r[np.linalg.det(r) < 0] *= -1
    m[ok] = r
    return m


def resample_quaternions(q, times, seg, grid):
    """Unit quaternions (frames, 4) as resample(), the sign of each made continuous first and the result
    normalized."""
    q = np.array(q, np.float64)
    flip = np.concatenate([[False], np.cumsum(np.einsum('ij,ij->i', q[1:], q[:-1]) < 0) % 2 == 1])
    q[flip] *= -1
    out = resample(q, times, seg, grid)
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def frames_by_time(time, fps):
    """The frame of each row of a uniform time column (round((time - time[0]) * fps)): rows missing from the file
    leave frames without data."""
    return np.rint((np.asarray(time, np.float64) - time[0]) * fps).astype(int)


def on_frames(frame, values):
    """``values`` (rows, columns) placed on their ``frame``s (NaN in frames no row lands on)."""
    out = np.full((int(frame[-1]) + 1,) + np.shape(values)[1:], np.nan)
    out[frame] = values
    return out


def nearest_on_grid(t, grid, half):
    """Per time of ``grid`` the index of the nearest of the increasing times ``t`` and whether it is within ``half``."""
    j = np.clip(np.searchsorted(t, grid), 1, len(t) - 1)
    j = np.where(np.abs(t[j - 1] - grid) < np.abs(t[j] - grid), j - 1, j)
    return j, np.abs(t[j] - grid) <= half


def columns(df, prefix):
    """The columns of ``df`` whose (stripped) name starts with ``prefix``."""
    return [c for c in df.columns if str(c).strip().startswith(prefix)]


def text_export(path):
    """A Moticon text export (OpenGo software): its '# time ...' header line names the tab-separated columns."""
    with open(path, encoding='utf-8') as f:
        header = next(line for line in f if line.startswith('# time'))[2:].rstrip('\r\n').split('\t')
    df = pd.read_csv(path, sep='\t', comment='#', header=None, index_col=False)
    df = df.iloc[:, :len(header)]
    df.columns = header[:df.shape[1]]
    return df


# ----------------------------------------------------------------------------------------------------------------------
# PRISM: the take pickle; OMC frames, t = frame / fps
# ----------------------------------------------------------------------------------------------------------------------
def rebuild_prism(align, data_dir, take, **_):
    """``data_dir``/<subj>/<take>.pkl. Every array of each pair's stream (align['streams'][pair]['applies_to'], e.g.
    imu/L_Foot and insole/L_Foot/force) shares the OMC's frames as released; each is resampled at its pair's
    corrected times onto the same frames (orientation matrices kept rotations, the contacts rounded back to 0 / 1)."""
    t = align['takes'][take]
    with open(Path(data_dir) / f'{take}.pkl', 'rb') as f:
        d = pickle.load(f)
    n, fps = t['n_frames'], t['fps']
    grid = np.arange(n) / fps
    out = {'time_s': grid}
    for pair, spec in align['streams'].items():
        p = t['pairs'][pair]
        times, seg = segment_times(p['segments'], n, fps)
        for path in spec['applies_to']:
            node = d
            for key in path.split('/'):
                node = node[key]
            arrays = node.items() if isinstance(node, dict) else [('', node)]
            for name, x in arrays:
                x = np.asarray(x)
                label = f'{path}/{name}' if name else path
                if x.ndim == 3 and x.shape[1:] == (3, 3):
                    y = resample_rotations(x, times, seg, grid).reshape(n, 9)
                elif x.dtype == bool:
                    y = np.round(resample(x.astype(float), times, seg, grid))
                else:
                    y = resample(x.reshape(n, -1), times, seg, grid)
                for c in range(y.shape[1]):
                    out[f'{label}[{c}]'] = y[:, c]
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------------------------------------------------
# CASTELLAZ: author crop/drift on the Moticon rows, then independent insole and ForceShoe corrections
# ----------------------------------------------------------------------------------------------------------------------
def rebuild_castellaz(align, data_dir, take, **kwargs):
    """Saved author insole placement plus per-foot insole and ForceShoe residual maps.

    Moticon rows are placed on the native 100 Hz timestamp grid before the saved
    one-based author crop and linear drift; missing timestamp rows stay NaN frames
    and are not interpolated or shifted.
    """
    t = align['takes'][take]
    path = Path(data_dir) / t['file']
    source = text_export(path)
    sync, fps, n = t['author_sync'], t['fps'], t['n_frames']
    grid = np.arange(n) / fps
    out = {'time_s': grid}
    delay = sync['insole']
    start = delay['initial_delay_frames'] - 1
    query = np.arange(n) / (1 + delay['final_shift_frames'] / (n - 1))
    stamp = source['time'].to_numpy(float)
    frame = frames_by_time(stamp, fps)
    if not len(frame) or (np.diff(frame) <= 0).any() or np.max(
            np.abs(stamp - stamp[0] - frame / fps)) > 1e-5:
        raise ValueError('Moticon timestamps must increase on a 100 Hz grid')
    for foot, side in (('L_Foot', 'left '), ('R_Foot', 'right ')):
        cols = columns(source, side)
        values = on_frames(frame, source[cols].to_numpy(float))
        raw = values[start:start + n]
        if len(raw) != n:
            raise ValueError('Author insole crop differs from the audited recording')
        baseline = np.column_stack([np.interp(query, np.arange(n), x, left=np.nan, right=np.nan)
                                    for x in raw.T])
        times, seg = segment_times(t['pairs'][foot]['segments'], n, fps)
        y = resample(baseline, times, seg, grid, missing='propagate')
        out.update({c: y[:, j] for j, c in enumerate(cols)})
    for foot in ('L_Foot', 'R_Foot'):
        corr = t['pairs'][f'{foot[0]}_ForceShoe']['segments']
        times, seg = segment_times(corr, n, fps)
        for serial in t['forceshoe_serials'][foot].values():
            table = pd.read_csv(path.parents[2] / 'FS/dataFiles' / (serial + '.txt'),
                                sep='\t', comment='/', index_col=False)
            counter = table.Counter.to_numpy(np.int64)
            step = np.diff(counter) % 65536
            if (step == 0).any() or (step > 32768).any():
                raise ValueError('Invalid ForceShoe packet counter')
            frame = np.r_[0, np.cumsum(step)]
            cols = [c for c in table if not c.startswith('Unnamed') and c != 'Counter']
            x = np.full((int(frame[-1]) + 1, len(cols)), np.nan)
            x[frame] = table[cols].to_numpy(float)
            if len(x) != n:
                raise ValueError('ForceShoe frame grid differs from the audited recording')
            y = resample(x, times, seg, grid, missing='propagate')
            out.update({f'ForceShoe/{serial}/{c}': y[:, j] for j, c in enumerate(cols)})
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------------------------------------------------
# STEP2MOTION: native OpenGo timestamps, onto the BVH frame grid
# ----------------------------------------------------------------------------------------------------------------------
def rebuild_step2motion(align, data_dir, take, **_):
    """Read the take's TXT; JSON/header origin and BVH grid are saved in the alignment.

    All left/right sampled columns retain their exported units and coordinates.
    Reinsert missing 100 Hz timestamps, apply each foot's segments, subtract the
    exact delta_s and interpolate onto native BVH frames without crossing gaps or
    breakpoints. No BVH parser, author code or orientation dependency is required.
    The audit's three-point acceleration offset is used only when estimating the
    saved maps; rebuilding sampled insole fields does not recompute that reference.
    """
    t = align['takes'][take]
    df = text_export(Path(data_dir) / t['file'])
    frame = frames_by_time(df['time'], t['fps'])
    grid = np.arange(t['n_frames_reference']) / t['reference_fps']
    out = {'time_s': grid}
    for foot, side in (('L_Foot', 'left '), ('R_Foot', 'right ')):
        cols = columns(df, side)
        x = on_frames(frame, df[cols].to_numpy(np.float64))
        times, seg = segment_times(t['pairs'][foot]['segments'], len(x), t['fps'], origin=-t['delta_s'])
        y = resample(x, times, seg, grid)
        out.update({c: y[:, k] for k, c in enumerate(cols)})
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------------------------------------------------
# WHIP: published action archives on a common 30 Hz motion/insole grid
# ----------------------------------------------------------------------------------------------------------------------
def rebuild_whip(align, data_dir, take, **_):
    """Read only the trusted release's insole NPZ object dictionaries, without extracting TARs.

    Every sampled field follows its own foot's saved segments on the published
    motion grid. Preserve released units/coordinates, missing values and segment
    boundaries. This does not reconstruct unavailable native sensor timestamps.
    """
    t = align['takes'][take]
    with tarfile.open(Path(data_dir) / t['file']) as archive:
        with np.load(io.BytesIO(archive.extractfile('insoles/readings.npz').read()), allow_pickle=True) as source:
            insoles = {side: source[side].item() for side in ('left', 'right')}
    n, fps = t['n_frames'], t['fps']
    grid = np.arange(n) / fps
    out = {'time_s': grid}
    for foot, side in (('L_Foot', 'left'), ('R_Foot', 'right')):
        times, seg = segment_times(t['pairs'][foot]['segments'], n, fps)
        for key, values in insoles[side].items():
            x = np.asarray(values, dtype=float).reshape(n, -1)
            y = resample(x, times, seg, grid)
            out.update({f'{side}/{key}[{c}]': y[:, c] for c in range(y.shape[1])})
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------------------------------------------------
# HUMAPS-4D: the CSV exports; OMC frames at 120 Hz
# ----------------------------------------------------------------------------------------------------------------------
def rebuild_humaps(align, data_dir, take, **_):
    """``data_dir``/Pressure/<subj>/<seq>/insoles.csv (';'): its rows placed on a 10 ms grid by the Time column (some
    takes drop samples: those frames have no data); each foot's columns ('left ...', 'right ...') by its own
    correction. ``data_dir``/IMU/<subj>/<seq>/imu.csv (';'): its rows are the frames (148.148 Hz); each corrected
    Delsys site's columns ('<site> ACC/GYRO ...') by its correction. Onto the OMC frames, (Frame - 1) / 120. A
    pair without segments for this take has no data here."""
    t = align['takes'][take]
    subj, seq = take.split('/')
    grid = np.arange(t['n_frames_omc']) / t['fps']['omc']
    out = {'time_s': grid}
    ins = pd.read_csv(Path(data_dir) / 'Pressure' / subj / seq / 'insoles.csv', sep=';')
    frame = frames_by_time(ins['Time'], t['fps']['insole'])
    imu = None
    for pair, p in t['pairs'].items():
        if pair in ('L_Foot', 'R_Foot'):
            cols = columns(ins, 'left ' if pair == 'L_Foot' else 'right ')
            x = on_frames(frame, ins[cols].to_numpy(np.float64))
        else:
            if imu is None:
                imu = pd.read_csv(Path(data_dir) / 'IMU' / subj / seq / 'imu.csv', sep=';')
            cols = columns(imu, pair + ' ')
            x = imu[cols].to_numpy(np.float64)
        times, seg = segment_times(p['segments'], len(x), p['fps'])
        y = resample(x, times, seg, grid)
        out.update({str(c).strip(): y[:, k] for k, c in enumerate(cols)})
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------------------------------------------------
# UnderPressure: the Moticon text export on its repaired axis; Xsens frames
# ----------------------------------------------------------------------------------------------------------------------
def rebuild_underpressure(align, data_dir, take, **_):
    """``data_dir``/<subj>-insoles/<subj>/moticon.txt/<take>.txt: each row at frame round((time - time[0]) * fps_insole)
    (the rows the file misses come back as frames without data; the official parser closes them up, which is a bug).
    Each foot's columns ('left ...', 'right ...') at Xsens time by its segments' exact lines (xsens_time_s), onto the
    Xsens frames (frame / fps_xsens, from the MVNX's first normal frame). Original missing cells stay NaN;
    the audit's imu_data mask and ncc_delta.max_gap_s govern its diagnostic only, not reconstruction."""
    t = align['takes'][take]
    subj, name = take.split('/')
    df = text_export(Path(data_dir) / f'{subj}-insoles' / subj / 'moticon.txt' / f'{name}.txt')
    frame = frames_by_time(df['time'], t['fps_insole'])
    grid = np.arange(t['n_frames_xsens']) / t['fps_xsens']
    out = {'time_s': grid}
    for foot, side in (('L_Foot', 'left '), ('R_Foot', 'right ')):
        cols = columns(df, side)
        x = on_frames(frame, df[cols].to_numpy(np.float64))
        times, seg = segment_times(t['feet'][foot]['segments'], len(x), t['fps_insole'])
        y = resample(x, times, seg, grid)
        out.update({c: y[:, k] for k, c in enumerate(cols)})
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------------------------------------------------
# WearGait-PD: the take CSV, every stream on its rows (100 Hz); the Xsens is the reference
# ----------------------------------------------------------------------------------------------------------------------
WGPD_INSOLE = {'L_Foot': 'L', 'R_Foot': 'R'}


def rebuild_wgpd(align, data_dir, take, **_):
    """``data_dir``/<the take's file>: each foot's insole columns (L/Rinsole:Acc/Gyr_*, L/RPressure1..16,
    L/RTotalForce, L/RCoP_X/Y; empty rows are dropped samples) by its correction onto the CSV's rows, t = row / 100;
    the Xsens and walkway columns stay as they are. A foot without segments is copied as released."""
    t = align['takes'][take]
    df = pd.read_csv(Path(data_dir) / t['file'], low_memory=False)
    n = t['n_frames']
    grid = np.arange(n) / 100.0
    out = {'time_s': grid}
    for foot, s in WGPD_INSOLE.items():
        cols = [c for c in df.columns if re.match(rf'{s}(insole:|Pressure\d|TotalForce|CoP_)', c)]
        x = df[cols].apply(pd.to_numeric, errors='coerce').to_numpy(np.float64)
        f = t['feet'][foot]
        if 'segments' in f:
            times, seg = segment_times(f['segments'], n, 100.0)
            x = resample(x, times, seg, grid)
        out.update({c: x[:, k] for k, c in enumerate(cols)})
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------------------------------------------------
# KEDL: the insole text file and the MVNX; QTM frames at 128 Hz
# ----------------------------------------------------------------------------------------------------------------------
def kedl_insole(path):
    """The insole text file: a header row, then a row per sample of one foot (time in ms of that insole's own counter,
    side 0 left / 1 right, the rest). Per foot (columns, values on its 100 Hz grid): frame i at its first time stamp +
    10 i ms holds the sample nearest it within half a frame (none: no data)."""
    names = open(path, encoding='utf-8').readline().split()
    a = np.loadtxt(path, skiprows=1)
    out = {}
    for foot, side in (('L_Foot', 0), ('R_Foot', 1)):
        r = a[a[:, 1] == side]
        ms = r[:, 0] - r[0, 0]
        grid = np.arange(int(np.floor(ms[-1] / 10)) + 1) * 10.0
        j, held = nearest_on_grid(ms, grid, 5.0)
        out[foot] = (names[2:], np.where(held[:, None], r[j, 2:], np.nan))
    return out


def kedl_mvnx(path):
    """The MVNX: its sensors and per normal frame (240 Hz, numbered 0, 1, ...) each sensor's orientation (w, x, y, z)."""
    text = Path(path).read_text(encoding='utf-8')
    sensors = re.findall(r'<sensor label="([^"]+)"/>', text)
    frames = re.findall(r'<frame time="\d+" index="(\d+)" type="normal"[^>]*>.*?<sensorOrientation>([^<]*)'
                        r'</sensorOrientation>', text, re.S)
    q = np.array(' '.join(f[1] for f in frames).split(), np.float64).reshape(len(frames), len(sensors), 4)
    return sensors, q


def rebuild_kedl(align, data_dir, take, **_):
    """``data_dir``/<subj>/Insole/<trial>.txt (else ../Raw_data/<subj>/Insole*/<trial>.txt): each foot on its own
    100 Hz grid (kedl_insole()), corrected and placed on QTM by q = t' - delta_s. ``data_dir``/<subj>/Xsens/
    <trial>.mvnx: every sensor's orientation by the suit's one correction, q = t' - delta_s (t = k / 240). Onto the
    QTM frames, q = frame / 128."""
    t = align['takes'][take]
    subj, trial = take.split('/')
    root = Path(data_dir) / subj
    path = root / 'Insole' / f'{trial}.txt'
    if not path.exists():
        path = next(iter(sorted((Path(data_dir).parent / 'Raw_data' / subj).glob(f'Insole*/{trial}.txt'))), path)
    grid = np.arange(t['n_qtm_frames']) / 128.0
    out = {'time_s': grid}
    feet = kedl_insole(path)
    for foot, f in t['feet'].items():
        if not f:
            continue
        cols, x = feet[foot]
        times, seg = segment_times(f['segments'], len(x), f['fps'], origin=-f['delta_s'])
        y = resample(x, times, seg, grid)
        out.update({f'{foot} {c}': y[:, k] for k, c in enumerate(cols)})
    suit = t['xsens'] and t['xsens']['suit']
    mvnx = root / 'Xsens' / f'{trial}.mvnx'
    if not mvnx.exists():
        mvnx = next((p for p in (root/'Xsens').glob('*.mvnx') if p.name.lower() == mvnx.name.lower()), mvnx)
    if suit and mvnx.exists():
        sensors, q = kedl_mvnx(mvnx)
        times, seg = segment_times(suit['segments'], len(q), suit['fps'], origin=-suit['delta_s'])
        for k, name in enumerate(sensors):
            y = resample_quaternions(q[:, k], times, seg, grid)
            out.update({f'Xsens {name} q{c}': y[:, i] for i, c in enumerate('wxyz')})
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------------------------------------------------
# hgom (Grouvel 2023): the Physilogs' .BIN, the insoles' .go; QTM's clock (epoch s)
# ----------------------------------------------------------------------------------------------------------------------
def read_physilog(path, acc_lsb_per_g, gyro_lsb_per_dps):
    """A Physilog 6S .BIN (GaitUp's format, not published; decoded from the files): a 512-byte header, then 8-byte
    records: type, tick offset, three big-endian int16. Each 512-byte block opens with a type-0 record whose last
    4 bytes (big-endian) are the block's 512 Hz tick count; a sample's tick is that plus its record's tick offset.
    Acc (type 0x13) and gyro (0x14) come every 2 ticks (256 Hz). Returns the own time s of each 256 Hz frame (from the
    first acc sample, s = (tick - first) / 512), acc (g) and gyro (deg/s) on those frames (NaN where none; nominal
    scales: the header's calibration is not decoded)."""
    b = np.fromfile(path, dtype=np.uint8)
    rec = b[0x200:0x200 + ((len(b) - 0x200) // 8) * 8].reshape(-1, 8)
    tag = rec[:, 0]
    heads = np.flatnonzero(tag == 0)
    block = rec[heads, 4:8].astype(np.int64) @ np.array([1 << 24, 1 << 16, 1 << 8, 1])
    tick = block[np.searchsorted(heads, np.arange(len(tag)), side='right') - 1] + rec[:, 1]
    values = rec[:, 2:].copy().view('>i2').reshape(-1, 3).astype(np.float64)
    first = int(tick[tag == 0x13][0])
    n = int((tick[tag == 0x13][-1] - first) // 2) + 1
    out = {}
    for name, typ, scale in (('acc', 0x13, acc_lsb_per_g), ('gyr', 0x14, gyro_lsb_per_dps)):
        k = (tick[tag == typ] - first) // 2
        ok = (k >= 0) & (k < n)
        arr = np.full((n, 3), np.nan)
        arr[k[ok]] = values[tag == typ][ok] / scale
        out[name] = arr
    return np.arange(n) / 256.0, out['acc'], out['gyr']


def go_insole(path, side):
    """A .go (Moticon's HDF5) foot: its samples' times (s since the epoch: start_time, a pickled integer in ms, plus
    the time column in ms) and its columns (every per-sample dataset but time)."""
    import h5py
    with h5py.File(path, 'r') as f:
        g = f[next(k for k in f.keys() if k != '__video__')]['data'][side]
        start = int(re.search(rb'-?\d+', g.attrs['start_time'])[0])
        t = start / 1000 + g['time'][:].astype(np.float64) / 1000
        names = sorted((k for k in g.keys() if k != 'time'), key=lambda k: (re.sub(r'\[\d+\]', '', k),
                                                                           int(re.sub(r'\D', '', k) or 0)))
        return t, names, np.column_stack([g[k][:].astype(np.float64) for k in names])


def rebuild_hgom(align, data_dir, take, recording=None, **_):
    """Session ``take`` (e.g. P02/S01), ``data_dir``/P02_S01/RAW_DATA. Every stream to the master Physilog's clock m (s
    from master.start_s), then to QTM's (epoch s) by the QTM line: q = master.start_s + m - d(m) / 1000, d(m) =
    offset_ms + rate_ppm * 1e-3 * (m - centre_s). Physilog: m = a + b * s (its sync line). Insole: on its 100 Hz grid,
    frame i at T0_s + i / 100 the sample nearest within half a frame; m = insole_origin_s + t' (its correction). Onto
    ``recording``'s frames (q = start_s + (crop_frame + k) / 100), or without one a 100 Hz grid of QTM's clock over
    the insoles. Without a QTM line the session stays on the master clock (time_master_s)."""
    t = align['takes'][take]
    raw = Path(data_dir) / take.replace('/', '_') / 'RAW_DATA'
    line, start = t['qtm_line'], t['master']['start_s']
    to_q = (lambda m: start + m - (line['offset_ms'] + line['rate_ppm'] * 1e-3 * (m - line['centre_s'])) / 1000) \
        if line else (lambda m: m)
    streams = []
    for foot, p in t['pairs'].items():
        ts, names, x = go_insole(raw / p['file'], {'L_Foot': 'left', 'R_Foot': 'right'}[foot])
        frames = p['T0_s'] + np.arange(p['n_frames']) / p['fps']
        j, held = nearest_on_grid(ts, frames, 0.5 / p['fps'])
        times, seg = segment_times(p['segments'], p['n_frames'], p['fps'], origin=p['insole_origin_s'])
        streams.append((f'{foot} ', names, np.where(held[:, None], x[j], np.nan), to_q(times), seg))
    sc = align['settings']['physilog']
    for site, v in t['physilogs'].items():
        s, acc, gyr = read_physilog(raw / v['file'], sc['acc_lsb_per_g'], sc['gyro_lsb_per_dps'])
        streams.append((f'{site} ', ['acc[0]', 'acc[1]', 'acc[2]', 'gyr[0]', 'gyr[1]', 'gyr[2]'],
                        np.column_stack([acc, gyr]), to_q(v['a'] + v['b'] * s), np.zeros(len(s), int)))
    if recording:
        r = next(r for r in t['recordings'] if r['name'] == recording)
        if r['crop_frame'] is None:
            raise SystemExit(f'{take} {recording}: its crop start is not known (see caveats)')
        grid = r['start_s'] + (r['crop_frame'] + np.arange(r['frames'])) / 100.0
    else:
        ends = [(np.nanmin(q), np.nanmax(q)) for name, _, _, q, _ in streams if name in ('L_Foot ', 'R_Foot ')]
        if not ends:
            ends = [(float(np.nanmin(q)), float(np.nanmax(q))) for _, _, _, q, _ in streams
                    if np.isfinite(q).any()]
        if not ends:
            raise ValueError(f'{take}: no stream has finite times for a reconstruction grid')
        lo, hi = min(e[0] for e in ends), max(e[1] for e in ends)
        grid = np.arange(np.ceil(lo * 100), np.floor(hi * 100) + 1) / 100.0
    out = {'time_epoch_s' if line else 'time_master_s': grid}
    for prefix, names, x, q, seg in streams:
        y = resample(x, q, seg, grid)
        out.update({prefix + c: y[:, k] for k, c in enumerate(names)})
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------------------------------------------------
# ImbalanSense: the right foot moved by whole 10 ms rows against the left
# ----------------------------------------------------------------------------------------------------------------------
def rebuild_imbalansense(align, data_dir, take, **_):
    """``data_dir``/raw_recordings/<recording>.txt: the left foot's observations stay at their exported times.
    ``grid_version >= 2`` restores omitted timestamps on the complete 10 ms grid before moving right-foot
    columns by correction_rows c. Corrected frame i holds grid frame i+c. Unversioned files shift exported rows."""
    t = align['takes'][take]
    if t.get('grid_version', 1) >= 2:
        document = dict(align, takes=dict(align['takes']))
        document['takes'][take] = dict(t, file=f'raw_recordings/{take}.txt')
        return rebuild_gaitvibe(document, data_dir, take)
    df = text_export(Path(data_dir) / 'raw_recordings' / f'{take}.txt')
    c = t['correction_rows'] or 0
    right = columns(df, 'right ')
    x = df[right].to_numpy(np.float64)
    y = np.full_like(x, np.nan)
    if abs(c) >= len(x):
        pass
    elif c >= 0:
        y[:len(x) - c] = x[c:]
    else:
        y[-c:] = x[:len(x) + c]
    out = df.copy()
    out[right] = y
    return out


# ----------------------------------------------------------------------------------------------------------------------
# GaitVibe / Wipperman: the right insole moved by whole 10 ms frames against the left
# ----------------------------------------------------------------------------------------------------------------------
def rebuild_gaitvibe(align, data_dir, take, **_):
    """``data_dir``/<the take's file> (GaitVibe or Wipperman OpenGo text export): the left insole as exported; the right
    insole's columns moved by correction_rows c. Omitted timestamps are reinserted as NaN frames before shifting:
    corrected frame i holds right frame i + c on this complete 10 ms grid (empty beyond the export).
    The output can have more rows than the export. Column kinds distinguish sampled values,
    discrete stream-bound event codes, event timestamp values (seconds) and global annotations.
    Codes move by exact rows; timestamp values additionally receive the time correction.
    Untyped files exclude the right-steps column and otherwise use the same time-grid reconstruction."""
    t = align['takes'][take]
    df = text_export(Path(data_dir) / t['file'])
    frame = frames_by_time(df['time'], 100.0)
    if frame[-1] + 1 != len(df):
        origin = float(df['time'].iloc[0])
        df.index = frame
        df = df.reindex(np.arange(frame[-1] + 1)).reset_index(drop=True)
        df['time'] = origin + np.arange(len(df)) / 100.0
    c = t['correction_rows'] or 0
    kinds = t.get('column_kinds')
    if kinds is not None:
        allowed = {'sampled', 'event_code_tied_to_stream', 'event_timestamp_tied_to_stream', 'global_annotation'}
        if any(str(col) not in kinds or kinds[str(col)] not in allowed for col in columns(df, 'right ')):
            raise ValueError('Missing or unsupported right-column kind')
    right = [col for col in columns(df, 'right ')
             if (kinds[str(col)] != 'global_annotation' if kinds is not None
                 else not str(col).strip().startswith('right steps'))]
    x = df[right].to_numpy(np.float64)
    y = np.full_like(x, np.nan)
    if abs(c) >= len(x):
        pass
    elif c >= 0:
        y[:len(x) - c] = x[c:]
    else:
        y[-c:] = x[:len(x) + c]
    out = df.copy()
    out[right] = y
    if kinds is not None:
        for col in right:
            if kinds[str(col)] == 'event_timestamp_tied_to_stream':
                out[col] -= c/100.
    return out


# ----------------------------------------------------------------------------------------------------------------------
REBUILD = dict(castellaz=rebuild_castellaz, whip=rebuild_whip, step2motion=rebuild_step2motion, prism=rebuild_prism, humaps=rebuild_humaps, underpressure=rebuild_underpressure, wgpd=rebuild_wgpd,
               kedl=rebuild_kedl, hgom=rebuild_hgom, imbalansense=rebuild_imbalansense,
               gaitvibe=rebuild_gaitvibe, wipperman=rebuild_gaitvibe)


def dataset_of(path):
    """The dataset an alignment file is of, by its name (<dataset>_alignment.json)."""
    name = Path(path).name.split('_alignment')[0]
    if name not in REBUILD:
        raise SystemExit(f'{path}: not one of {sorted(REBUILD)} (<dataset>_alignment.json)')
    return name


def rebuild(alignment, data_dir, take, recording=None):
    """The take's corrected data (a DataFrame) from the alignment file at ``alignment`` and the dataset at
    ``data_dir``."""
    align = json.loads(Path(alignment).read_text(encoding='utf-8'))
    if take not in align['takes']:
        raise SystemExit(f'{take}: not in {alignment} (--list shows the takes)')
    grid_version = align['takes'][take].get('grid_version', 1)
    if type(grid_version) is not int or grid_version not in (1, 2):
        raise ValueError(f'Unsupported grid_version: {grid_version!r}')
    return REBUILD[dataset_of(alignment)](align, Path(data_dir), take, recording=recording)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('alignment', help='<dataset>_alignment.json')
    p.add_argument('data_dir', nargs='?', help="the dataset's root, as downloaded and extracted")
    p.add_argument('take', nargs='?', help='a take (session, recording) as keyed in the alignment file')
    p.add_argument('--recording', help='hgom: the QTM recording whose frames to resample onto')
    p.add_argument('--out', help='write the table here (CSV); default: print a summary')
    p.add_argument('--list', action='store_true', help='list the takes in the alignment file')
    a = p.parse_args(argv)
    if a.list:
        print('\n'.join(json.loads(Path(a.alignment).read_text(encoding='utf-8'))['takes']))
        return
    if not (a.data_dir and a.take):
        p.error('give DATA_DIR and TAKE (or --list)')
    df = rebuild(a.alignment, a.data_dir, a.take, a.recording)
    if a.out:
        df.to_csv(a.out, index=False)
        print(f'{a.out}: {len(df)} rows, {df.shape[1]} columns')
    else:
        print(df.describe().T.to_string(max_rows=40))


if __name__ == '__main__':
    sys.exit(main())
