"""Translation of the release's resample_data.m and synchronize_data.m.

Preserve the MATLAB one-based crop (Init, not Init+1), unequal terminal
finddelay inputs, Moticon timestamp-grid gaps (missing rows stay NaN frames,
not interpolated), and interp1 time-warp direction.
Finddelay maximizes absolute uncentered cross-correlation, with global energy
normalization; it is not Pearson NCC. ForceShoe is the fixed reference clock.
"""

import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import correlate, resample_poly


def fill_columns(values):
    """Author interpolateNaNs: linear interpolation/extrapolation of each column."""
    x = np.asarray(values, float)
    shape = x.shape
    out = x.reshape(len(x), -1).copy()
    rows = np.arange(len(out))
    for j in range(out.shape[1]):
        ok = np.isfinite(out[:, j])
        if ok.all() or not ok.any():
            continue
        if ok.sum() == 1:
            raise ValueError('Author interpolation needs at least two finite observations')
        out[:, j] = interp1d(rows[ok], out[ok, j], bounds_error=False, fill_value='extrapolate')(rows)
    return out.reshape(shape)


def finddelay(reference, signal):
    """MATLAB finddelay(x,y), default full lag range, including tie convention.

    https://www.mathworks.com/help/signal/ref/finddelay.html
    Zero-pad unequal lengths to MATLAB's symmetric default lag range. Coefficient
    peaks below 1e-8 are treated as FFT roundoff, as in MATLAB's legacy finddelay.
    Ties choose smallest absolute delay, preferring positive delay.
    """
    a, b = (np.asarray(x, float).ravel() for x in (reference, signal))
    if not len(a) or not len(b) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Author finddelay requires finite nonempty inputs')
    # Scale before taking norms to avoid overflow/underflow in coefficient NCC.
    aa, bb = np.max(np.abs(a)), np.max(np.abs(b))
    if aa == 0 or bb == 0:
        return 0
    a, b = a/aa, b/bb
    a, b = a/np.linalg.norm(a), b/np.linalg.norm(b)
    n = max(len(a), len(b))
    scores = np.abs(correlate(np.pad(a, (0, n-len(a))), np.pad(b, (0, n-len(b))),
                             mode='full', method='fft'))
    if scores.max() < 1e-8:
        return 0
    delays = -np.arange(-n+1, n)
    candidates = np.flatnonzero(np.isclose(scores, scores.max(), rtol=1e-13, atol=0))
    k = min(candidates, key=lambda j: (abs(delays[j]), -delays[j]))
    return int(delays[k])


def resample_mvn(values, original_fps):
    """MATLAB default rational resample to 100 Hz, Kaiser beta=5, n=10.

    The default odd FIR has 2*10*max(p,q)+1 taps; resample_poly uses the
    corresponding unity-DC Kaiser-windowed sinc and compensates its group delay.
    https://www.mathworks.com/help/signal/ref/resample.html
    """
    if original_fps != 120:
        raise ValueError('The author resample_data.m requires MVN at 120 Hz')
    return resample_poly(np.asarray(values, float), 5, 6, axis=0, window=('kaiser', 5.))


def delays(reference, signal):
    """The exact two calls and inclusive MATLAB indices in synchronize_data.m."""
    n = len(reference)
    first, last = int(np.floor(.1*n + .5)), int(np.floor(.9*n + .5))
    initial = finddelay(reference[:first], signal[:first])
    if initial < 1 or initial + n - 1 > len(signal):
        raise ValueError('Author one-based crop is outside the source recording')
    # MATLAB: y(Init+window_final : NN+Init-1), one sample shorter than x tail.
    final = -finddelay(reference[last-1:], signal[initial+last-1:n+initial-1])
    return dict(initial_delay_frames=initial, final_shift_frames=final,
                window_initial_frame_1based=first, window_final_frame_1based=last)


def queries(n, final_shift):
    """Source indices queried by interp1(t1+linspace(0,Final,N), x, t1)."""
    scale = 1 + final_shift / (n-1)
    if scale <= 0:
        raise ValueError('Non-monotone author time warp')
    return np.arange(n) / scale


def apply(values, n, synchronization, *, observed=False):
    """Crop and linearly warp the author placement; optionally restore observations.

    The source is on the native 100 Hz Moticon timestamp grid, so missing rows are
    NaN frames and later rows keep their timestamps. Processing values use the
    author's endpoint extrapolation and linear gap fill for filtering only.
    Observed outputs preserve gaps: they exclude extrapolated queries, missing
    frames and both neighbors of any missing source cell.
    """
    initial = synchronization['initial_delay_frames']
    source = np.asarray(values, float)
    x = source[initial-1:initial+n-1]
    if len(x) != n:
        raise ValueError('Author crop must have exactly NN rows')
    q = queries(n, synchronization['final_shift_frames'])
    y = interp1d(np.arange(n), fill_columns(source)[initial-1:initial+n-1], axis=0,
                 bounds_error=False, fill_value='extrapolate')(q)
    if observed:
        lo, hi = np.floor(q).astype(int), np.ceil(q).astype(int)
        inside = (lo >= 0) & (hi < n)
        finite = np.isfinite(x)
        valid = finite[np.clip(lo, 0, n-1)] & finite[np.clip(hi, 0, n-1)]
        valid &= inside.reshape((-1,) + (1,)*(x.ndim-1))
        y[~valid] = np.nan
    return y


def synchronize(data):
    """Return the author-synchronized streams on the fixed ForceShoe 100 Hz grid."""
    from .data import SHOES
    shoes, motion, insoles = data['shoes'], data['motion'], data['insoles_rows']
    n = shoes['n_frames']
    if shoes['missing_rows']:
        raise ValueError('Author ForceShoe row grid assumes no dropped counters')
    left = [shoes['sensors'][serial] for serial in SHOES['L_Foot']]
    fs_force = sum(s['force'] for s in left)
    fs_acc = np.linalg.norm(sum(s['acc'] for s in left), axis=1)
    pi = delays(fs_force, fill_columns(insoles['L_Foot']['force']))
    freeacc = resample_mvn(motion['left_sensor_free_acc'], motion['fps'])
    mv = delays(fs_acc, np.linalg.norm(freeacc, axis=1))
    metadata = dict(method='author_synchronize_data', reference_clock='ForceShoe', fps=100.,
        n_frames=n, insole=pi, mvn=mv,
        insole_input_grid='native 100 Hz timestamp grid; missing rows reinserted as NaN frames',
        right_force_offset_n=data['right_force_offset_n'],
        force_validation_independent=False,
        force_validation_note='The author baseline uses left-foot Moticon/ForceShoe force to synchronize both insoles; force validation is conditional on that baseline.')
    synchronized = {}
    for foot, ins in insoles.items():
        values = apply(ins['values'], n, pi, observed=True)
        processing = apply(ins['values'], n, pi)
        cols = ins['columns']
        side = 'left' if foot == 'L_Foot' else 'right'
        get = lambda names, x=values: x[:, [cols.index(side+' '+c) for c in names]]
        synchronized[foot] = dict(columns=cols, values=values,
            acc=get([f'acceleration {a}[g]' for a in 'XYZ']), gyr=get([f'angular {a}[dps]' for a in 'XYZ']),
            force=get(['total force[N]'])[:, 0],
            processing_acc=get([f'acceleration {a}[g]' for a in 'XYZ'], processing),
            processing_gyr=get([f'angular {a}[dps]' for a in 'XYZ'], processing))
    reference = {k: apply(resample_mvn(motion[k], motion['fps']), n, mv)
                 for k in ('position', 'quaternion', 'com')}
    reference['fps'] = 100.
    reference['observed'] = (queries(n, mv['final_shift_frames']) >= 0) & (queries(n, mv['final_shift_frames']) <= n-1)
    return synchronized, reference, metadata
