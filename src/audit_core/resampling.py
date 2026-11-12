"""Segment-local interpolation with explicit existing missing-sample policies.

No policy interpolates across a correction breakpoint. Later segments overwrite
earlier segments where they overlap, including missing values. A singleton is
retained only at its timestamp. These policies describe values used for display/validation, not fitting
or empirical reporting support.
"""

import numpy as np


def on_grid(values, times, segments, grid, *, missing='propagate'):
    """Place scalar or column-valued samples on another time grid.

    propagate: interpolate original values, including NaN neighbours.
    neighbors: interpolate finite values, but require both original neighbours;
        singletons support their timestamp only; all-missing segments retain NaN.
    bridge: as neighbors, permitting interpolation through missing samples.
    filled_neighbors: retained KEDL policy name, equivalent to neighbors now
        that no pre-fill step remains; all-missing segments stay NaN.
    """
    if missing not in ('propagate', 'neighbors', 'bridge', 'filled_neighbors'):
        raise ValueError(f'Unknown missing-sample policy: {missing}')
    values, times, grid = np.asarray(values), np.asarray(times), np.asarray(grid)
    out = np.full((len(grid),)+values.shape[1:], np.nan)
    for a, b in segments:
        if b <= a:
            continue
        t = times[a:b]
        eps = 32*np.finfo(float).eps*max(1., np.max(np.abs(t)))
        inside = np.flatnonzero((grid >= t[0]-eps) & (grid <= t[-1]+eps))
        query = np.clip(grid[inside], t[0], t[-1])
        out[inside] = np.nan  # ownership includes a later segment's missing values
        original_shape = values.shape[1:]
        columns = values[a:b].reshape(b-a, -1)
        placed = np.full((len(inside), columns.shape[1]), np.nan)
        for c, y in enumerate(columns.T):
            valid = np.isfinite(y)
            if not valid.any():
                continue
            if valid.sum() == 1:
                j = np.flatnonzero(valid)[0]
                exact = np.abs(query-t[j]) <= eps
                placed[exact, c] = y[j]
                continue
            if missing == 'propagate':
                placed[:, c] = np.interp(query, t, y)
            else:
                v = np.interp(query, t[valid], y[valid])
                supported = True if missing == 'bridge' else np.interp(query, t, valid.astype(float)) > 1-1e-9
                placed[:, c] = np.where(supported, v, np.nan)
        out[inside] = placed.reshape((len(inside),)+original_shape)
    return out


def interpolate(query, times, values):
    """Linear interpolation of a scalar or each column, holding recording ends."""
    if values.ndim == 1:
        return np.interp(query, times, values)
    return np.column_stack([np.interp(query, times, values[:, k]) for k in range(values.shape[1])])
