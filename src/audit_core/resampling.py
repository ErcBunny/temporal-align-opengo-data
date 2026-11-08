"""Segment-local interpolation with explicit existing missing-sample policies.

No policy interpolates across a correction breakpoint. Later segments overwrite
earlier segments where they overlap; a segment without the required samples is
skipped. These policies describe values used for display/validation, not fitting
or empirical reporting support.
"""

import numpy as np


def on_grid(values, times, segments, grid, *, missing='propagate'):
    """Place scalar or column-valued samples on another time grid.

    propagate: interpolate original values, including NaN neighbours.
    neighbors: interpolate finite values, but require both original neighbours;
        fewer than two finite samples leave the previous output untouched.
    bridge: as neighbors, permitting interpolation through missing samples.
    filled_neighbors: fill each segment first, then mask missing neighbours;
        retains the KEDL filter-input policy, including all-missing errors.
    """
    if missing not in ('propagate', 'neighbors', 'bridge', 'filled_neighbors'):
        raise ValueError(f'Unknown missing-sample policy: {missing}')
    values, times, grid = np.asarray(values), np.asarray(times), np.asarray(grid)
    out = np.full((len(grid),) + values.shape[1:], np.nan)
    for a, b in segments:
        inside = (grid >= times[a]) & (grid <= times[b - 1])
        y, t = values[a:b], times[a:b]
        if missing == 'propagate':
            out[inside] = interpolate(grid[inside], t, y)
            continue
        if y.ndim != 1:
            raise ValueError('Missing-sample policies require a scalar series')
        valid = np.isfinite(y)
        if missing == 'filled_neighbors':
            from .sigproc import bridge_gaps
            v = np.interp(grid[inside], t, bridge_gaps(y))
        else:
            if valid.sum() < 2:
                continue
            v = np.interp(grid[inside], t[valid], y[valid])
        supported = True if missing == 'bridge' else np.interp(grid[inside], t, valid.astype(float)) > 1 - 1e-9
        out[inside] = np.where(supported, v, np.nan)
    return out


def interpolate(query, times, values):
    """Linear interpolation of a scalar or each column, holding recording ends."""
    if values.ndim == 1:
        return np.interp(query, times, values)
    return np.column_stack([np.interp(query, times, values[:, k]) for k in range(values.shape[1])])
