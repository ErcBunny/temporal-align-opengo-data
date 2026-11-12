"""Frozen channel transforms computed from original observations on each source grid."""

import numpy as np


def statistics(values, valid=None):
    values = np.asarray(values, dtype=float)
    keep = np.isfinite(values).all(axis=tuple(range(1, values.ndim)))
    if valid is not None:
        keep &= np.asarray(valid, bool)
    sample = values[keep]
    # Trailing axes are one physical vector's components, not separate
    # channels: mean is per component, and one RMS scale preserves the
    # vector's relative axis weights when it is standardized.
    mean = (sample.mean(axis=0).tolist() if values.ndim > 1 else float(sample.mean())) if len(sample) else None
    std = float(np.sqrt(np.mean(sample.var(axis=0)))) if len(sample) else None
    if len(sample) and (np.max(sample, axis=0) == np.min(sample, axis=0)).all():
        std = 0.
    return dict(mean=mean, std=std, count=int(keep.sum()),
                cohort_runs=_runs(keep),
                status='ok' if std is not None and std > 0 else 'cannot_normalize')


def _runs(keep):
    d = np.diff(np.r_[False, keep, False].astype(int))
    return [[int(a), int(b)] for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))]


def normalize(shown, sensor, reference, names, *, sensor_valid=None, reference_valid=None,
              unit_channel='acc', raw_single=False):
    """Return source-grid arrays and a portable, candidate-independent transform.

    Missing and quality-rejected values never enter statistics. Reference and
    sensor sources may have different native frame counts. Applying the frozen
    transform does not fill a missing value or change observation eligibility.
    """
    names = list(names)
    def valid(mask, name):
        return mask.get(name) if isinstance(mask, dict) else mask
    stats = {side: {c: statistics(values[c], valid(mask, c)) for c in names}
             for side, values, mask in [('sensor', sensor, sensor_valid),
                                        ('reference', reference, reference_valid)]}
    unit_name = unit_channel if unit_channel in names else names[0]
    unit_stats = statistics(reference[unit_name], valid(reference_valid, unit_name))
    status = 'ok' if all(s['status'] == 'ok' for v in stats.values() for s in v.values()) else 'cannot_normalize'
    if unit_stats['status'] != 'ok':
        status = 'cannot_normalize'
    unit = unit_stats['std']
    metadata = dict(status=status, channels=names, unit_channel=unit_name, unit_std=unit,
                    raw_single=bool(raw_single), **stats)
    def apply(values, side):
        columns = []
        for c in names:
            x = np.asarray(values[c], dtype=float)
            s = stats[side][c]
            if status != 'ok':
                x = np.full_like(x, np.nan)
            elif not raw_single:
                x = (x-s['mean'])*(unit/s['std'])
            columns.append(x)
        return np.column_stack(columns)
    return apply(shown, 'sensor'), apply(sensor, 'sensor'), apply(reference, 'reference'), metadata
