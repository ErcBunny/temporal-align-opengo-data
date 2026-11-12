"""Native source channels prepared once for estimation, selection and reporting."""

import hashlib
from dataclasses import dataclass, field

import numpy as np

from . import channels, params as P
from .reference import CubicReference


def masks(values, observed=None):
    return {c: np.isfinite(v).all(axis=tuple(range(1, v.ndim))) & (observed.get(c, True) if isinstance(observed, dict)
                                 else True if observed is None else observed)
            for c, v in values.items()}


@dataclass
class MotionEvidence:
    sensor_moves: np.ndarray
    reference_activity: CubicReference
    thresholds: dict
    described: dict = field(default_factory=dict, repr=False, compare=False)

    def describe(self, frames, fps, times=None):
        """Activity over ``frames`` at ``times`` (default: the frames' nominal times).

        Candidate searches ask for the same default-time frames repeatedly;
        those results are memoized. Queries at corrected times stay per call."""
        if times is not None:
            return self._describe(frames, fps, times)
        frames = np.asarray(frames)
        key = (frames.dtype.str, frames.shape,
               hashlib.blake2b(np.ascontiguousarray(frames).tobytes(), digest_size=16).digest())
        hit = self.described.get(key)
        if hit is None:
            if len(self.described) >= 16:
                self.described.clear()
            hit = self.described[key] = self._describe(frames, fps, None)
        return dict(hit)

    def _describe(self, frames, fps, times):
        times = frames/fps if times is None else times
        reference = self.reference_activity.at(times)
        reference_moves = np.isfinite(reference).all(axis=1) & np.any(reference > 1., axis=1)
        return dict(active_s=float((self.sensor_moves[frames] & reference_moves).sum()/fps),
                    basis='original physical channels', thresholds=self.thresholds)


def prepare(display, sensor, native_reference, fps, reference_fps, *, sensor_observed=None,
            reference_observed=None, reference_origin_s=0., names=None,
            unit_channel='acc', raw_single=None, reference_native_fps=None, reference_edge_s=None):
    """Keep native observations, transforms and cubic coefficients independent of candidates."""
    names = list(P.FOOT_CHANNELS if names is None else names)
    native_fps = reference_fps if reference_native_fps is None else reference_native_fps
    reference_edge_s = P.EDGE_S if reference_edge_s is None else reference_edge_s
    sv, rv = masks(sensor, sensor_observed), masks(native_reference, reference_observed)
    if raw_single is None:
        raw_single = names == ['acc']
    shown, fitted, native, normalization = channels.normalize(
        display, sensor, native_reference, names, sensor_valid=sv, reference_valid=rv,
        unit_channel=unit_channel, raw_single=raw_single)
    normalization['source_grids'] = dict(sensor_fps=float(fps), reference_fps=float(reference_fps),
        reference_native_fps=float(native_fps), reference_origin_s=float(reference_origin_s),
        reference_query_edge_s=float(reference_edge_s), interpolation='native not-a-knot cubic',
        vector_hampel=getattr(P, 'VECTOR_HAMPEL_MODE', None))
    support = np.logical_and.reduce([rv[c] for c in names])
    reference = CubicReference.from_samples(native, reference_fps, support, origin_s=reference_origin_s)
    reference = reference.guard(edge_s=reference_edge_s)
    time = np.arange(len(fitted))/fps
    nominal = reference.at(time)
    use = np.logical_and.reduce([sv[c] for c in names]) & np.isfinite(fitted).all(axis=1)
    if normalization['status'] != 'ok':
        use[:] = False
    fitted[~use] = np.nan
    raw_references = {c: CubicReference.from_samples(native_reference[c], reference_fps, rv[c],
        origin_s=reference_origin_s).guard(edge_s=reference_edge_s) for c in native_reference}
    # Each diagnostic compares only like physical units, before standardization.
    configured = P.MOTION_THRESHOLDS
    thresholds = {c: configured['acc' if c == 'acc' else 'angvel'] for c in names}
    sm = np.zeros(len(fitted), bool)
    activity = []
    for c in names:
        sm |= sigproc_activity(sensor[c], fps, sv[c]) > thresholds[c]
        activity.append(sigproc_activity(native_reference[c], native_fps, rv[c])/thresholds[c])
    motion_reference = CubicReference.from_samples(np.column_stack(activity), reference_fps,
        support, origin_s=reference_origin_s).guard(edge_s=reference_edge_s)
    return dict(shown=shown, fitted=fitted, fit_ref=nominal, valid=use,
                ref_valid=reference.query_valid(time), prepared_reference=reference,
                raw_references=raw_references, normalization=normalization,
                motion=MotionEvidence(sm, motion_reference, thresholds),
                sensor_observed=sv, native_reference_observed=rv)


def sigproc_activity(values, fps, observed):
    from .fitting import reference_motion
    return reference_motion(np.asarray(values).reshape(len(values), -1), fps, observed)[1]
