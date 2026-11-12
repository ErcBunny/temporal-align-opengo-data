"""Own-support L/R proposals and local, pairwise comparison support.

No proposal is cropped by another shift, a search radius or a diagnostic sweep.
Common windows are constructed only for the specific maps being compared.
"""

from dataclasses import dataclass

import numpy as np

from .lr_windows import CAND_STEP, onsets


@dataclass(frozen=True)
class ShiftCell:
    shift: int
    window: int
    starts: np.ndarray
    scores: np.ndarray

    @property
    def mean(self):
        return float(self.scores.mean()) if len(self.scores) else float('nan')

    def metadata(self):
        return dict(shift=int(self.shift), window_samples=int(self.window),
                    starts=self.starts.tolist(), n_windows=len(self.starts),
                    scores=self.scores.tolist(), mean=self.mean,
                    status='ok' if len(self.starts) else 'no usable windows')


class WindowSource:
    """Cached observation/activity moments on one recording's input grid."""

    def __init__(self, left, right, bad, cfg, maximum):
        if len(left) != len(right):
            raise ValueError('L/R inputs must share their frame grid')
        self.left, self.right, self.cfg = left, right, cfg
        self.n, self.maximum = len(left), int(maximum)
        self.bad = np.zeros((self.n, 2), bool) if bad is None else np.asarray(bad, bool)
        if self.bad.shape == (self.n,):
            # Explicit common masks apply to both streams.
            self.bad = np.repeat(self.bad[:, None], 2, axis=1)
        if self.bad.shape != (self.n, 2):
            raise ValueError('bad must be (frames, 2), or a common (frames,) mask')
        # Per-recording derived data (e.g. the scorer's normalized device tensors),
        # scoped to this source so GPU memory is released with the recording.
        self.derived = {}
        self.moments = []
        for side, values in enumerate((left, right)):
            invalid = self.bad[:, side] | ~np.isfinite(values).all(axis=1)
            force = np.nan_to_num(values[:, 0].astype(float))
            self.moments.append(tuple(np.r_[0, np.cumsum(v)] for v in
                (force, force*force, onsets(force, ~invalid) if len(force) else np.zeros(0, bool), invalid)))

    def eligible(self, starts, window, shift, *, activity=True):
        """Validity of THESE reads only; no shift-range dilation.

        The activity gate counts valid-aware onsets (bridged fills excluded),
        unlike the frozen diagnostic/stride/training gate active_starts()."""
        starts = np.asarray(starts, np.intp)
        good = ((starts >= 0) & (starts+window <= self.n)
                & (starts+shift >= 0) & (starts+shift+window <= self.n))
        ids = np.flatnonzero(good)
        if not len(ids):
            return good
        activity_cfg = self.cfg['activity']
        for offset, (s1, s2, count, invalid) in zip((0, shift), self.moments):
            a = starts[ids]+offset
            b = a+window
            keep = invalid[b]-invalid[a] == 0
            if activity:
                mean = (s1[b]-s1[a])/window
                std = np.sqrt(np.maximum((s2[b]-s2[a])/window-mean*mean, 0))
                keep &= ((std >= activity_cfg['min_force_std_n'])
                         & (count[b]-count[a] >= activity_cfg['min_onsets']))
            good[ids] &= keep
        return good

    def plan(self, shifts, maximum=None):
        """One shift for proposals; exactly two specific shifts for comparison."""
        shifts = tuple(int(s) for s in shifts)
        lo = max(0, -min(shifts))
        tail = max(0, max(shifts))
        window = min(self.maximum if maximum is None else int(maximum), self.n-lo-tail)
        minimum = self.cfg['data']['min_window']
        limit = self.cfg['session']['n_windows']
        while window >= minimum:
            hi = self.n-window-tail
            starts = np.unique(np.linspace(lo, hi, limit).astype(np.intp))
            valid = lambda s: np.logical_and.reduce([self.eligible(s, window, shift) for shift in shifts])
            starts = starts[valid(starts)]
            if not len(starts):
                candidates = np.arange(lo, hi+1, CAND_STEP, dtype=np.intp)
                candidates = candidates[valid(candidates)]
                starts = (candidates[np.unique(np.linspace(0, len(candidates)-1, limit).astype(int))]
                          if len(candidates) > limit else candidates)
            if len(starts):
                return window, starts
            if window == minimum:
                break
            window = max(minimum, window//2)
        return 0, np.array([], np.intp)


class SelectionSupport:
    """Per-recording proposal cache, and explicit pairwise comparison evidence."""

    def __init__(self, scorer, left, right, bad, cfg):
        self.scorer, self.cfg = scorer, cfg
        self.source = WindowSource(left, right, bad, cfg, scorer.T)
        self.cells, self.comparisons = {}, []

    def proposals(self, shifts):
        missing = sorted(set(int(s) for s in shifts)-self.cells.keys())
        groups = {}
        for shift in missing:
            window, starts = self.source.plan([shift])
            if not len(starts):
                self.cells[shift] = ShiftCell(shift, window, starts, np.array([], float))
            else:
                groups.setdefault(window, []).append((shift, starts))
        # Batch different shifts without sharing their eligibility. The sparse
        # mask merely packs independent cells into the same GPU invocation.
        for window, entries in groups.items():
            starts = np.unique(np.concatenate([s for _, s in entries]))
            ss = np.array([shift for shift, _ in entries], np.intp)
            valid = np.zeros((len(starts), len(ss)), bool)
            for j, (_, own) in enumerate(entries):
                valid[np.searchsorted(starts, own), j] = True
            scores = self.scorer.score_windows(self.source, window, starts, ss, valid)
            for j, (shift, own) in enumerate(entries):
                self.cells[shift] = ShiftCell(shift, window, own, scores[np.searchsorted(starts, own), j])
        return [self.cells[int(s)] for s in shifts]

    def around(self, center, half):
        shifts = center+np.arange(-half, half+1)
        cells = self.proposals(shifts)
        means = np.array([c.mean for c in cells])
        return None if not np.isfinite(means).any() else (means, center, half)

    def compare(self, before, after, *, stage='comparison'):
        """Score after-minus-before on one common cohort; never alter proposals."""
        first, second = self.proposals([before, after])
        window, starts = self.source.plan([before, after], maximum=min(first.window, second.window))
        result = dict(id=len(self.comparisons), stage=stage, shifts=[int(before), int(after)],
            status='insufficient common support', window_samples=int(window), starts=starts.tolist(),
            n_windows=len(starts), scores=[None, None], gain=None, window_scores=[])
        if len(starts):
            scores = self.scorer.score_windows(self.source, window, starts,
                np.array([before, after]), np.ones((len(starts), 2), bool))
            if np.isfinite(scores).all():
                means = scores.mean(axis=0)
                result.update(status='ok', scores=means.tolist(), gain=float(means[1]-means[0]),
                              window_scores=scores.tolist())
            else:
                result['status'] = 'undefined common score'
        self.comparisons.append(result)
        return result

    def confirm(self, comparison, options):
        """Rescue votes use comparison windows; invalid neighbors add no votes."""
        shift = comparison['shifts'][1]
        starts = np.asarray(comparison['starts'], np.intp)
        window = comparison['window_samples']
        half = self.cfg['session']['span_ms']//self.cfg['data']['grid_ms']
        shifts = shift+np.arange(-half, half+1)
        valid = np.column_stack([self.source.eligible(starts, window, s) for s in shifts])
        scores = self.scorer.score_windows(self.source, window, starts, shifts, valid)
        votes = []
        for row in scores:
            finite = np.isfinite(row)
            # A lone cell cannot establish the location of a peak.
            if finite.sum() < 2 or not np.isfinite(row[half]):
                votes.append(False); continue
            peak = np.nanmax(row)
            tied = np.flatnonzero(np.isclose(row, peak, rtol=0, atol=1e-12))
            j = tied[np.argmin(abs(tied-half))]
            votes.append(row[half] >= options['rescue_min_score'] and
                abs(j-half)*self.cfg['data']['grid_ms'] <= options['rescue_vote_tolerance_ms'])
        fraction = float(np.mean(votes)) if votes else None
        enough = len(starts) >= options['rescue_min_windows']
        accepted = bool(enough and fraction >= options['rescue_vote_fraction'])
        return dict(accepted=accepted, fraction=fraction, n_windows=len(starts),
            local_cells=valid.sum(axis=1).tolist(),
            reason='accepted' if accepted else 'insufficient_windows' if not enough else 'window_disagreement')

    def metadata(self):
        return dict(proposals=[self.cells[s].metadata() for s in sorted(self.cells)],
                    comparisons=self.comparisons)
