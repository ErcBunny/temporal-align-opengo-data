"""A session's sweep and its features.

session.n_windows windows spread over the session (length min(T, the room the shifts leave)); per usable window (both
feet move, no long gap) the model's alignment score (mean per-timestep cosine of query(L) and key(R shifted)) at every
shift of the right foot within +/- the span (around a centre, 0 by default), averaged over them: the session's curve
c(s), s in frames, R[i + s] against L[i].

The diagnostic curve uses the frozen wide-rectangle protocol; missing window/shift cells stay unavailable.
Head features average one common set of rows over only their actual narrow read slice. The c(s+d) read-off identity
applies to a fixed valid cohort, not a varying missing-data cohort. Coarse proposals use separate, per-shift windows;
only specific competing final maps are rescored on pairwise common support.
"""

from pathlib import Path
from dataclasses import dataclass

import numpy as np
import torch

from .lr_windows import CAND_STEP, active_starts, stride_s
from .lr_support import WindowSource, SelectionSupport

FEATURES = ['s0', 'sbest', 'abs_best_ms', 'sharp']


@dataclass
class DiagnosticMatrix:
    values: np.ndarray | None
    starts: np.ndarray
    window: int
    center: int
    half: int
    protocol: str = 'wide_fixed_slice'

    @property
    def counts(self):
        return (np.zeros(2*self.half+1, int) if self.values is None
                else np.isfinite(self.values).sum(axis=0))

    @property
    def mean(self):
        out = np.full(2*self.half+1, np.nan)
        if self.values is not None:
            np.divide(np.nansum(self.values, axis=0), self.counts, out=out, where=self.counts > 0)
        return out

    def feature(self, shift, inner, grid):
        """Frozen-head features use common rows of THIS narrow read slice only."""
        at = shift-self.center+self.half
        lo, hi = at-inner, at+inner+1
        rows = np.zeros(len(self.starts), bool)
        if self.values is not None and lo >= 0 and hi <= self.values.shape[1]:
            rows = np.isfinite(self.values[:, lo:hi]).all(axis=1)
        result = dict(n_windows=int(rows.sum()), feature_window_samples=int(self.window),
            feature_protocol=self.protocol, feature_starts=self.starts[rows].tolist(),
            feature_shift=int(shift), feature_half_width=int(inner),
            feature_status='ok' if rows.any() else 'unavailable', used_span_ms=self.half*grid)
        result.update(features(self.values[rows, lo:hi].mean(axis=0), 0, inner, grid)
                      if rows.any() else {k: float('nan') for k in FEATURES+['best_ms']})
        return result


class Scorer:
    """A trained encoder.MoCoV3 (``model_dir``: best.pt, norm.npz, config.yaml) on the GPU."""

    def __init__(self, model_dir, device=None):
        from .lr_model import MoCoV3, NormStats, load_model_config
        model_dir = Path(model_dir)
        self.cfg = load_model_config(model_dir / 'config.yaml')
        self.norm = NormStats.load(model_dir / 'norm.npz')
        from .device import resolve
        self.device = resolve(device)
        self.model = MoCoV3(self.cfg).to(self.device)
        # Load on the host, then copy into the model: MPS has no float64 checkpoint mapping.
        state = torch.load(model_dir / 'best.pt', map_location='cpu')
        self.model.load_state_dict(state['model'])
        self.model.eval()
        self.T = self.cfg['data']['window_samples']
        self.mean = torch.as_tensor(self.norm.mean, dtype=torch.float32, device=self.device)
        self.std = torch.as_tensor(self.norm.std, dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def usable(self, L, R, Tw, starts, center, cfg, bad):
        """Diagnostic centre activity, with valid left observations.
        Right-side missingness is checked independently for every scored cell.
        """
        ok = active_starts(L, L, Tw, cfg, starts) & active_starts(R, R, Tw, cfg, starts + center)
        if bad is not None and bad.any():
            left_bad = bad[:, 0] if bad.ndim == 2 else bad
            cb = np.concatenate([[0], np.cumsum(left_bad)])
            # Right-side validity is per shift below. A bad centre must not
            # veto this diagnostic window at another, valid shift.
            ok &= cb[starts + Tw] - cb[starts] == 0
        return ok

    @torch.no_grad()
    def curves(self, L, R, span, cfg, bad=None, center=0, shrink=False):
        """Diagnostic fixed rectangle, with unavailable cells NaN independently.

        The returned tuple is the calibration interface; proposal search uses
        SelectionSupport and never inherits this rectangle's edge crop.
        """
        matrix = self.diagnostic(L, R, span, cfg, bad=bad, center=center, shrink=shrink)
        return matrix.values, matrix.starts

    @torch.no_grad()
    def diagnostic(self, L, R, span, cfg, bad=None, center=0, shrink=False, source=None):
        """Plot/head protocol only; no diagnostic support constrains proposals.

        ``source`` reuses one WindowSource per recording across diagnostic
        centres; without it the source is built for this call."""
        n = len(L)
        lo, hi_off = max(0, span - center), max(0, center + span)
        Tw = min(self.T, n - lo - hi_off)
        if Tw < cfg['data']['min_window']:
            return DiagnosticMatrix(None, np.array([], int), 0, center, span)
        starts = np.unique(np.linspace(lo, n - Tw - hi_off, cfg['session']['n_windows']).astype(int))
        starts = starts[self.usable(L, R, Tw, starts, center, cfg, bad)]
        while shrink and not len(starts) and Tw // 2 >= cfg['data']['min_window']:
            Tw //= 2
            cand = np.arange(lo, n - Tw - hi_off + 1, CAND_STEP)
            cand = cand[self.usable(L, R, Tw, cand, center, cfg, bad)]
            k = cfg['session']['n_windows']
            starts = cand[np.unique(np.linspace(0, len(cand) - 1, k).astype(int))] if len(cand) > k else cand
        if not len(starts):
            return DiagnosticMatrix(None, starts, Tw, center, span)
        shifts = center + np.arange(-span, span + 1)
        source = WindowSource(L, R, bad, cfg, self.T) if source is None else source
        valid = np.column_stack([source.eligible(starts, Tw, int(s), activity=False) for s in shifts])
        return DiagnosticMatrix(self.score_windows(source, Tw, starts, shifts, valid), starts, Tw, center, span)

    @torch.no_grad()
    def score_windows(self, source, window, starts, shifts, valid):
        """Batch independent cells; the model never reads an invalid window.

        The normalized full-recording tensors are cached on the WindowSource,
        one entry per scorer, and released with that recording's source, so
        repeated proposal/comparison/confirm calls reuse them without retaining
        GPU memory across recordings."""
        starts, shifts = np.asarray(starts, np.intp), np.asarray(shifts, np.intp)
        valid = np.asarray(valid, bool).copy()
        for j, shift in enumerate(shifts):
            valid[:, j] &= source.eligible(starts, window, int(shift), activity=False)
        out = np.full(valid.shape, np.nan)
        rows = np.flatnonzero(valid.any(axis=1))
        if not len(rows):
            return out
        tensors = source.derived.get(self)
        if tensors is None:
            tensors = tuple(((torch.from_numpy(np.ascontiguousarray(values, np.float32)).to(self.device)
                              - self.mean)/self.std).T for values in (source.left, source.right))
            source.derived[self] = tensors
        left, right = tensors
        ar = torch.arange(window, device=self.device)
        st = torch.as_tensor(starts[rows], device=self.device)
        query = self.model.query_seq(left[:, st[:, None]+ar[None, :]].permute(1, 0, 2).contiguous())
        chunk_size = max(1, 2048//max(1, int(valid.sum(axis=0).max())))
        for first in range(0, len(shifts), chunk_size):
            local = valid[rows, first:first+chunk_size]
            ii, jj = np.nonzero(local)
            if not len(ii):
                continue
            ids = (torch.as_tensor(starts[rows[ii]]+shifts[first+jj], device=self.device)[:, None]+ar[None, :])
            key = self.model.key_seq(right[:, ids].permute(1, 0, 2).contiguous())
            scores = torch.einsum('ndt,ndt->n', query[torch.as_tensor(ii, device=self.device)], key)/query.shape[-1]
            out[rows[ii], first+jj] = scores.cpu().numpy()
        return out


def features(curve, d, span, grid_ms):
    """The features of a session shifted by d frames from its base curve (mean over windows, shifts -W..W frames,
    W >= span + |d|): the zero-lag score s0 = c(d), the best score over d +/- span, |its shift| (ms) and the peak's
    sharpness (best minus the median over the sweep); and the best shift (ms, signed)."""
    W = (len(curve) - 1) // 2
    sweep = curve[W + d - span:W + d + span + 1]
    j = int(np.argmax(sweep))
    best_ms = (j - span) * grid_ms
    return dict(s0=float(curve[W + d]), sbest=float(sweep[j]), abs_best_ms=float(abs(best_ms)),
                sharp=float(sweep[j] - np.median(sweep)), best_ms=float(best_ms))


def stride_ms(L, R, bad, cfg):
    """Median per-foot force period in the scoring-sized active windows, or None without a clear period.
    Only bounds refinement; it is not an independent timing reference."""
    win = min(len(L), cfg['data']['window_samples'])
    if win < cfg['data']['min_window']:
        return None
    starts = np.unique(np.linspace(0, len(L) - win, cfg['session']['n_windows']).astype(int))
    starts = starts[active_starts(L, R, win, cfg, starts)]
    periods = []
    for start in starts:
        for side, x in enumerate((L, R)):
            own_bad = bad[:, side] if bad is not None and bad.ndim == 2 else bad
            if own_bad is not None and own_bad[start:start+win].any():
                continue
            period = stride_s(x[start:start + win, 0], 1000 / cfg['data']['grid_ms'])
            if period is not None:
                periods.append(period)
    return None if not periods else float(np.median(periods)) * 1000


def confirm_peak(scorer, L, R, bad, cfg, correction_rows, options):
    """Require support across the moving windows before accepting a jump from a weak local peak.
    Windows may overlap; agreement is a consistency check, not independent timing validation."""
    support = SelectionSupport(scorer, L, R, bad, cfg)
    comparison = support.compare(0, correction_rows, stage='confirmation')
    if comparison['status'] != 'ok':
        return dict(accepted=False, fraction=None, n_windows=0, reason='no_windows')
    return support.confirm(comparison, options)


def refinement(scorers, L, R, bad, timing, cfg, options, mean, span, *, diagnostics=None):
    """Select correction according to options['selection_mode'] ('simple' or legacy 'legacy')."""
    from audit_core.lr_refine import adaptive_correction, common_support_correction
    grid = cfg['data']['grid_ms']
    inner = cfg['session']['span_ms'] // grid
    support = {name: SelectionSupport(scorer, L, R, bad, cfg) for name, scorer in scorers.items()}
    period = stride_ms(L, R, bad, cfg)
    if options.get('selection_mode', 'simple') == 'simple':
        best = common_support_correction(support['ours'].evaluate_common, timing, grid, options, period,
                                         has_support=support['ours'].has_common_support)
    else:
        proposal_half = max(options['max_refine_ms'], options['rescue_max_ms'])//grid+1
        best = adaptive_correction(lambda center: support['ours'].around(center, proposal_half), timing, grid, options,
                                   period,
                                   compare=support['ours'].compare,
                                   confirm=lambda rows, comparison: support['ours'].confirm(comparison, options))

    class DiagnosticAccess:
        """Diagnostic curves are not reused to choose any proposal or model."""
        def __init__(self):
            self.cache = {}
            self.support = support
            # One source per recording and model: every diagnostic centre reuses
            # the same moments and derived device tensors.
            self.sources = {name: value.source for name, value in support.items()}

        def matrix(self, model, center):
            wide = (diagnostics or {}).get(model)
            if (wide is not None and wide.values is not None
                    and abs(center-wide.center)+inner <= wide.half):
                return wide
            key = (model, center)
            if key not in self.cache:
                matrix = scorers[model].diagnostic(L, R, inner, cfg, bad=bad, center=center,
                                                   shrink=True, source=self.sources[model])
                matrix.protocol = 'local_fixed_slice'
                self.cache[key] = matrix
            return self.cache[key]

        def __call__(self, model, center):
            matrix = self.matrix(model, center)
            return None if matrix.values is None else (matrix.mean, matrix.center, matrix.half)

    return best, DiagnosticAccess(), inner
