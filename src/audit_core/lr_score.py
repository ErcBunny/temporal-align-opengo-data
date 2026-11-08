"""A session's sweep and its features.

session.n_windows windows spread over the session (length min(T, the room the shifts leave)); per usable window (both
feet move, no long gap) the model's alignment score (mean per-timestep cosine of query(L) and key(R shifted)) at every
shift of the right foot within +/- the span (around a centre, 0 by default), averaged over them: the session's curve
c(s), s in frames, R[i + s] against L[i].

The curve is computed once over a wide span (calibrate.wide_span(): session.span_ms plus the largest shift injected),
so a session whose right foot is shifted by d (R'[i] = R[i + d]) has the curve c(s + d): features() reads it there."""

from pathlib import Path

import numpy as np
import torch

from .lr_windows import CAND_STEP, active_starts, stride_s

FEATURES = ['s0', 'sbest', 'abs_best_ms', 'sharp']


class Scorer:
    """A trained encoder.MoCoV3 (``model_dir``: best.pt, norm.npz, config.yaml) on the GPU."""

    def __init__(self, model_dir, device='cuda'):
        from .lr_model import MoCoV3, NormStats, load_model_config
        model_dir = Path(model_dir)
        self.cfg = load_model_config(model_dir / 'config.yaml')
        self.norm = NormStats.load(model_dir / 'norm.npz')
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.model = MoCoV3(self.cfg).to(self.device)
        state = torch.load(model_dir / 'best.pt', map_location=self.device)
        self.model.load_state_dict(state['model'])
        self.model.eval()
        self.T = self.cfg['data']['window_samples']
        self.mean = torch.as_tensor(self.norm.mean, dtype=torch.float32, device=self.device)
        self.std = torch.as_tensor(self.norm.std, dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def usable(self, L, R, Tw, starts, center, cfg, bad):
        """Which windows [s, s + Tw) are usable: both feet move (the right foot read at s + center) and no frame of
        ``bad`` (a long gap) in either."""
        ok = active_starts(L, L, Tw, cfg, starts) & active_starts(R, R, Tw, cfg, starts + center)
        if bad is not None and bad.any():
            cb = np.concatenate([[0], np.cumsum(bad)])
            ok &= (cb[starts + Tw] - cb[starts] == 0) & (cb[starts + center + Tw] - cb[starts + center] == 0)
        return ok

    @torch.no_grad()
    def curves(self, L, R, span, cfg, bad=None, center=0, shrink=False):
        """Per usable window the score at every shift in center - span..center + span frames ([K, 2 span + 1]) and the
        window starts (where both feet have data at every one of those shifts); (None, starts) when no window is
        usable. ``bad``: frames that may not be in a window (a long gap). ``shrink``: without a usable window, try
        windows half as long (down to data.min_window), at most session.n_windows of them spread over the usable
        positions (every windows.CAND_STEP frames): long gaps can leave no gap-free stretch as long as the window."""
        n = len(L)
        lo, hi_off = max(0, span - center), max(0, center + span)
        Tw = min(self.T, n - lo - hi_off)
        if Tw < cfg['data']['min_window']:
            return None, np.array([], int)
        starts = np.unique(np.linspace(lo, n - Tw - hi_off, cfg['session']['n_windows']).astype(int))
        starts = starts[self.usable(L, R, Tw, starts, center, cfg, bad)]
        while shrink and not len(starts) and Tw // 2 >= cfg['data']['min_window']:
            Tw //= 2
            cand = np.arange(lo, n - Tw - hi_off + 1, CAND_STEP)
            cand = cand[self.usable(L, R, Tw, cand, center, cfg, bad)]
            k = cfg['session']['n_windows']
            starts = cand[np.unique(np.linspace(0, len(cand) - 1, k).astype(int))] if len(cand) > k else cand
        if not len(starts):
            return None, starts
        shifts = center + np.arange(-span, span + 1)
        Lt = ((torch.from_numpy(np.ascontiguousarray(L, np.float32)).to(self.device) - self.mean) / self.std).T
        Rt = ((torch.from_numpy(np.ascontiguousarray(R, np.float32)).to(self.device) - self.mean) / self.std).T
        ar = torch.arange(Tw, device=self.device)
        st = torch.as_tensor(starts, device=self.device)
        sh = torch.as_tensor(shifts, device=self.device)
        Lw = Lt[:, st[:, None] + ar[None, :]].permute(1, 0, 2).contiguous()                 # [K, C, Tw]
        qL = self.model.query_seq(Lw)                                                        # [K, d, T']
        out = []
        for chunk in torch.split(sh, max(1, 2048 // len(starts))):
            idx = st[None, :, None] + chunk[:, None, None] + ar[None, None, :]                # [s, K, Tw]
            Rw = Rt[:, idx].permute(1, 2, 0, 3).reshape(-1, Lw.shape[1], Tw).contiguous()
            kR = self.model.key_seq(Rw).view(len(chunk), len(starts), *qL.shape[1:])
            out.append(torch.einsum('kdt,skdt->sk', qL, kR) / qL.shape[-1])
        return torch.cat(out).T.cpu().numpy(), starts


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
        if bad[start:start + win].any():
            continue
        for x in (L, R):
            period = stride_s(x[start:start + win, 0], 1000 / cfg['data']['grid_ms'])
            if period is not None:
                periods.append(period)
    return None if not periods else float(np.median(periods)) * 1000


def confirm_peak(scorer, L, R, bad, cfg, correction_rows, options):
    """Require support across the moving windows before accepting a jump from a weak local peak.
    Windows may overlap; agreement is a consistency check, not independent timing validation."""
    grid = cfg['data']['grid_ms']
    span = cfg['session']['span_ms'] // grid
    curves, starts = scorer.curves(L, R, span, cfg, bad=bad, center=correction_rows, shrink=True)
    if curves is None:
        return dict(accepted=False, fraction=None, n_windows=0, reason='no_windows')
    residual = (curves.argmax(axis=1) - span) * grid
    vote = ((np.abs(residual) <= options['rescue_vote_tolerance_ms'])
            & (curves[:, span] >= options['rescue_min_score']))
    fraction = float(vote.mean())
    enough = len(starts) >= options['rescue_min_windows']
    accepted = enough and fraction >= options['rescue_vote_fraction']
    return dict(accepted=bool(accepted), fraction=fraction, n_windows=int(len(starts)),
                reason='accepted' if accepted else 'insufficient_windows' if not enough else 'window_disagreement')


def refinement(scorers, L, R, bad, timing, cfg, options, mean, span):
    """Shared adaptive selection and cached local sweeps for all three learned L/R audits."""
    from audit_core.lr_refine import adaptive_correction
    grid = cfg['data']['grid_ms']
    inner = cfg['session']['span_ms'] // grid
    half = max(options['max_refine_ms'] // grid + inner, options['rescue_max_ms'] // grid + 1)
    cache = {}

    def around(model, center):
        if (model in mean and abs(center) + half <= span
                and np.isfinite(mean[model][span + center - half:span + center + half + 1]).all()):
            return mean[model], 0, span
        key = (model, center)
        if key not in cache:
            curves, _ = scorers[model].curves(L, R, half, cfg, bad=bad, center=center, shrink=True)
            cache[key] = None if curves is None else (curves.mean(axis=0), center, half)
        return cache[key]

    best = adaptive_correction(lambda center: around('ours', center), timing, grid, options,
                               stride_ms(L, R, bad, cfg),
                               confirm=lambda rows: confirm_peak(scorers['ours'], L, R, bad, cfg, rows, options))
    return best, around, half
