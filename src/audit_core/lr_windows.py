"""Windows of the corpus: the subject split, which windows are usable (both feet move), the stride of a window and the
negatives (the right foot shifted, never onto another step), and the contrastive training dataset."""

import numpy as np
import torch
from torch.utils.data import Dataset

CAND_STEP = 25               # candidate window starts every this many frames


def split_subjects(table, cfg):
    """Per dataset its subjects permuted (data.seed) and cut into test, val, train (data.split): {(dataset, subject):
    split}."""
    rng = np.random.default_rng(cfg['data']['seed'])
    out = {}
    # Config/table order, not alphabetical: appending a dataset must not reshuffle the existing datasets' splits.
    for dataset, g in table.groupby('dataset', sort=False):
        subjects = np.array(sorted(g['subject'].unique()))
        subjects = subjects[rng.permutation(len(subjects))]
        n_test = max(1, int(round(len(subjects) * cfg['data']['split']['test'])))
        n_val = max(1, int(round(len(subjects) * cfg['data']['split']['val'])))
        for k, s in enumerate(subjects):
            out[(dataset, s)] = 'test' if k < n_test else 'val' if k < n_test + n_val else 'train'
    return out


def onsets(force, valid=None):
    """Per frame whether a loading onset starts there: the force rising through the middle of its 5-95% range.

    ``valid`` excludes bridged gap/quality fills from the range estimate, never
    emits an onset at an invalid frame, and carries the last valid state across
    an invalid run, so revalidation alone is not a rising edge.
    """
    force = np.asarray(force, dtype=float)
    keep = np.isfinite(force) if valid is None else (np.asarray(valid, bool) & np.isfinite(force))
    if not keep.any():
        return np.zeros(len(force), bool)
    lo, hi = np.percentile(force[keep], [5, 95])
    above = force > (lo + hi) / 2
    # Carry the last valid state across invalid runs: revalidation alone is not
    # a rising edge, and an onset is only reported on a valid frame.
    last = np.maximum.accumulate(np.where(keep, np.arange(len(force)), -1))
    state = np.zeros(len(force), bool)
    seen = last >= 0
    state[seen] = above[last[seen]]
    out = np.zeros(len(force), bool)
    out[1:] = state[1:] & ~state[:-1]
    return out & keep


def active_starts(L, R, win, cfg, starts):
    """Which windows [s, s + win) of ``starts`` are usable: per foot the force's std >= activity.min_force_std_n and at
    least activity.min_onsets loading onsets in it.

    Onsets are counted over the whole recording with no invalid-frame mask: the frozen diagnostic, stride and
    training protocols keep this definition. Proposal/comparison support uses WindowSource.eligible(), whose
    activity gate excludes bridged gap/quality fills and invalid read spans; the two are deliberately separate."""
    a = cfg['activity']
    ok = np.ones(len(starts), bool)
    for x in (L, R):
        f = x[:, 0].astype(np.float64)
        c1, c2 = np.concatenate([[0], np.cumsum(f)]), np.concatenate([[0], np.cumsum(f * f)])
        co = np.concatenate([[0], np.cumsum(onsets(f))])
        s1, s2 = c1[starts + win] - c1[starts], c2[starts + win] - c2[starts]
        std = np.sqrt(np.maximum(s2 / win - (s1 / win) ** 2, 0))
        ok &= (std >= a['min_force_std_n']) & (co[starts + win] - co[starts] >= a['min_onsets'])
    return ok


def stride_s(force, fps):
    """The window's stride (s): the highest autocorrelation peak of its force between 0.3 and 2.0 s; None when that
    peak is below 0.3 (no clear period)."""
    f = force - force.mean()
    n = len(f)
    spec = np.fft.rfft(f, 2 * n)
    ac = np.fft.irfft(spec * np.conj(spec))[:n]
    if ac[0] <= 0:
        return None
    ac = ac / ac[0]
    lo, hi = int(0.3 * fps), min(int(2.0 * fps), n - 1)
    if hi <= lo + 2:
        return None
    seg = ac[lo:hi]
    peaks = np.flatnonzero((seg[1:-1] > seg[:-2]) & (seg[1:-1] >= seg[2:])) + 1
    if not len(peaks):
        return None
    k = peaks[np.argmax(seg[peaks])]
    return (lo + k) / fps if seg[k] >= 0.3 else None


def locks(delta_ms, stride, tol_ms):
    """Whether shifting the right foot by ``delta_ms`` lands within ``tol_ms`` of a whole or half stride."""
    if stride is None:
        return False
    half = 500 * stride
    k = max(1, round(abs(delta_ms) / half))
    return abs(abs(delta_ms) - k * half) < tol_ms


def sample_deltas(rng, cfg, stride, room):
    """negatives.n_per_item shifts (frames) from the tiers (main, hard), each drawn again (up to 50 times) while it
    locks onto another step (locks()); within +/- room."""
    neg, grid = cfg['negatives'], cfg['data']['grid_ms']
    out = []
    for _ in range(neg['n_per_item']):
        for _ in range(50):
            lo, hi = neg['hard_range_ms'] if rng.random() < neg['hard_fraction'] else neg['main_range_ms']
            d = int(round(rng.choice([-1, 1]) * rng.uniform(lo, hi) / grid))
            d = int(np.clip(d, -room, room)) or room
            if not locks(d * grid, stride, neg['stride_tolerance_ms']):
                break
        out.append(d)
    return np.array(out)


class Sessions:
    """The runs of one split, normalized (norm: encoder.NormStats), with their usable window starts."""

    def __init__(self, runs, cfg, norm):
        T = cfg['data']['window_samples']
        self.room = int(np.ceil(max(cfg['negatives']['main_range_ms'][1], cfg['negatives']['hard_range_ms'][1])
                                / cfg['data']['grid_ms']))
        self.items, self.cands = [], []
        for L, R in runs:
            n = len(L)
            win = min(T, n - 2 * self.room)
            if win < cfg['data']['min_window']:
                continue
            starts = np.arange(self.room, n - win - self.room + 1, CAND_STEP)
            ok = active_starts(L, R, win, cfg, starts)
            if not ok.any():
                continue
            self.items.append((norm.apply(L).astype(np.float32), norm.apply(R).astype(np.float32), win,
                               L[:, 0].astype(np.float32)))
            self.cands.append(starts[ok])
        self.weights = np.array([len(c) for c in self.cands], float)
        self.weights /= self.weights.sum()


class ContrastiveWindows(Dataset):
    """Training items from usable windows: the left window, the right window in sync and negatives.n_per_item
    shifted right windows (sample_deltas()), each with the value augmentation, zero-padded to the window length
    (valid_len)."""

    def __init__(self, sessions, cfg, n_items, seed=0):
        from .lr_model import ValueAugment
        self.s, self.cfg, self.n = sessions, cfg, n_items
        self.T = cfg['data']['window_samples']
        self.seed = seed
        self.aug = ValueAugment(cfg['augment'], np.random.default_rng(seed))
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.n

    def pad(self, z):
        if len(z) < self.T:
            z = np.concatenate([z, np.zeros((self.T - len(z), z.shape[1]), np.float32)])
        return torch.from_numpy(np.ascontiguousarray(z.T))

    def __getitem__(self, idx):
        rng = self.rng
        k = rng.choice(len(self.s.items), p=self.s.weights)
        L, R, win, force = self.s.items[k]
        start = int(rng.choice(self.s.cands[k])) + int(rng.integers(0, CAND_STEP))
        start = min(start, len(L) - win - self.s.room)
        stride = stride_s(force[start:start + win].astype(np.float64), 1000 / self.cfg['data']['grid_ms'])
        deltas = sample_deltas(rng, self.cfg, stride, self.s.room)
        w = lambda a, off: self.pad(self.aug(a[start + off:start + off + win]))
        return dict(l=w(L, 0), r_pos=w(R, 0), r_neg=torch.stack([w(R, int(d)) for d in deltas]),
                    valid_len=torch.tensor(win, dtype=torch.long))

    def worker_init(self, worker_id):
        info = torch.utils.data.get_worker_info()
        seed = self.seed * 1000 + worker_id + 1 + int(torch.initial_seed() % 100000)
        info.dataset.rng = np.random.default_rng(seed)
        info.dataset.aug.rng = np.random.default_rng(seed + 7)
