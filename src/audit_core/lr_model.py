"""The L/R alignment encoder: MoCo v3 with a time-resolved backbone, its alignment score, value augmentation and
channel normalization.

Alignment is a timing task, so the representation stays time-resolved: the backbone returns a feature sequence
[B, d, T'] (no pooling) and the score of a left and a right window is the mean per-timestep cosine of their embedding
sequences, a learned zero-lag cross-correlation, high only when both feet are read at the same instant. MoCo v3: a
query path (backbone, projection, prediction; 1x1 convolutions per timestep) and a momentum key path (backbone,
projection; no gradient). Loss per left window: InfoNCE of its right window in sync against its shifted right windows
(temperature model.temperature)."""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml


# --------------------------------------------------------------------------------------------------------------------
# The model
# --------------------------------------------------------------------------------------------------------------------
class ConvNet(nn.Module):
    """[B, C, T] -> [B, hidden, T / 2]: depth convolutions (kernel 7, the first with stride 2), batch norm, GELU."""

    def __init__(self, in_ch, hidden, depth, down_stride=2):
        super().__init__()
        layers, c = [], in_ch
        for i in range(depth):
            layers += [nn.Conv1d(c, hidden, 7, stride=down_stride if i == 0 else 1, padding=3),
                       nn.BatchNorm1d(hidden), nn.GELU()]
            c = hidden
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def receptive_field(module):
    """(down_stride, rf_half) of a sequential 1D ConvNet on its input frame grid.

    Output step t' depends strictly on input frames [down_stride * t' - rf_half,
    down_stride * t' + rf_half] for symmetric odd-kernel convolutions.
    """
    stride, half = 1, 0
    for layer in module.modules():
        if isinstance(layer, nn.Conv1d):
            k = layer.kernel_size[0]
            d = layer.dilation[0]
            s = layer.stride[0]
            half += ((k - 1) // 2) * d * stride
            stride *= s
    return stride, half


def conv_mlp(dims, last_bn=True):
    """A per-timestep MLP as 1x1 convolutions over the channel axis."""
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Conv1d(dims[i], dims[i + 1], 1, bias=False))
        if i < len(dims) - 2:
            layers += [nn.BatchNorm1d(dims[i + 1]), nn.ReLU(inplace=True)]
        elif last_bn:
            layers.append(nn.BatchNorm1d(dims[i + 1], affine=False))
    return nn.Sequential(*layers)


def align_pair(q, k):
    """Mean per-timestep cosine: [B, d, T], [B, d, T] -> [B] (inputs L2-normalized over d)."""
    return torch.einsum('bdt,bdt->b', q, k) / q.shape[-1]


def align_hard(q, kneg):
    """[B, d, T], [B, K, d, T] -> [B, K]."""
    return torch.einsum('bdt,bkdt->bk', q, kneg) / q.shape[-1]


def valid_mask(valid_len, Tp, T, device):
    """[B] valid input samples -> [B, Tp] mask of the valid embedding steps (a zero-padded short window)."""
    vt = torch.clamp((valid_len.float() * Tp / T).round().long(), 1, Tp)
    return (torch.arange(Tp, device=device)[None, :] < vt[:, None]).float()


def align_pair_m(q, k, m):
    dot = torch.einsum('bdt,bdt->bt', q, k)
    return (dot * m).sum(1) / m.sum(1).clamp_min(1)


def align_hard_m(q, kneg, m):
    dot = torch.einsum('bdt,bkdt->bkt', q, kneg)
    return (dot * m[:, None, :]).sum(2) / m.sum(1).clamp_min(1)[:, None]


class MoCoV3(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        m = cfg['model']
        if m['backbone'] != 'cnn':
            raise SystemExit(f'unknown backbone {m["backbone"]}: only cnn')
        hidden, proj, pred = m['hidden'], m['proj_dim'], m['pred_dim']
        self.momentum, self.temperature = m['momentum'], m['temperature']
        self.backbone_q = ConvNet(m['in_channels'], hidden, m['depth'])
        self.proj_q = conv_mlp([hidden, proj, proj])
        self.predictor = conv_mlp([proj, pred, proj], last_bn=False)
        self.backbone_k = ConvNet(m['in_channels'], hidden, m['depth'])
        self.proj_k = conv_mlp([hidden, proj, proj])
        for p in list(self.backbone_k.parameters()) + list(self.proj_k.parameters()):
            p.requires_grad_(False)
        with torch.no_grad():
            for q, k in zip(list(self.backbone_q.parameters()) + list(self.proj_q.parameters()),
                            list(self.backbone_k.parameters()) + list(self.proj_k.parameters())):
                k.data.copy_(q.data)

    @torch.no_grad()
    def momentum_update(self):
        for q, k in zip(list(self.backbone_q.parameters()) + list(self.proj_q.parameters()),
                        list(self.backbone_k.parameters()) + list(self.proj_k.parameters())):
            k.data.mul_(self.momentum).add_(q.data, alpha=1 - self.momentum)

    def receptive_field(self):
        """(down_stride, rf_half) shared by the query and key paths."""
        sq, hq = receptive_field(self.backbone_q)
        sk, hk = receptive_field(self.backbone_k)
        if sq != sk:
            raise ValueError(f'query/key stride mismatch: {sq} vs {sk}')
        return sq, max(hq, hk)

    def query_seq(self, x):
        return F.normalize(self.predictor(self.proj_q(self.backbone_q(x))), dim=1)

    @torch.no_grad()
    def key_seq(self, x):
        return F.normalize(self.proj_k(self.backbone_k(x)), dim=1)

    def forward(self, batch):
        """InfoNCE per left window: its right window in sync (index 0) against its shifted ones, over the valid
        steps of a zero-padded window."""
        l, r_pos, r_neg = batch['l'], batch['r_pos'], batch['r_neg']
        B, K = r_neg.shape[:2]
        qL = self.query_seq(l)
        kR = self.key_seq(r_pos)
        kRneg = self.key_seq(r_neg.flatten(0, 1)).view(B, K, *kR.shape[1:])
        m = valid_mask(batch['valid_len'].to(l.device), qL.shape[-1], l.shape[-1], l.device)
        logits = torch.cat([align_pair_m(qL, kR, m).unsqueeze(1), align_hard_m(qL, kRneg, m)], 1) / self.temperature
        labels = torch.zeros(B, dtype=torch.long, device=l.device)
        loss = F.cross_entropy(logits, labels)
        with torch.no_grad():
            top1 = (logits.argmax(1) == labels).float().mean()
        return loss, {'loss': loss.detach(), 'top1': top1}


def load_model_config(path):
    """A model directory's config.yaml, with the input channel count."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg['model']['in_channels'] = len(cfg['data']['channels'])
    return cfg


# --------------------------------------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------------------------------------
@dataclass
class NormStats:
    """Per-channel mean and standard deviation (pooled over both feet)."""
    mean: np.ndarray
    std: np.ndarray

    def apply(self, x):
        return (x - self.mean) / self.std

    def save(self, path):
        np.savez(path, mean=self.mean, std=self.std)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        return cls(d['mean'], d['std'])


def compute_norm_stats(arrays, n_channels):
    """NormStats pooled over [(L, R)] arrays [T, C]."""
    n, s, ss = np.zeros(n_channels), np.zeros(n_channels), np.zeros(n_channels)
    for L, R in arrays:
        for a in (L, R):
            n += a.shape[0]
            s += a.sum(0)
            ss += (a.astype(np.float64) ** 2).sum(0)
    mean = s / np.maximum(n, 1)
    std = np.sqrt(np.maximum(ss / np.maximum(n, 1) - mean ** 2, 1e-8))
    return NormStats(mean.astype(np.float32), std.astype(np.float32))


class ValueAugment:
    """Value-domain augmentation of a normalized window [T, C] (never its timing): per-channel gain, a smooth amplitude
    warp, a per-channel offset, Gaussian noise and channel dropout (augment section)."""

    def __init__(self, cfg_aug, rng):
        self.cfg, self.rng, self.on = cfg_aug, rng, cfg_aug.get('enable', True)

    def __call__(self, x):
        if not self.on:
            return x
        c, rng = self.cfg, self.rng
        T, C = x.shape
        x = x * rng.uniform(*c['amp_scale'], size=(1, C)).astype(np.float32)
        if c['mag_warp_sigma'] > 0:
            k = max(2, int(c['mag_warp_knots']))
            knots = rng.normal(1.0, c['mag_warp_sigma'], size=(k, C)).astype(np.float32)
            xp = np.linspace(0, T - 1, k)
            x = x * np.stack([np.interp(np.arange(T), xp, knots[:, j]) for j in range(C)], 1).astype(np.float32)
        if c['axis_jitter_std'] > 0:
            x = x + rng.normal(0.0, c['axis_jitter_std'], size=(1, C)).astype(np.float32)
        if c['gauss_noise_std'] > 0:
            x = x + rng.normal(0.0, c['gauss_noise_std'], size=x.shape).astype(np.float32)
        drop = rng.random(C) < c['channel_dropout_p']
        if drop.any():
            x[:, drop] = 0.0
        return x
