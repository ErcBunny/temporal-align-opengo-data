"""Train the shared L/R sync encoder (audit_core.lr_model.MoCoV3): AdamW, warmup and cosine learning rate, mixed
precision, the key encoder's momentum update, early stopping, on the corpus's usable windows of the training
subjects (audit_core.lr_windows.ContrastiveWindows).

Each epoch is scored on fixed validation windows (the validation subjects): per window the zero-lag score in sync
against the score at negatives.n_per_item shifts drawn like the training's; val_auc (the AUROC of in-sync against
shifted) picks best.pt, as the sync score is thresholded on it. Writes to paths.out: config.yaml, norm.npz, split.csv,
metrics.csv, best.pt, last.pt and saved corpus tables/arrays. The saved corpus
keeps the actual inputs used by later calibration."""

import math

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from . import corpus
from .settings import resolve
from audit_core.lr_windows import ContrastiveWindows, Sessions, sample_deltas, split_subjects, stride_s
from audit_core import lr_snapshot


def runs_of(data, split, which):
    """[(L, R)] of the runs whose subject is in split ``which``, and their rows."""
    out, rows = [], []
    for dataset, (L, R, table) in data.items():
        for r in table.itertuples():
            if split[(dataset, r.subject)] == which:
                out.append((L[r.start:r.start + r.length], R[r.start:r.start + r.length]))
                rows.append(r)
    return out, rows


def lr_at(step, total, warmup, base):
    if step < warmup:
        return base * (step + 1) / max(warmup, 1)
    return 0.5 * base * (1 + math.cos(math.pi * (step - warmup) / max(total - warmup, 1)))


def val_bank(sessions, cfg, n=2048, seed=1234):
    """Fixed validation items: (left window, right window in sync, shifted right windows) of full-length usable
    windows."""
    rng = np.random.default_rng(seed)
    T = cfg['data']['window_samples']
    full = [k for k, it in enumerate(sessions.items) if it[2] == T]
    if not full:
        raise SystemExit(f'validation: no run with a usable window of {T} samples (data.window_samples)')
    w = np.array([len(sessions.cands[k]) for k in full], float)
    Ls, Rp, Rn = [], [], []
    for k in rng.choice(full, size=n, p=w / w.sum()):
        L, R, win, force = sessions.items[k]
        s = int(rng.choice(sessions.cands[k]))
        stride = stride_s(force[s:s + win].astype(np.float64), 1000 / cfg['data']['grid_ms'])
        d = sample_deltas(rng, cfg, stride, sessions.room)
        Ls.append(L[s:s + win].T)
        Rp.append(R[s:s + win].T)
        Rn.append(np.stack([R[s + x:s + x + win].T for x in d]))
    f = lambda a: torch.from_numpy(np.ascontiguousarray(np.stack(a), np.float32))
    return f(Ls), f(Rp), f(Rn)


@torch.no_grad()
def val_scores(model, bank, device, batch=256):
    """The AUROC of the zero-lag score in sync against shifted, and the share of windows whose in-sync score beats
    every shifted one."""
    from audit_core.lr_model import align_hard, align_pair
    Ls, Rp, Rn = bank
    pos, neg = [], []
    for a in range(0, len(Ls), batch):
        q = model.query_seq(Ls[a:a + batch].to(device))
        pos.append(align_pair(q, model.key_seq(Rp[a:a + batch].to(device))).float().cpu())
        rn = Rn[a:a + batch]
        k = model.key_seq(rn.flatten(0, 1).to(device)).view(rn.shape[0], rn.shape[1], *q.shape[1:])
        neg.append(align_hard(q, k).float().cpu())
    pos, neg = torch.cat(pos).numpy(), torch.cat(neg).numpy()
    from sklearn.metrics import roc_auc_score
    y = np.concatenate([np.ones(len(pos)), np.zeros(neg.size)])
    auc = roc_auc_score(y, np.concatenate([pos, neg.ravel()]))
    return float(auc), float((pos[:, None] > neg).all(axis=1).mean())


def train(cfg, config_path):
    from audit_core.lr_model import MoCoV3, compute_norm_stats
    out = resolve(cfg['paths']['out'])
    out.mkdir(parents=True, exist_ok=True)
    from audit_core.runner import copy_config
    copy_config(config_path, out / 'config.yaml')
    from audit_core.device import resolve as execution_device
    device = execution_device()
    torch.manual_seed(cfg['data']['seed'])

    data = corpus.load(cfg)
    lr_snapshot.capture(out, resolve(cfg['paths']['corpus']), data)
    table = pd.concat([t for _, _, t in data.values()], ignore_index=True)
    split = split_subjects(table, cfg)
    pd.DataFrame([dict(dataset=d, subject=s, split=v) for (d, s), v in split.items()]).to_csv(out / 'split.csv',
                                                                                               index=False)
    train_runs, _ = runs_of(data, split, 'train')
    val_runs, _ = runs_of(data, split, 'val')
    norm = compute_norm_stats(train_runs, len(cfg['_channels']))
    norm.save(out / 'norm.npz')
    tr, va = Sessions(train_runs, cfg, norm), Sessions(val_runs, cfg, norm)
    print(f'train: {len(tr.items)} runs with usable windows ({sum(map(len, tr.cands))} window starts); '
          f'val: {len(va.items)}', flush=True)

    tc = cfg['train']
    ds = ContrastiveWindows(tr, cfg, tc['windows_per_epoch'], seed=cfg['data']['seed'])
    # Pinned staging buffers exist only for CUDA; MPS shares unified memory and ignores them.
    dl = DataLoader(ds, batch_size=tc['batch_size'], num_workers=tc['num_workers'], drop_last=True,
                    pin_memory=device == 'cuda', persistent_workers=tc['num_workers'] > 0,
                    worker_init_fn=ds.worker_init)
    bank = val_bank(va, cfg)
    model = MoCoV3(cfg).to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=tc['lr'],
                            weight_decay=tc['weight_decay'])
    scaler = torch.amp.GradScaler('cuda', enabled=tc['amp'] and device == 'cuda')
    steps = len(dl)
    total, warmup = tc['epochs'] * steps, tc['warmup_epochs'] * steps
    es = tc['early_stop']
    rows, best, es_best, wait, gstep = [], -1.0, -1.0, 0, 0
    for ep in range(tc['epochs']):
        model.train()
        # Accumulate on the device: a per-iteration float() would synchronize the GPU every step.
        run_loss = torch.zeros((), device=device)
        run_top1 = torch.zeros((), device=device)
        for it, batch in enumerate(dl):
            lr = lr_at(gstep, total, warmup, tc['lr'])
            for g in opt.param_groups:
                g['lr'] = lr
            b = {k: batch[k].to(device, non_blocking=True) for k in ('l', 'r_pos', 'r_neg', 'valid_len')}
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=tc['amp'] and device == 'cuda'):
                loss, stats = model(b)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            model.momentum_update()
            run_loss += stats['loss'].detach()
            run_top1 += stats['top1'].detach()
            gstep += 1
            if it % tc['log_every'] == 0:
                print(f'  ep{ep:03d} it{it:04d} loss {float(stats["loss"]):.4f} top1 {float(stats["top1"]):.3f} '
                      f'lr {lr:.2e}', flush=True)
        model.eval()
        auc, top = val_scores(model, bank, device)
        rows.append(dict(epoch=ep, train_loss=float(run_loss) / steps, train_top1=float(run_top1) / steps,
                         val_auc=auc, val_top=top, lr=lr))
        pd.DataFrame(rows).to_csv(out / 'metrics.csv', index=False)
        print(f'[epoch {ep:03d}] loss {rows[-1]["train_loss"]:.4f} top1 {rows[-1]["train_top1"]:.3f} | val AUROC '
              f'{auc:.4f}, in-sync beats all shifted {top:.3f}', flush=True)
        state = {'model': model.state_dict(), 'epoch': ep}
        torch.save(state, out / 'last.pt')
        if auc > best:
            best = auc
            torch.save(state, out / 'best.pt')
        if es['enable']:
            if auc > es_best + es['min_delta']:
                es_best, wait = auc, 0
            else:
                wait += 1
            if ep + 1 >= es['min_epochs'] and wait >= es['patience']:
                print(f'early stop at epoch {ep} (best val AUROC {best:.4f})', flush=True)
                break
    return out
