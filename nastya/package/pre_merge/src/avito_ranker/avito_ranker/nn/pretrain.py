from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from .histories import HistoryStore
from .model import HistoryEncoder


def pick_device(name: str = 'auto') -> torch.device:
    if name != 'auto':
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('mps' if torch.backends.mps.is_available() else 'cpu')


class Batcher:
    """Turns store rows into model tensors; the int8 table lives on the device for cheap gathers."""

    def __init__(self, store: HistoryStore, device: torch.device):
        self.store, self.device = store, device
        self.emb = torch.from_numpy(store.emb).to(device)

    def embed(self, tok: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(tok.astype(np.int64)).to(self.device)
        e = self.emb[t.clamp(min=0)].float()
        e = torch.nn.functional.normalize(e, dim=-1)
        return e * (t >= 0).unsqueeze(-1).float()

    def tensors(self, rows: np.ndarray) -> dict[str, torch.Tensor]:
        s = self.store
        tok = s.tok[rows]
        to = lambda a: torch.from_numpy(a.astype(np.int64)).to(self.device)
        return {
            'e': self.embed(tok),
            'etype': to(s.etype[rows]),
            'source': to(s.source[rows]),
            'cat': to(s.cat[rows]),
            'valid': torch.from_numpy(tok >= 0).to(self.device),
            'tok': to(tok),
        }


def pretrain(
    store: HistoryStore,
    model: HistoryEncoder,
    out_dir: Path,
    epochs: int = 1,
    batch_size: int = 256,
    lr: float = 1e-3,
    n_neg: int = 512,
    type1_weight: float = 2.0,
    device: str = 'auto',
    seed: int = 0,
    max_steps: int | None = None,
    log_every: int = 100,
) -> list[dict]:
    dev = pick_device(device)
    torch.manual_seed(seed)
    model.to(dev).train()
    batcher = Batcher(store, dev)
    rows_all = np.flatnonzero(store.length >= 2)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps_per_epoch = -(-len(rows_all) // batch_size)
    total = steps_per_epoch * epochs if max_steps is None else min(max_steps, steps_per_epoch * epochs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(total, 1), pct_start=0.05)
    rng = np.random.default_rng(seed)
    log, step, t0, window = [], 0, time.time(), []
    for epoch in range(epochs):
        order = rng.permutation(rows_all)
        for b in range(0, len(order), batch_size):
            if step >= total:
                break
            batch = batcher.tensors(order[b : b + batch_size])
            states = model(batch['e'], batch['etype'], batch['source'], batch['cat'], batch['valid'])

            pair = batch['valid'][:, :-1] & batch['valid'][:, 1:]
            s = states[:, :-1][pair]
            tgt_e, tgt_type, tgt_tok = batch['e'][:, 1:][pair], batch['etype'][:, 1:][pair], batch['tok'][:, 1:][pair]
            targets = model.item_tower(tgt_e)
            w = 1.0 + (type1_weight - 1.0) * (tgt_type == 1).float()
            loss = model.infonce(s, targets, w, n_neg, tgt_tok)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            window.append(float(loss.detach()))
            if step % log_every == 0 or step == total:
                rec = {
                    'epoch': epoch,
                    'step': step,
                    'loss': round(float(np.mean(window)), 4),
                    'tau': round(float(model.log_tau.detach().exp()), 4),
                    'seconds': round(time.time() - t0),
                }
                log.append(rec)
                window = []
                print(
                    f'  step {step}/{total} loss {rec["loss"]:.4f} tau {rec["tau"]:.3f} {rec["seconds"]}s', flush=True
                )
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            'state_dict': model.state_dict(),
            'hparams': {
                'd': model.d,
                'max_len': model.max_len,
                'n_layers': len(model.encoder.layers),
                'n_heads': model.encoder.layers[0].self_attn.num_heads,
            },
        },
        out_dir / 'encoder.pt',
    )
    (out_dir / 'pretrain_log.json').write_text(json.dumps(log, indent=1))
    return log


def load_encoder(path: Path, device: str = 'auto') -> HistoryEncoder:
    ck = torch.load(path, map_location='cpu')
    hp = ck['hparams']
    model = HistoryEncoder(d=hp['d'], n_layers=hp['n_layers'], n_heads=hp['n_heads'], max_len=hp['max_len'])
    model.load_state_dict(ck['state_dict'])
    return model.to(pick_device(device)).eval()
