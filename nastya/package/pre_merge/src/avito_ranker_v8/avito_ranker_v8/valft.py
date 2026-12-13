from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time

import numpy as np
import polars as pl
import torch

from avito_ranker_v2 import common as C
from avito_ranker_v2.infer import autocast, pick_device
from avito_ranker_v2.model import store_kwargs, to_device
from avito_ranker_v7.train import ema_update, plan_batches

from .agepop import META as AGE_META
from .e4 import E4Store, click_vs_negatives
from .e5 import Contour, FusionRanker
from .train import load_model, make_opt, score_feeds


def member_kw(cfg: dict) -> dict:
    """store keywords of a checkpoint's inputs (as train._export)"""
    kw = store_kwargs(cfg)
    kw['crosspop'] = bool(cfg.get('crosspop'))
    if cfg.get('future'):
        kw['future'] = True
    if cfg.get('offset'):
        kw['offset'] = cfg['offset']
    if cfg.get('pop_ages'):
        kw['pop_age'] = tuple(cfg['pop_ages'])
    return kw


def eval_stores(cfg: dict, kw: dict) -> dict:
    """val / val_k4 / val_k7 / test stores exactly as train._export builds them for this checkpoint"""
    out = {'val': E4Store(C.STORE / 'val', cfg['lmax'], **kw), 'test': E4Store(C.STORE / 'test', cfg['lmax'], **kw)}
    if cfg.get('pop_ages'):
        for k in (4, 7):
            out[f'val_k{k}'] = E4Store(C.STORE / 'val', cfg['lmax'], pop_k=k, **kw)
    elif (
        cfg.get('crosspop')
        and (C.STORE / AGE_META).exists()
        and all((C.STORE / 'val' / f'crosspop_k{k}{sfx}.npy').exists() for k in (4, 7) for sfx in ('', '_alt'))
    ):
        for k in (4, 7):
            out[f'val_k{k}'] = E4Store(
                C.STORE / 'val', cfg['lmax'], pop_k=k, **{**kw, 'crosspop': True, 'pop_age': (2,)}
            )
    return out


def _hash(x: np.ndarray) -> np.ndarray:
    return ((x.astype(np.uint64) * np.uint64(2654435761)) % np.uint64(2**32)).astype(np.int64)


def val_folds(st, kind: str, k: int) -> np.ndarray:
    """fold of every feed of the val store"""
    if kind == 'day':
        day = (np.asarray(st.ts).astype(np.int64) + 3 * 3600) // 86400
        return (day >= C.VAL_B_DAY).astype(np.int64)
    users = np.asarray(st.user_id).astype(np.int64)
    feeds = np.asarray(st.feed_id).astype(np.int64)
    return np.where(users == 0, _hash(feeds + 10**9), _hash(users)) % k


def views(model, arch: str) -> dict:
    if isinstance(model, FusionRanker):
        return {'e5': model, 'e5c': Contour(model, 'collab'), 'e5j': Contour(model, 'content')}
    return {arch: model}


def step_loss(model, b) -> torch.Tensor:
    cv, y = b['c_valid'], b['tgt']
    if isinstance(model, FusionRanker):
        p = model.parts(b)
        return click_vs_negatives(p['score'].float(), y, cv) + 0.5 * (
            click_vs_negatives(p['s_e'].float(), y, cv) + click_vs_negatives(p['s_j'].float(), y, cv)
        )
    s = model(b)
    s = s[0] if isinstance(s, tuple) else s
    return click_vs_negatives(s.float(), y, cv)


def finetune(base, st, feeds: np.ndarray, a, dev, seed: int):
    """the EMA of a copy of `base` fine-tuned on the given val feeds; (model, steps)"""
    model = copy.deepcopy(base).to(dev).train()
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    rng = np.random.default_rng(seed)
    plan = [bb for _ in range(a.epochs) for bb in plan_batches(st, a.budget, rng, feeds=feeds, max_b=a.max_b)]
    total = len(plan)
    if a.lr <= 0 or total == 0:
        return ema, 0
    opt = make_opt(model, a.lr, a.wd)
    m_par = [p for p in model.parameters() if p.requires_grad]
    e_par = [p for p, q in zip(ema.parameters(), model.parameters()) if q.requires_grad]
    torch.manual_seed(seed)
    for step, bb in enumerate(plan, 1):
        lr = a.lr * (
            step / a.warmup
            if step <= a.warmup
            else 0.5 * (1 + math.cos(math.pi * (step - a.warmup) / max(1, total - a.warmup)))
        )
        for g in opt.param_groups:
            g['lr'] = lr
        b = to_device(st.batch_np(bb), dev)
        b.pop('xc_alt', None)
        with autocast(dev, a.amp):
            loss = step_loss(model, b)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m_par, 1.0)
        opt.step()
        ema_update(e_par, m_par, a.ema, step)
    return ema, total


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('member')
    ap.add_argument('--out', default=None)
    ap.add_argument('--folds', default='user', choices=['user', 'day'])
    ap.add_argument('--k', type=int, default=5)
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--wd', type=float, default=0.01)
    ap.add_argument('--warmup', type=int, default=10)
    ap.add_argument('--ema', type=float, default=0.95)
    ap.add_argument('--budget', type=int, default=48000)
    ap.add_argument('--score_budget', type=int, default=24000)
    ap.add_argument('--max_b', type=int, default=128)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--amp', default='bf16', choices=['off', 'bf16'])
    ap.add_argument('--device', default='auto')
    a = ap.parse_args(argv)
    if a.folds == 'user' and not 2 <= a.k <= 20 or not 0 < a.ema < 1 or a.epochs < 1 or a.lr < 0:
        ap.error('--k in 2..20, 0 < --ema < 1, --epochs >= 1, --lr >= 0')
    out = a.out or f'ft_{a.member}'
    dev = pick_device(a.device)
    t0 = time.time()
    log = lambda m: print(f'[{time.time() - t0:7.0f}s] {m}', flush=True)
    base, cfg = load_model(a.member, 'cpu')
    base.eval()
    arch = cfg.get('arch', 'e4')
    kw = member_kw(cfg)
    stores = eval_stores(cfg, kw)
    va = stores['val']
    fold = val_folds(va, a.folds, a.k)
    K = int(fold.max()) + 1
    labelled = np.add.reduceat(np.asarray(va.tgt).astype(np.int64), np.asarray(va.c_off[:-1])) > 0
    log(
        f'member {a.member} ({cfg.get("arch")}), out {out}: {va.n} val feeds, {K} folds ({a.folds}), sizes {np.bincount(fold).tolist()}; '
        f'views {list(views(base, arch))}; epochs {a.epochs}, lr {a.lr}, ema {a.ema}'
    )
    parts = {split: {v: [] for v in views(base, arch)} for split in stores}
    test_sum = {v: None for v in views(base, arch)}
    meta = {'member': a.member, 'out': out, 'folds': a.folds, 'K': K, 'args': vars(a), 'per_fold': []}
    for f in range(K):
        train_feeds = np.flatnonzero((fold != f) & labelled)
        held = np.flatnonzero(fold == f)
        ft, steps = finetune(base, va, train_feeds, a, dev, a.seed * 1000 + f)
        for v, net in views(ft, arch).items():
            for split in ('val', 'val_k4', 'val_k7'):
                if split in stores:
                    parts[split][v].append(
                        score_feeds(net, stores[split], held, dev, 'off', a.workers, a.score_budget).drop('target')
                    )
            fr = score_feeds(
                net, stores['test'], np.arange(stores['test'].n), dev, 'off', a.workers, a.score_budget
            ).drop('target')
            test_sum[v] = fr if test_sum[v] is None else test_sum[v].with_columns(pl.col('score') + fr['score'])
        meta['per_fold'].append(
            {'fold': f, 'train_feeds': int(len(train_feeds)), 'held_feeds': int(len(held)), 'steps': steps}
        )
        log(f'fold {f}: trained on {len(train_feeds)} feeds ({steps} steps), scored {len(held)} held-out feeds + test')
        del ft
        if dev.type == 'cuda':
            torch.cuda.empty_cache()
    for v in views(base, arch):
        for split in parts:
            if split == 'test':
                df = test_sum[v].with_columns(pl.col('score') / K)
            else:
                df = pl.concat(parts[split][v])
                assert (
                    df.height == len(stores[split].item)
                    and df.select(pl.struct('feed_id', 'item_id').n_unique()).item() == df.height
                ), f'{split} {v}: every val row exactly once'
            p = C.art(f'{v}_{out}_{split}.parquet')
            df.write_parquet(p.with_suffix('.tmp'))
            os.replace(p.with_suffix('.tmp'), p)
            log(f'{split} {v}: {df.height} rows -> {p.name}')
    C.art(f'valft_{out}.json').write_text(json.dumps(meta, indent=1, default=str))
    log('done')
    return meta


if __name__ == '__main__':
    main()
