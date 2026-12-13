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
from avito_ranker_v2.model import to_device
from avito_ranker_v7.train import ema_update, plan_batches
from avito_ranker_v8.e5 import FusionRanker
from avito_ranker_v8.train import load_model, make_opt, score_feeds
from avito_ranker_v8.valft import eval_stores, member_kw, val_folds, views

MASK = -1e4


def align(st, path) -> np.ndarray:
    """teacher target of every candidate row of the store, in the store's row order"""
    t = (
        pl.read_parquet(path)
        .select(pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), pl.col('score').cast(pl.Float32))
        .group_by('feed_id', 'item_id')
        .agg(pl.col('score').mean())
    )
    k = pl.DataFrame(
        {
            'feed_id': np.repeat(np.asarray(st.feed_id).astype(np.int64), np.asarray(st.M).astype(np.int64)),
            'item_id': np.asarray(st.item).astype(np.int64),
        }
    ).with_row_index('_r')
    j = k.join(t, on=['feed_id', 'item_id'], how='left').sort('_r')
    assert j.height == k.height == len(st.item), (j.height, k.height, len(st.item))
    assert j['score'].null_count() == 0, f'{path}: {j["score"].null_count()} candidate rows without a teacher target'
    out = j['score'].to_numpy().astype(np.float32)
    assert np.isfinite(out).all()
    return out


def soft_ce(scores: torch.Tensor, teacher: torch.Tensor, valid: torch.Tensor, temp: float) -> torch.Tensor:
    q = torch.softmax((teacher.float() / temp).masked_fill(~valid, MASK), dim=1)
    logp = torch.log_softmax(scores.float().masked_fill(~valid, MASK), dim=1)
    return -(q * logp).masked_fill(~valid, 0.0).sum(1).mean()


def step_loss(model, b: dict, teacher: torch.Tensor, temp: float, contours: float) -> torch.Tensor:
    cv = b['c_valid']
    if isinstance(model, FusionRanker):
        p = model.parts(b)
        loss = soft_ce(p['score'], teacher, cv, temp)
        if contours > 0:
            loss = loss + contours * (soft_ce(p['s_e'], teacher, cv, temp) + soft_ce(p['s_j'], teacher, cv, temp))
        return loss
    s = model(b)
    s = s[0] if isinstance(s, tuple) else s
    return soft_ce(s, teacher, cv, temp)


def teacher_batch(st, teach: np.ndarray, bb, width: int) -> np.ndarray:
    T = np.zeros((len(bb), width), np.float32)
    for r, f in enumerate(bb):
        T[r, : st.M[f]] = teach[st.c_off[f] : st.c_off[f + 1]]
    return T


def finetune(base, stores: dict, teach: dict, feeds: dict, a, dev, seed: int, log):
    model = copy.deepcopy(base).to(dev).train()
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    rng = np.random.default_rng(seed)
    plan = []
    for _ in range(a.epochs):
        ep = [
            (s, bb)
            for s in sorted(feeds)
            for bb in plan_batches(stores[s], a.budget, rng, feeds=feeds[s], max_b=a.max_b)
        ]
        plan += [ep[i] for i in rng.permutation(len(ep))]
    if a.max_steps:
        plan = plan[: a.max_steps]
    total = len(plan)
    if a.lr <= 0 or total == 0:
        return ema, 0, (float('nan'), float('nan'))
    opt = make_opt(model, a.lr, a.wd)
    m_par = [p for p in model.parameters() if p.requires_grad]
    e_par = [p for p, q in zip(ema.parameters(), model.parameters()) if q.requires_grad]
    torch.manual_seed(seed)
    losses = []
    for step, (s, bb) in enumerate(plan, 1):
        lr = a.lr * (
            step / a.warmup
            if step <= a.warmup
            else 0.5 * (1 + math.cos(math.pi * (step - a.warmup) / max(1, total - a.warmup)))
        )
        for g in opt.param_groups:
            g['lr'] = lr
        st = stores[s]
        b = to_device(st.batch_np(bb), dev)
        b.pop('xc_alt', None)
        T = torch.from_numpy(teacher_batch(st, teach[s], bb, b['c_valid'].shape[1])).to(dev)
        with autocast(dev, a.amp):
            loss = step_loss(model, b, T, a.kd_temp, a.contours)
        if not torch.isfinite(loss):
            raise RuntimeError(f'non-finite loss at step {step}')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m_par, 1.0)
        opt.step()
        ema_update(e_par, m_par, a.ema, step)
        losses.append(float(loss.detach()))
        if step % a.log_every == 0 or step == total:
            log(f'   step {step}/{total} loss {np.mean(losses[-a.log_every :]):.4f} lr {lr:.2e}')
    k = max(1, total // 10)
    return ema, total, (float(np.mean(losses[:k])), float(np.mean(losses[-k:])))


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('member')
    ap.add_argument('--out', required=True)
    ap.add_argument('--teacher_val', required=True)
    ap.add_argument('--teacher_test', required=True)
    ap.add_argument('--k', type=int, default=4)
    ap.add_argument(
        '--transductive',
        action='store_true',
        help='one model on ALL val + test feeds; its val scores are not out of fold',
    )
    ap.add_argument('--no_test', action='store_true', help='ablation: distil on the val folds only')
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--lr', type=float, default=5e-5)
    ap.add_argument('--wd', type=float, default=0.01)
    ap.add_argument('--warmup', type=int, default=20)
    ap.add_argument('--ema', type=float, default=0.99)
    ap.add_argument('--kd_temp', type=float, default=1.0)
    ap.add_argument('--contours', type=float, default=0.5)
    ap.add_argument('--budget', type=int, default=24000)
    ap.add_argument('--score_budget', type=int, default=24000)
    ap.add_argument('--max_b', type=int, default=128)
    ap.add_argument('--max_steps', type=int, default=0)
    ap.add_argument(
        '--smoke',
        type=int,
        default=0,
        help='N > 0: N feeds per store and fold (code path check only, no merged output)',
    )
    ap.add_argument(
        '--views', default='e5', help='comma list of exported views (E5: e5 fused, e5c, e5j); the single network = e5'
    )
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--log_every', type=int, default=100)
    ap.add_argument('--amp', default='bf16', choices=['off', 'bf16'])
    ap.add_argument('--device', default='auto')
    a = ap.parse_args(argv)
    if not 2 <= a.k <= 20 or not 0 < a.ema < 1 or a.epochs < 1 or a.lr < 0 or a.kd_temp <= 0:
        ap.error('--k in 2..20, 0 < --ema < 1, --epochs >= 1, --lr >= 0, --kd_temp > 0')
    dev = pick_device(a.device)
    t0 = time.time()
    log = lambda m: print(f'[{time.time() - t0:7.0f}s] {m}', flush=True)
    base, cfg = load_model(a.member, 'cpu')
    base.eval()
    arch = cfg.get('arch', 'e4')
    stores = eval_stores(cfg, member_kw(cfg))
    va, te = stores['val'], stores['test']
    teach = {'val': align(va, a.teacher_val), 'test': align(te, a.teacher_test)}
    vw = {v: None for v in views(base, arch) if v in a.views.split(',')}
    assert vw, f'no view of {list(views(base, arch))} in --views {a.views}'
    fold = np.zeros(va.n, np.int64) if a.transductive else val_folds(va, 'user', a.k)
    K = 1 if a.transductive else int(fold.max()) + 1
    log(
        f'member {a.member} ({arch}), out {a.out}: val {va.n} feeds / test {te.n} feeds, {"transductive" if a.transductive else f"{K} user folds, sizes {np.bincount(fold).tolist()}"}; '
        f'views {list(vw)}; epochs {a.epochs}, lr {a.lr}, ema {a.ema}, temp {a.kd_temp}, contours {a.contours}, budget {a.budget}; stores {list(stores)}'
    )
    meta = {'member': a.member, 'out': a.out, 'K': K, 'args': vars(a), 'per_fold': []}
    part = lambda f, split, v: C.art(f'tdftpart_{a.out}_f{f}_{split}_{v}.parquet')
    splits = [s for s in ('val', 'val_k4', 'val_k7') if s in stores]
    for f in range(K):
        if not a.smoke and all(part(f, s, v).exists() for s in splits + ['test'] for v in vw):
            log(f'fold {f}: parts found, skipped')
            continue
        held = np.arange(va.n) if a.transductive else np.flatnonzero(fold == f)
        feeds = {'val': np.arange(va.n) if a.transductive else np.flatnonzero(fold != f)}
        if not a.no_test:
            feeds['test'] = np.arange(te.n)
        test_feeds = np.arange(te.n)
        if a.smoke:
            feeds = {s: x[: a.smoke] for s, x in feeds.items()}
            held = held[: a.smoke]
            test_feeds = test_feeds[: a.smoke]
        ft, steps, (l0, l1) = finetune(base, stores, teach, feeds, a, dev, a.seed * 1000 + f, log)
        for v, net in views(ft, arch).items():
            if v not in vw:
                continue
            for split in splits:
                fr = score_feeds(net, stores[split], held, dev, 'off', a.workers, a.score_budget).drop('target')
                fr.write_parquet(part(f, split, v).with_suffix('.tmp'))
                os.replace(part(f, split, v).with_suffix('.tmp'), part(f, split, v))
            fr = score_feeds(net, te, test_feeds, dev, 'off', a.workers, a.score_budget).drop('target')
            fr.write_parquet(part(f, 'test', v).with_suffix('.tmp'))
            os.replace(part(f, 'test', v).with_suffix('.tmp'), part(f, 'test', v))
        meta['per_fold'].append(
            {
                'fold': f,
                'train_feeds': {s: int(len(x)) for s, x in feeds.items()},
                'held_feeds': int(len(held)),
                'steps': steps,
                'loss_first_tenth': l0,
                'loss_last_tenth': l1,
            }
        )
        log(
            f'fold {f}: distilled on { ({s: len(x) for s, x in feeds.items()}) } feeds ({steps} steps, loss {l0:.4f} -> {l1:.4f}), scored {len(held)} held-out val feeds + test'
        )
        del ft
        if dev.type == 'cuda':
            torch.cuda.empty_cache()
    if a.smoke:
        log('smoke done (parts only)')
        return meta
    for v in vw:
        for split in splits + ['test']:
            frs = [pl.read_parquet(part(f, split, v)) for f in range(K)]
            if split == 'test':
                df = frs[0].with_columns(sum(x['score'] for x in frs) / K)
                assert all(
                    (x['feed_id'] == frs[0]['feed_id']).all() and (x['item_id'] == frs[0]['item_id']).all() for x in frs
                )
            else:
                df = pl.concat(frs)
                assert (
                    df.height == len(stores[split].item)
                    and df.select(pl.struct('feed_id', 'item_id').n_unique()).item() == df.height
                ), f'{split} {v}: every val row exactly once'
            p = C.art(f'{v}_{a.out}_{split}.parquet')
            df.write_parquet(p.with_suffix('.tmp'))
            os.replace(p.with_suffix('.tmp'), p)
            log(f'{split} {v}: {df.height} rows -> {p.name}')
    C.art(f'tdft_{a.out}.json').write_text(json.dumps(meta, indent=1, default=str))
    log('done')
    return meta


if __name__ == '__main__':
    main()
