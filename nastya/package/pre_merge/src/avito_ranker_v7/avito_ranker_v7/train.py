from __future__ import annotations

import argparse
import bisect
import copy
import json
import math
import os
import sys
import time

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F

from avito_ranker_v2 import common as C
from avito_ranker_v2.infer import autocast, frame, ordered_map, pick_device, write_submission
from avito_ranker_v2.model import Store, kd_loss, listwise_loss, production_order_loss, store_kwargs, to_device, unit

from .losses import two_level_kd, two_level_listwise
from .model import HCR, make_mask, ssl_terms

LEVELS = (17, 65, 129, 256)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--train', action='append', required=True, help='train store tag of avito-ranker-v2 (repeat)')
    ap.add_argument('--tag', default='pilot')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--d', type=int, default=256)
    ap.add_argument('--heads', type=int, default=8)
    ap.add_argument('--enc', type=int, default=4)
    ap.add_argument('--dec', type=int, default=4)
    ap.add_argument('--dropout', type=float, default=0.1)
    ap.add_argument('--lmax', type=int, default=256)
    ap.add_argument('--budget', type=int, default=24000, help='tokens per batch: feeds x (1 + Lmax + Mmax)')
    ap.add_argument('--max_b', type=int, default=192, help='feeds per batch at most')
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--wd', type=float, default=0.01)
    ap.add_argument('--cycles', type=int, default=3)
    ap.add_argument('--peak_decay', type=float, default=0.7)
    ap.add_argument(
        '--cycle_len', type=float, default=1.0, help='share of the train feeds in a cycle (smoke / pilot runs)'
    )
    ap.add_argument('--warmup', type=int, default=500)
    ap.add_argument('--ema', type=float, default=0.999)
    ap.add_argument('--stats', action='store_true')
    ap.add_argument('--stats_win', action='store_true')
    ap.add_argument('--aux', type=float, default=0.5)
    ap.add_argument('--aux_depth', type=int, default=30)
    ap.add_argument('--pos_dropout', type=float, default=0.3)
    ap.add_argument('--bce', type=float, default=0.0)
    ap.add_argument(
        '--hl_cat',
        type=float,
        default=1.0,
        help='weight of the CATEGORY term of the factorised click loss (losses.py); 1 / 1 = the plain listwise loss',
    )
    ap.add_argument(
        '--hl_item',
        type=float,
        default=1.0,
        help='weight of the ITEM-inside-the-category term of the factorised click loss',
    )
    ap.add_argument('--teacher', default=None)
    ap.add_argument('--kd', type=float, default=0.5)
    ap.add_argument('--kd_temp', type=float, default=1.0)
    ap.add_argument(
        '--ssl_w', type=float, default=0.3, help='weight of the InfoNCE term (0 with --ssl_cls 0 = no self-supervision)'
    )
    ap.add_argument('--ssl_cls', type=float, default=0.1, help='weight of the category + type terms')
    ap.add_argument('--mask_p', type=float, default=0.5, help='share of the ranking feeds whose history is masked')
    ap.add_argument('--mask_rate', type=float, default=0.15)
    ap.add_argument('--span_p', type=float, default=0.5)
    ap.add_argument('--span_max', type=int, default=8)
    ap.add_argument(
        '--extra', action='append', default=None, help='store whose HISTORIES join the self-supervision (val, test)'
    )
    ap.add_argument('--extra_every', type=int, default=4)
    ap.add_argument('--extra_w', type=float, default=1.0)
    ap.add_argument('--pre_steps', type=int, default=0)
    ap.add_argument('--pre_lr', type=float, default=5e-4)
    ap.add_argument('--pre_extra_every', type=int, default=3)
    ap.add_argument('--pre_nce', type=float, default=1.0)
    ap.add_argument('--pre_from', default=None, help='reuse pre_<TAG>.pt of another run instead of pretraining')
    ap.add_argument('--eval_every', type=int, default=10000)
    ap.add_argument('--ckpt_every', type=int, default=2000)
    ap.add_argument(
        '--gate', type=float, default=0.0, help='stop after cycle 1 if the EMA mean of the val days is below this'
    )
    ap.add_argument('--max_feeds', type=int, default=0)
    ap.add_argument('--max_steps', type=int, default=0)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--amp', default='off', choices=['off', 'bf16'])
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--proc_workers', action='store_true')
    ap.add_argument('--score_test', action='store_true')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument(
        '--stop_at', type=int, default=0, help='exit right after the checkpoint at this step (tests of --resume)'
    )
    return ap


def plan_batches(st: Store, budget: int, rng=None, feeds=None, max_b: int = 192, hist_only: bool = False) -> list:
    idx = np.arange(st.n) if feeds is None else np.asarray(feeds)
    if rng is not None:
        idx = idx[rng.permutation(len(idx))]
    L, M = st.L, (np.zeros_like(st.M) if hist_only else st.M)
    lv = np.digitize(L, LEVELS)
    out = []
    for k in range(0, len(idx), 4096):
        ch = idx[k : k + 4096]
        ch = ch[np.lexsort((L[ch] if hist_only else M[ch], lv[ch]))]
        Lc, Mc = L[ch].tolist(), M[ch].tolist()
        i = 0
        while i < len(ch):
            j, lm, mm = i, 0, 0
            while j < len(ch) and j - i < max_b:
                l2, m2 = max(lm, Lc[j]), max(mm, Mc[j])
                if j > i and (j - i + 1) * (1 + l2 + m2) > budget:
                    break
                lm, mm = l2, m2
                j += 1
            out.append(ch[i:j])
            i = j
    if rng is not None:
        out = [out[i] for i in rng.permutation(len(out))]
    return out


def hist_batch_np(st: Store, idx: np.ndarray) -> dict:
    """the history part of Store.batch_np (same arrays), without the candidates"""
    L = st.L[idx]
    Lm = max(int(L.max()), 1)
    k = np.arange(Lm)
    hv = k[None] < L[:, None]
    hi = np.where(hv, st.h_off[idx][:, None] + k[None], 0)
    he = st.h_eidx[hi]
    return dict(
        h_valid=hv & (he >= 0),
        h_any=hv,
        h_emb=st.emb[np.maximum(he, 0)],
        h_cat=st.h_cat[hi].astype(np.int64),
        h_typ=st.h_typ[hi].astype(np.int64),
        h_src=st.h_src[hi].astype(np.int64),
        u=st.uemb[idx],
    )


def extra_stream(stores: list, budget: int, n: int, seed: int, max_b: int) -> list:
    out, rng = [], np.random.default_rng(seed)
    while stores and len(out) < n:
        one = [
            (i, bb) for i, st in enumerate(stores) for bb in plan_batches(st, budget, rng, max_b=max_b, hist_only=True)
        ]
        out += [one[i] for i in rng.permutation(len(one))]
    return out[:n]


def pre_plan(trs: list, extras: list, a) -> list:
    rng = np.random.default_rng(a.seed + 31)
    n_x = a.pre_steps // a.pre_extra_every if extras else 0
    xs = extra_stream(extras, a.budget, n_x, a.seed + 37, a.max_b)
    sizes = np.array([st.n for st in trs], np.float64)
    ts = []
    while len(ts) < a.pre_steps - len(xs):
        i = int(rng.choice(len(trs), p=sizes / sizes.sum()))
        feeds = rng.choice(trs[i].n, min(4096, trs[i].n), replace=False)
        ts += [(i, bb) for bb in plan_batches(trs[i], a.budget, rng, feeds=feeds, max_b=a.max_b, hist_only=True)]
    plan, xi, ti = [], 0, 0
    for s in range(a.pre_steps):
        if xs and (s + 1) % a.pre_extra_every == 0 and xi < len(xs):
            plan.append(('x',) + xs[xi])
            xi += 1
        else:
            plan.append(('t',) + ts[ti])
            ti += 1
    return plan


def score_store(model: HCR, st: Store, device, amp: str = 'off', workers: int = 6, budget: int = 48000) -> np.ndarray:
    was = model.training
    model.eval()
    S = np.empty(len(st.item), np.float32)
    bl = plan_batches(st, budget, max_b=512)
    with torch.no_grad(), autocast(device, amp):
        for bi, nb in zip(bl, ordered_map(st.batch_np, bl, workers)):
            batch = to_device(nb, device)
            alt = batch.pop('xc_alt', None)
            s = model(batch).float()
            if alt is not None:
                batch['xc'] = alt
                s = (s + model(batch).float()) * 0.5
            s = s.cpu().numpy()
            M = st.M[bi]
            for r, f in enumerate(bi):
                S[st.c_off[f] : st.c_off[f + 1]] = s[r, : M[r]]
    model.train(was)
    assert np.isfinite(S).all(), 'non-finite scores'
    return S


def evaluate(
    model: HCR,
    va: Store,
    dev,
    amp: str,
    val_key,
    final: bool = False,
    workers: int = 6,
    budget: int = 48000,
    official: bool = False,
) -> dict:
    S = score_store(model, va, dev, 'off' if official else amp, workers, budget)
    fe = np.repeat(va.feed_id, va.M).astype(np.int64)
    Bm = C.msk_day(np.repeat(va.ts, va.M)) >= C.VAL_B_DAY
    metric_kwargs = {'pessimistic': True, 'full_depth': True} if official else {}
    res = {'all': round(float(C.ndcg_per_feed(fe, S, va.tgt, **metric_kwargs).mean()), 5)} if official else {}
    for h, m in (('A', ~Bm), ('B', Bm)):
        res[h] = round(float(C.ndcg_per_feed(fe[m], S[m], va.tgt[m], **metric_kwargs).mean()), 5) if m.any() else None
    if res['A'] is not None and res['B'] is not None:
        res['mean'] = round((res['A'] + res['B']) / 2, 5)
    if val_key is None or 'mean' not in res:
        return res
    df = pl.DataFrame({'feed_id': fe, 'item_id': va.item.astype(np.int64), 'score': S}).with_row_index('r')
    df = df.join(val_key.select('feed_id', 'item_id', 'key8'), on=['feed_id', 'item_id'], how='left').sort('r')
    if df['key8'].null_count():
        return res
    k8 = df['key8'].to_numpy()
    for h, m in (('A', ~Bm), ('B', Bm)):
        res['key' + h] = round(float(C.ndcg_per_feed(fe[m], k8[m], va.tgt[m], **metric_kwargs).mean()), 5)
    res['g'] = round(res['mean'] - (res['keyA'] + res['keyB']) / 2, 5)
    rk = df.select(
        (pl.col('score').rank().over('feed_id') / pl.len().over('feed_id')).alias('a'),
        (pl.col('key8').rank().over('feed_id') / pl.len().over('feed_id')).alias('b'),
    )
    res['rho'] = round(float(np.corrcoef(rk['a'], rk['b'])[0, 1]), 4)
    if final:
        r1 = df.select(
            pl.col('score').rank().over('feed_id').alias('r1'), pl.col('key8').rank().over('feed_id').alias('r0')
        )
        jit = 1e-6 * np.random.default_rng(0).random(len(df))
        res['blend'] = {}
        for w in (0.1, 0.2, 0.3, 0.5):
            mix = (1 - w) * r1['r0'].to_numpy() + w * r1['r1'].to_numpy() + jit
            for h, m in (('A', ~Bm), ('B', Bm)):
                res['blend'][f'w{w}_{h}'] = round(
                    float(C.ndcg_per_feed(fe[m], mix[m], va.tgt[m]).mean()) - res['key' + h], 5
                )
    return res


def save_model(model: HCR, cfg: dict, path) -> None:
    torch.save({'state': model.state_dict(), 'cfg': cfg}, path)


def load_model(tag: str, device) -> tuple[HCR, dict]:
    obj = torch.load(C.ART / f'model_{tag}.pt', map_location='cpu', weights_only=False)
    model = HCR.from_cfg(obj['cfg'])
    model.load_state_dict(obj['state'])
    return model.to(device), obj['cfg']


def write_scores(model: HCR, tag: str, stores: dict, dev, amp: str, log=print, workers: int = 6) -> None:
    for split, st in stores.items():
        fr = frame(st, score_store(model, st, dev, amp, workers))
        fr.write_parquet(C.art(f'v7_{tag}_{split}.parquet'))
        if split == 'test':
            write_submission(fr, C.art(f'sub_v7_{tag}.parquet'))
        log(
            f'{split}: {fr.height} rows -> v7_{tag}_{split}.parquet'
            + (f', sub_v7_{tag}.parquet' if split == 'test' else '')
        )


def lr_at(step: int, bounds: list, lr: float, decay: float, warm: int, floor: float = 0.02) -> float:
    k = min(bisect.bisect_left(bounds, step), len(bounds) - 1)
    lo = bounds[k - 1] if k else 0
    n, t, peak = bounds[k] - lo, step - lo, lr * decay**k
    w = max(1, min(warm, n // 10))
    if t <= w:
        return peak * t / w
    return peak * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * (t - w) / max(n - w, 1))))


def make_opt(model: HCR, lr: float, wd: float):
    """AdamW; weight decay on the matrices only (not on norms, biases, tokens, scales, embeddings)"""
    emb = {id(p) for m in model.modules() if isinstance(m, torch.nn.Embedding) for p in m.parameters()}
    dec = [p for p in model.parameters() if p.ndim >= 2 and id(p) not in emb]
    rest = [p for p in model.parameters() if p.ndim < 2 or id(p) in emb]
    return torch.optim.AdamW(
        [{'params': dec, 'weight_decay': wd}, {'params': rest, 'weight_decay': 0.0}], lr=lr, betas=(0.9, 0.98)
    )


def ema_update(e_par: list, m_par: list, decay: float, step: int) -> None:
    d = min(decay, (1 + step) / (10 + step))
    with torch.no_grad():
        torch._foreach_mul_(e_par, d)
        torch._foreach_add_(e_par, m_par, alpha=1 - d)


MAX_SKIPS = 20


def guarded_step(loss, opt, m_par: list, skipped: list, step: int, log) -> bool:
    opt.zero_grad(set_to_none=True)
    ok = bool(torch.isfinite(loss))
    if ok:
        loss.backward()
        ok = bool(torch.isfinite(torch.nn.utils.clip_grad_norm_(m_par, 1.0)))
    if ok:
        opt.step()
        return True
    opt.zero_grad(set_to_none=True)
    skipped.append(step)
    log(f'WARNING: step {step} skipped - non-finite loss or gradient ({len(skipped)} skipped so far)')
    if len(skipped) >= MAX_SKIPS:
        raise RuntimeError(f'{len(skipped)} non-finite steps (first {skipped[:5]}): the run is stopped')
    return False


def safe_listwise(s: torch.Tensor, b: dict) -> torch.Tensor:
    return listwise_loss(s, b) if bool((b['tgt'].sum(-1) > 0).any()) else s.sum() * 0.0


def hist_ssl(model: HCR, b: dict, a, gen, nce_w: float, p_feed: float = 1.0):
    """self-supervised loss of a history-only batch (every history masked) -> (loss, terms)"""
    he = unit(b['h_emb']) * b['h_valid'].unsqueeze(-1)
    mask = make_mask(b['h_any'], he, p_feed, a.mask_rate, a.span_p, a.span_max, gen)
    H, _, _ = model.encode({**b, 'h_valid': b['h_valid'] & ~mask}, mask)
    t = ssl_terms(model, H, b, mask, gen=gen)
    return nce_w * t['nce'] + a.ssl_cls * (t['cat'] + t['typ']), t


def pretrain(model: HCR, trs: list, extras: list, a, dev, log) -> None:
    done = C.art(f'pre_{a.pre_from or a.tag}.pt')
    if done.exists():
        obj = torch.load(done, map_location='cpu', weights_only=False)
        model.load_state_dict(obj['state'])
        log(f'pretraining: loaded {done.name} ({obj["steps"]} steps, nce {obj["nce"]:.3f})')
        return
    if a.pre_from:
        raise FileNotFoundError(f'{done} missing (--pre_from)')
    plan = pre_plan(trs, extras, a)
    ema = copy.deepcopy(model)
    for p in ema.parameters():
        p.requires_grad_(False)
    m_par, e_par = list(model.parameters()), list(ema.parameters())
    opt = make_opt(model, a.pre_lr, a.wd)
    ctl, start = C.art(f'prectl_{a.tag}.pt'), 0
    if a.resume and ctl.exists():
        ck = torch.load(ctl, map_location='cpu', weights_only=False)
        assert ck['pre_steps'] == a.pre_steps and ck['seed'] == a.seed, 'pretraining checkpoint of another run'
        model.load_state_dict(ck['model'])
        ema.load_state_dict(ck['ema'])
        opt.load_state_dict(ck['opt'])
        start = ck['step']
        log(f'pretraining: resumed from step {start}')
    stores = {'t': trs, 'x': extras}
    feed = ordered_map(
        lambda x: hist_batch_np(stores[x[0]][x[1]], x[2]), plan[start:], a.workers, processes=a.proc_workers
    )
    gen = torch.Generator(device=dev)
    run, t0, n0, skipped = None, time.time(), 0, []
    for step in range(start + 1, a.pre_steps + 1):
        b = to_device(next(feed), dev)
        gen.manual_seed(a.seed * 1000003 + 500000000 + step)
        for g in opt.param_groups:
            g['lr'] = lr_at(step, [a.pre_steps], a.pre_lr, 1.0, a.warmup, floor=0.1)
        with autocast(dev, a.amp):
            loss, t = hist_ssl(model, b, a, gen, a.pre_nce)
        if guarded_step(loss, opt, m_par, skipped, step, log):
            ema_update(e_par, m_par, a.ema, step)
        else:
            continue
        v = np.array([float(t['nce']), float(t['cat']), float(t['typ'])])
        run = v if run is None else 0.98 * run + 0.02 * v
        n0 += 1
        if step % 200 == 0:
            log(
                f'pretraining {step}/{a.pre_steps} nce {run[0]:.3f} cat {run[1]:.3f} typ {run[2]:.3f} | '
                f'{n0 / (time.time() - t0):.1f} steps/s'
            )
        if step % 5000 == 0 and step < a.pre_steps:
            tmp = ctl.with_suffix('.tmp')
            torch.save(
                {
                    'model': model.state_dict(),
                    'ema': ema.state_dict(),
                    'opt': opt.state_dict(),
                    'step': step,
                    'pre_steps': a.pre_steps,
                    'seed': a.seed,
                },
                tmp,
            )
            os.replace(tmp, ctl)
    feed.close()
    model.load_state_dict(ema.state_dict())
    torch.save(
        {'state': model.state_dict(), 'steps': a.pre_steps, 'nce': float(run[0]) if run is not None else float('nan')},
        done,
    )
    ctl.unlink(missing_ok=True)
    log(f'pretraining done: {a.pre_steps} steps, nce {run[0]:.3f} -> {done.name}; ranking starts from the EMA weights')


def main(argv=None) -> dict:
    a = parser().parse_args(argv)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = pick_device(a.device)
    t0 = time.time()
    log = lambda m: print(f'[{time.time() - t0:7.0f}s] {m}', flush=True)
    scfg = {'stats': bool(a.stats or a.stats_win), 'stats_win': bool(a.stats_win)}
    kw = store_kwargs(scfg)
    trs = [Store(C.STORE / t, a.lmax, seed=a.seed, teacher=a.teacher, **kw) for t in a.train]
    va = Store(C.STORE / 'val', a.lmax, **kw)
    ext_kw = {**kw, 'stats': None}
    extras = [va if t == 'val' else Store(C.STORE / t, a.lmax, **ext_kw) for t in (a.extra or [])]
    ssl_on = a.ssl_w > 0 or a.ssl_cls > 0
    cfg = {
        **scfg,
        'n_x': int(va.n_x),
        'd': a.d,
        'heads': a.heads,
        'enc': a.enc,
        'dec': a.dec,
        'dropout': a.dropout,
        'aux': a.aux > 0,
        'lmax': a.lmax,
    }
    model = HCR.from_cfg(cfg).to(dev)
    log(
        f'train feeds {sum(s.n for s in trs)} in {len(trs)} stores, val {va.n}, device {dev}, amp {a.amp}, inputs per candidate '
        f'{va.n_x}, params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M (d {a.d}, {a.enc}+{a.dec} blocks), '
        f'self-supervision {"on" if ssl_on else "off"}'
        + (f', extra histories {a.extra} every {a.extra_every}' if extras else '')
        + (f', pretraining {a.pre_steps} steps' if a.pre_steps or a.pre_from else '')
        + (f', teacher {a.teacher} (w {a.kd})' if a.teacher else '')
    )
    ckpt_path = C.art(f'ckpt_{a.tag}.pt')
    resuming = a.resume and ckpt_path.exists()
    if (a.pre_steps > 0 or a.pre_from) and not resuming:
        pretrain(model, trs, extras, a, dev, log)
    ema = copy.deepcopy(model)
    for p in ema.parameters():
        p.requires_grad_(False)
    m_par, e_par = list(model.parameters()), list(ema.parameters())
    kp = C.ART / 'key8_val.parquet'
    val_key = pl.read_parquet(kp) if kp.exists() else None

    rng = np.random.default_rng(a.seed)
    plan, bounds = [], []
    for ep in range(a.cycles):
        cyc = []
        for i, st in enumerate(trs):
            feeds = rng.choice(st.n, min(a.max_feeds, st.n), replace=False) if a.max_feeds else None
            bl = plan_batches(st, a.budget, rng, feeds=feeds, max_b=a.max_b)
            cyc += [(i, bb, ep) for bb in bl[: max(1, int(len(bl) * a.cycle_len))]]
        plan += [cyc[i] for i in rng.permutation(len(cyc))]
        bounds.append(len(plan))
    if a.max_steps:
        bounds = [max(k + 1, int(round(x * a.max_steps / len(plan)))) for k, x in enumerate(bounds)]
        bounds[-1] = max(bounds[-1], min(a.max_steps, len(plan)))
        plan = plan[: bounds[-1]]
    total = len(plan)
    xs = extra_stream(extras, a.budget, total // a.extra_every + 1, a.seed + 41, a.max_b) if (extras and ssl_on) else []
    items = [
        (p, xs[(s + 1) // a.extra_every - 1] if xs and (s + 1) % a.extra_every == 0 else None)
        for s, p in enumerate(plan)
    ]
    opt = make_opt(model, a.lr, a.wd)
    start, cyc_res = 0, {}
    if resuming:
        ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        keys = [
            k
            for k in vars(a)
            if k
            not in (
                'resume',
                'stop_at',
                'workers',
                'proc_workers',
                'device',
                'score_test',
                'eval_every',
                'ckpt_every',
                'gate',
            )
        ]
        diff = [k for k in keys if ck['args'].get(k) != getattr(a, k)]
        assert ck['total'] == total and not diff, f'checkpoint of another run (differs in {diff or "the batch plan"})'
        model.load_state_dict(ck['model'])
        ema.load_state_dict(ck['ema'])
        opt.load_state_dict(ck['opt'])
        torch.set_rng_state(ck['torch_rng'])
        start, cyc_res = ck['step'], ck['cycles']
        log(f'resumed from step {start}')
    log(
        f'steps {total} in {a.cycles} cycles (ends {bounds}), from {start}; feeds per step '
        f'{sum(len(p[1]) for p in plan) / max(total, 1):.1f}'
    )

    def checkpoint(step):
        tmp = ckpt_path.with_suffix('.tmp')
        torch.save(
            {
                'model': model.state_dict(),
                'ema': ema.state_dict(),
                'opt': opt.state_dict(),
                'step': step,
                'total': total,
                'torch_rng': torch.get_rng_state(),
                'args': vars(a),
                'cycles': cyc_res,
            },
            tmp,
        )
        os.replace(tmp, ckpt_path)

    def assemble(x):
        (i, bb, ep), ex = x
        return trs[i].batch_np(bb, epoch=ep), (hist_batch_np(extras[ex[0]], ex[1]) if ex is not None else None)

    te = None
    feed = ordered_map(assemble, items[start:], a.workers, processes=a.proc_workers)
    gen = torch.Generator(device=dev)
    run, skipped = {}, []
    t_run, n_run, t_side = time.time(), 0, 0.0
    res = {}
    for step in range(start + 1, total + 1):
        nb, nx = next(feed)
        b = to_device(nb, dev)
        gen.manual_seed(a.seed * 1000003 + step)
        for g in opt.param_groups:
            g['lr'] = lr_at(step, bounds, a.lr, a.peak_decay, a.warmup)
        cv = b['c_valid']
        mask = None
        if ssl_on and a.mask_p > 0:
            he = unit(b['h_emb']) * b['h_valid'].unsqueeze(-1)
            mask = make_mask(b['h_any'], he, a.mask_p, a.mask_rate, a.span_p, a.span_max, gen)
        with autocast(dev, a.amp):
            s0, aux, H = model(b, use_pos=False, return_aux=True, mask=mask, return_enc=True)
            gpos = model.pos(b['pos']).squeeze(-1)
            if a.pos_dropout > 0:
                gpos = gpos * (torch.rand(gpos.shape, device=dev, generator=gen) >= a.pos_dropout)
            s = (s0 + gpos).float()
            hl = None
            if a.hl_cat == 1.0 and a.hl_item == 1.0:
                click = safe_listwise(s, b)
            else:
                click, hl = two_level_listwise(s, b, a.hl_cat, a.hl_item)
            loss = click
            if a.teacher:
                soft = (
                    kd_loss(s0.float(), b['kd'], cv, a.kd_temp)
                    if hl is None
                    else two_level_kd(s0, b['kd'], b, a.kd_temp, a.hl_cat, a.hl_item)
                )
                loss = (1 - a.kd) * loss + a.kd * soft
            terms = {'click': float(click.detach())}
            if hl is not None:
                terms.update(hl)
            if a.aux > 0:
                po = production_order_loss(aux.float(), b['pos'], cv, a.aux_depth)
                loss = loss + a.aux * po
                terms['order'] = float(po.detach())
            if a.bce > 0:
                loss = loss + a.bce * F.binary_cross_entropy_with_logits(s[cv], b['tgt'][cv])
            if mask is not None:
                t = ssl_terms(model, H, b, mask, gen=gen)
                loss = loss + a.ssl_w * t['nce'] + a.ssl_cls * (t['cat'] + t['typ'])
                terms.update(nce=float(t['nce'].detach()), cat=float(t['cat'].detach()))
            if nx is not None:
                lx, t = hist_ssl(model, to_device(nx, dev), a, gen, a.ssl_w)
                loss = loss + a.extra_w * lx
                terms['nce_x'] = float(t['nce'].detach())
        if guarded_step(loss, opt, m_par, skipped, step, log):
            ema_update(e_par, m_par, a.ema, step)
            with torch.no_grad():
                keep = b['tgt'].sum(-1) > 0
                if hl is None:
                    terms['rel'] = (
                        terms['click'] - float(torch.log(cv.sum(-1)[keep].float()).mean()) if bool(keep.any()) else 0.0
                    )
            for k, v in terms.items():
                run[k] = v if k not in run else 0.98 * run[k] + 0.02 * v
        n_run += 1
        if step % 200 == 0:
            sps = n_run / max(time.time() - t_run - t_side, 1e-6)
            log(
                f'step {step}/{total} '
                + ' '.join(f'{k} {v:.4f}' for k, v in run.items())
                + f' | lr {opt.param_groups[0]["lr"]:.2e} | {sps:.2f} steps/s, ETA {(total - step) / sps / 60:.0f} min'
            )
        t1 = time.time()
        at_end = step in bounds
        if at_end or step % a.eval_every == 0:
            r = {
                'ema': evaluate(ema, va, dev, a.amp, val_key, final=at_end, workers=a.workers),
                'raw': evaluate(model, va, dev, a.amp, val_key, workers=a.workers),
            }
            log(f'eval step {step}: ema {json.dumps(r["ema"])} | raw {json.dumps(r["raw"])} ({time.time() - t1:.0f}s)')
            if at_end:
                c = bounds.index(step) + 1
                cyc_res[f'c{c}'] = r
                save_model(ema, cfg, C.art(f'model_{a.tag}_c{c}.pt'))
                if a.score_test:
                    te = te or Store(C.STORE / 'test', a.lmax, **kw)
                    write_scores(ema, f'{a.tag}_c{c}', {'val': va, 'test': te}, dev, a.amp, log, a.workers)
                log(f'CYCLE {c} (ema) {json.dumps(r["ema"])}')
                if c == 1 and a.gate > 0 and step < total and r['ema'].get('mean', 1.0) < a.gate:
                    res = {'stopped_by_gate': a.gate, 'cycles': cyc_res}
                    log(f'GATE: cycle 1 EMA mean {r["ema"].get("mean")} < {a.gate} - stopped')
                    break
        if step % a.ckpt_every == 0 and step < total:
            checkpoint(step)
            if a.stop_at and step >= a.stop_at:
                log(f'stopped at step {step} (--stop_at)')
                feed.close()
                return {'stopped_at': step}
        t_side += time.time() - t1
    feed.close()
    last = cyc_res[max(cyc_res, key=lambda k: int(k[1:]))]['ema'] if cyc_res else {}
    res = {**last, 'weights': 'ema', 'cycles': cyc_res, 'skipped_updates': skipped, **res}
    save_model(ema, cfg, C.art(f'model_{a.tag}.pt'))
    C.art(f'result_{a.tag}.json').write_text(json.dumps({**vars(a), **res}, indent=1))
    ckpt_path.unlink(missing_ok=True)
    log(f'FINAL (ema) {json.dumps(last)}')
    log('done')
    return res


if __name__ == '__main__':
    sys.exit(0 if main() is not None else 1)
