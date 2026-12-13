from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import polars as pl
import torch

from . import common as C
from . import meta
from .infer import autocast, ordered_map, pick_device, save_model, score_store, write_outputs
from .model import IRS, Store, click_loss, kd_loss, listwise_loss, production_order_loss, store_kwargs, to_device


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog='avito-ranker-v2 train', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('--train', action='append', required=True, help='train store tag (repeat for several)')
    ap.add_argument('--epochs', type=float, default=1.0)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--budget', type=int, default=6000, help='candidate slots per batch (B x Mmax)')
    ap.add_argument('--d', type=int, default=128)
    ap.add_argument('--lmax', type=int, default=256)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--eval_every', type=int, default=2000)
    ap.add_argument('--ckpt_every', type=int, default=0, help='0 = same as --eval_every')
    ap.add_argument('--tag', default='pilot')
    ap.add_argument('--max_feeds', type=int, default=0, help='feeds sampled per store (0 = all)')
    ap.add_argument('--max_steps', type=int, default=0, help='stop after this many steps (smoke runs)')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--amp', default='off', choices=['off', 'bf16'])
    ap.add_argument('--score_test', action='store_true')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument(
        '--stop_at', type=int, default=0, help='exit right after the checkpoint at this step (tests --resume)'
    )
    ap.add_argument(
        '--workers',
        type=int,
        default=4,
        help='threads assembling batches (candidate features ≈ 40 ms per batch per thread)',
    )
    ap.add_argument('--ema', type=float, default=0.0, help='EMA decay of the weights per step (0 = off; e.g. 0.9995)')
    ap.add_argument(
        '--stats', action='store_true', help='add the item statistics (needs `avito-ranker-v2 build-stats`)'
    )
    ap.add_argument(
        '--teacher', default=None, help='distil from teacher_<name>.npy of the train stores (`avito-ranker-v2 teacher`)'
    )
    ap.add_argument('--kd', type=float, default=0.5, help='weight w of the distillation term (with --teacher)')
    ap.add_argument('--kd_temp', type=float, default=1.0, help='distillation temperature T (with --teacher)')
    ap.add_argument(
        '--aux', type=float, default=0.0, help='weight of the auxiliary production-order loss (0 = no aux head)'
    )
    ap.add_argument(
        '--aux_depth', type=int, default=30, help='production-order steps only for display positions < this'
    )
    ap.add_argument(
        '--pos_dropout', type=float, default=0.0, help='share of candidates whose training-only position term is zeroed'
    )
    ap.add_argument(
        '--proc_workers',
        action='store_true',
        help='assemble training batches in forked worker processes instead of threads (same batches, no GIL limit; Linux)',
    )
    ap.add_argument(
        '--syn',
        action='append',
        default=None,
        help='synthetic store syn_<train tag> (repeat; `avito-ranker-v2 build-synth`)',
    )
    ap.add_argument('--syn_w', type=float, default=0.5, help='loss weight of synthetic feeds (with --syn)')
    ap.add_argument(
        '--syn_frac', type=float, default=1.0, help='share of each synthetic store drawn per epoch (with --syn)'
    )
    ap.add_argument('--syn_head', action='store_true', help='own output layer for synthetic feeds (with --syn)')
    ap.add_argument(
        '--syn_kd',
        type=float,
        default=0.0,
        help='weight of the teacher term over the negatives of synthetic feeds (with --syn and --teacher; 0 = off)',
    )
    ap.add_argument(
        '--syn_nostats', action='store_true', help='synthetic feeds get the «no statistics» inputs (with --syn)'
    )
    ap.add_argument(
        '--syn_set', default='syn', help='sample set <name>.npz of the synthetic stores (with --syn; `synth-set`)'
    )
    ap.add_argument(
        '--syn_bias',
        action='store_true',
        help='bias tower on similarity features for synthetic feeds only (with --syn)',
    )
    ap.add_argument(
        '--len_attn',
        action='store_true',
        help='length-aware attention: cosine-prior factor, attention temperature and a length token per history-length bucket',
    )
    ap.add_argument(
        '--stats_win',
        action='store_true',
        help='statistic column «share of the train days inside the window» (with --stats)',
    )
    ap.add_argument(
        '--stats2',
        action='store_true',
        help='two-sided statistics: train feeds also see a forward window (with --stats; '
        'needs the mirrored table: `python -m avito_ranker_v2.stats mirror`)',
    )
    ap.add_argument(
        '--lam',
        type=float,
        default=0.0,
        help='weight W of the LambdaRank term in the click loss of real feeds (0 = listwise CE only)',
    )
    ap.add_argument(
        '--leaves',
        default=None,
        help='tree-leaf inputs from artifacts/leaves_<NAME>.npz (`python -m avito_ranker_v2.leaves fit`)',
    )
    ap.add_argument(
        '--meta',
        default=None,
        choices=['val_a', 'val_b', 'val'],
        help='learn train-feed weights on this part of val (judge the run on the other half)',
    )
    ap.add_argument(
        '--meta_every', type=int, default=20, help='a meta step every this many real train batches (with --meta)'
    )
    ap.add_argument('--meta_lr', type=float, default=0.05, help='Adam learning rate of the weight model (with --meta)')
    ap.add_argument(
        '--meta_eps', type=float, default=0.01, help='size of the parameter shift along the val gradient (with --meta)'
    )
    ap.add_argument(
        '--meta_warm', type=float, default=0.1, help='share of the steps before the first meta step (with --meta)'
    )
    ap.add_argument(
        '--meta_max', type=float, default=1.0, help='bound of |θ| of the weight model, 0 = none (with --meta)'
    )
    return ap


ARG_DEFAULTS = {
    'teacher': None,
    'kd': 0.5,
    'kd_temp': 1.0,
    'aux': 0.0,
    'aux_depth': 30,
    'pos_dropout': 0.0,
    'syn': None,
    'syn_w': 0.5,
    'syn_frac': 1.0,
    'syn_head': False,
    'syn_kd': 0.0,
    'syn_nostats': False,
    'syn_set': 'syn',
    'syn_bias': False,
    'len_attn': False,
    'stats_win': False,
    'stats2': False,
    'lam': 0.0,
    'leaves': None,
    'meta': None,
    'meta_every': 20,
    'meta_lr': 0.05,
    'meta_eps': 0.01,
    'meta_warm': 0.1,
    'meta_max': 1.0,
}


def batches(st: Store, budget: int, rng, shuffle=True, feeds=None) -> list:
    idx = np.arange(st.n) if feeds is None else feeds
    if shuffle:
        idx = idx[rng.permutation(len(idx))]
    out = []
    for k in range(0, len(idx), 4096):
        ch = idx[k : k + 4096]
        ch = ch[np.argsort(st.M[ch], kind='stable')]
        i = 0
        while i < len(ch):
            j = i
            while j < len(ch) and (j - i + 1) * st.M[ch[j]] <= budget:
                j += 1
            j = max(j, i + 1)
            out.append(ch[i:j])
            i = j
    if shuffle:
        out = [out[i] for i in rng.permutation(len(out))]
    return out


def evaluate(model, va: Store, dev, amp: str, val_key, final=False, workers: int = 6) -> dict:
    S = score_store(model, va, dev, amp, workers)
    fe = np.repeat(va.feed_id, va.M).astype(np.int64)
    Bm = C.msk_day(np.repeat(va.ts, va.M)) >= C.VAL_B_DAY
    res = {}
    if val_key is None:
        for h, m in (('A', ~Bm), ('B', Bm)):
            res[h] = round(float(C.ndcg_per_feed(fe[m], S[m], va.tgt[m]).mean()), 5) if m.any() else None
        return res
    df = pl.DataFrame(
        {'feed_id': fe, 'item_id': va.item.astype(np.int64), 'score': S, 'target': va.tgt}
    ).with_row_index('r')
    df = df.join(val_key.select('feed_id', 'item_id', 'key8'), on=['feed_id', 'item_id'], how='left').sort('r')
    assert df['key8'].null_count() == 0, 'key8_val.parquet does not cover the val store'
    k8, t = df['key8'].to_numpy(), df['target'].to_numpy()
    for h, m in (('A', ~Bm), ('B', Bm)):
        res[h] = round(float(C.ndcg_per_feed(fe[m], S[m], t[m]).mean()), 5)
        res['key' + h] = round(float(C.ndcg_per_feed(fe[m], k8[m], t[m]).mean()), 5)
    res['mean'] = round((res['A'] + res['B']) / 2, 5)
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
                    float(C.ndcg_per_feed(fe[m], mix[m], t[m]).mean()) - res['key' + h], 5
                )
    return res


def main(argv=None) -> dict:
    a = parser().parse_args(argv)
    if (a.syn_head or a.syn_kd > 0 or a.syn_nostats or a.syn_bias or a.syn_set != 'syn') and not a.syn:
        raise SystemExit('--syn_head / --syn_kd / --syn_nostats / --syn_bias / --syn_set need --syn')
    if a.syn_kd > 0 and not a.teacher:
        raise SystemExit('--syn_kd needs --teacher')
    if (a.stats_win or a.stats2) and not a.stats:
        raise SystemExit('--stats_win / --stats2 need --stats')
    if not 0.0 <= a.lam <= 1.0:
        raise SystemExit('--lam is a weight in [0, 1]')
    if a.meta and (a.meta_every < 1 or a.meta_eps <= 0 or a.meta_lr <= 0):
        raise SystemExit('--meta_every >= 1, --meta_eps > 0 and --meta_lr > 0 are needed')
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = pick_device(a.device)
    t0 = time.time()
    log = lambda m: print(f'[{time.time() - t0:7.0f}s] {m}', flush=True)
    syn_col = bool(a.syn)

    cfg = {
        'stats': bool(a.stats),
        'stats_win': bool(a.stats_win or a.stats2),
        'stats2': bool(a.stats2),
        'syn_col': syn_col,
        'leaves': a.leaves,
    }
    kw = store_kwargs(cfg)
    stats, leaf_model = kw['stats'], kw['leaves']
    trs = [Store(C.STORE / t, a.lmax, seed=a.seed, teacher=a.teacher, **kw) for t in a.train]
    va = Store(C.STORE / 'val', a.lmax, **kw)
    syns = []
    for t in a.syn or []:
        from .synth import SynView

        parent = t[len('syn_') :] if t.startswith('syn_') else t
        if not (C.STORE / f'syn_{parent}' / '.done').exists():
            raise FileNotFoundError(
                f'{C.STORE / f"syn_{parent}"} not finished: `avito-ranker-v2 build-synth --train {parent}`'
            )
        if not (C.STORE / f'syn_{parent}' / f'{a.syn_set}.npz').exists():
            raise FileNotFoundError(
                f'{C.STORE / f"syn_{parent}" / f"{a.syn_set}.npz"} missing: `avito-ranker-v2 synth-set {a.syn_set}`'
            )
        pst = (
            trs[a.train.index(parent)]
            if parent in a.train
            else Store(C.STORE / parent, a.lmax, seed=a.seed, teacher=a.teacher if a.syn_kd > 0 else None, **kw)
        )
        syns.append(
            SynView(pst, C.STORE / f'syn_{parent}', a.lmax, nostats=a.syn_nostats, kd=a.syn_kd > 0, set_name=a.syn_set)
        )
    log(
        f'train feeds {sum(s.n for s in trs)} in {len(trs)} stores, val {va.n}, device {dev}, amp {a.amp}, '
        f'inputs per candidate {va.n_x}{" (with item statistics)" if stats else ""}, EMA {a.ema or "off"}'
        + (f', distillation from teacher_{a.teacher} (w {a.kd}, T {a.kd_temp})' if a.teacher else '')
        + (f', aux production-order head (w {a.aux}, depth {a.aux_depth})' if a.aux > 0 else '')
        + (f', position dropout {a.pos_dropout}' if a.pos_dropout > 0 else '')
        + (
            f', synthetic feeds {sum(s.n for s in syns)} in {len(syns)} stores (w {a.syn_w}, share per epoch {a.syn_frac}'
            + (', own head' if a.syn_head else '')
            + (f', teacher over negatives {a.syn_kd}' if a.syn_kd > 0 else '')
            + (', no statistics' if a.syn_nostats else '')
            + (f', set {a.syn_set}' if a.syn_set != 'syn' else '')
            + (', bias tower' if a.syn_bias else '')
            + ')'
            if syns
            else ''
        )
        + (', length-aware attention' if a.len_attn else '')
        + (
            ', statistics two-sided (forward window for train feeds)'
            if a.stats2
            else ', statistics with the window length'
            if a.stats_win
            else ''
        )
        + (f', LambdaRank term (w {a.lam})' if a.lam > 0 else '')
        + (
            f', tree leaves {a.leaves} ({leaf_model.n_trees} trees x {leaf_model.max_leaves} leaves; none for the feeds of '
            f'{leaf_model.fit_tag})'
            if leaf_model is not None
            else ''
        )
        + (
            f', meta-weights on {a.meta} (every {a.meta_every}, lr {a.meta_lr}, eps {a.meta_eps}, after {a.meta_warm:.0%} of the steps)'
            if a.meta
            else ''
        )
    )
    if leaf_model is not None and all(st.leaf_off for st in trs):
        raise SystemExit(
            f'--leaves {a.leaves}: the trees were fitted on {leaf_model.fit_tag}, the only train store of this run — its '
            'feeds get no leaves, the input would never be trained'
        )
    cfg.update(
        {
            'd': a.d,
            'lmax': a.lmax,
            'n_x': int(va.n_x),
            'aux': a.aux > 0,
            'syn_head': bool(a.syn_head),
            'syn_bias': bool(a.syn_bias),
            'len_attn': bool(a.len_attn),
            'leaves_shape': [leaf_model.n_trees, leaf_model.max_leaves] if leaf_model is not None else None,
            'leaves_id': leaf_model.digest if leaf_model is not None else None,
            'meta': a.meta,
        }
    )
    model = IRS.from_cfg(cfg).to(dev)
    ema = None
    if a.ema > 0:
        ema = copy.deepcopy(model)
        for p in ema.parameters():
            p.requires_grad_(False)
    m_par, e_par = list(model.parameters()), (list(ema.parameters()) if ema is not None else [])
    log(f'params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M')
    kp = C.ART / 'key8_val.parquet'
    val_key = pl.read_parquet(kp) if kp.exists() else None

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    rng = np.random.default_rng(a.seed)
    rng_syn = np.random.default_rng(a.seed + 7919)
    plan, ep = [], 0
    while ep < a.epochs:
        for st_i, st in enumerate(trs):
            feeds = rng.choice(st.n, min(a.max_feeds, st.n), replace=False) if a.max_feeds else None
            bl = batches(st, a.budget, rng, feeds=feeds)
            plan += [(st_i, bb, ep) for bb in bl[: int(len(bl) * min(1.0, a.epochs - ep))]]
        for s_i, sv in enumerate(syns):
            feeds = (
                rng_syn.choice(sv.n, max(1, int(round(sv.n * a.syn_frac))), replace=False) if a.syn_frac < 1 else None
            )
            bl = batches(sv, a.budget, rng_syn, feeds=feeds)
            plan += [(len(trs) + s_i, bb, ep) for bb in bl[: int(len(bl) * min(1.0, a.epochs - ep))]]
        ep += 1
    plan = [plan[i] for i in rng.permutation(len(plan))]
    total = len(plan) if not a.max_steps else min(len(plan), a.max_steps)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=a.lr, total_steps=total, pct_start=0.05, anneal_strategy='cos'
    )
    ckpt_path, ckpt_every = C.art(f'ckpt_{a.tag}.pt'), (a.ckpt_every or a.eval_every)
    mw = None
    if a.meta:
        mw = meta.MetaWeights(
            va,
            a.meta,
            [p[0] < len(trs) for p in plan[:total]],
            dev,
            a.meta_every,
            a.meta_lr,
            a.meta_eps,
            a.meta_warm,
            a.meta_max,
            a.lam,
            a.seed,
            a.budget,
        )
        log(
            f'meta-weights: {len(mw.feeds)} val feeds with a click in {a.meta}, {int(mw.at.sum())} meta steps, '
            f'{len(meta.PHI_NAMES)} feed features'
        )
    start = 0
    if a.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        keys = (
            'train',
            'seed',
            'stats',
            'ema',
            'epochs',
            'd',
            'lmax',
            'budget',
            'lr',
            'teacher',
            'kd',
            'kd_temp',
            'aux',
            'aux_depth',
            'pos_dropout',
            'syn',
            'syn_w',
            'syn_frac',
            'syn_head',
            'syn_kd',
            'syn_nostats',
            'syn_set',
            'syn_bias',
            'len_attn',
            'stats_win',
            'stats2',
            'lam',
            'leaves',
            'meta',
            'meta_every',
            'meta_lr',
            'meta_eps',
            'meta_warm',
            'meta_max',
        )
        same = all(ck['args'].get(k, ARG_DEFAULTS.get(k)) == getattr(a, k) for k in keys)
        assert ck['total'] == total and same, 'checkpoint from another run (different stores or arguments)'
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        sched.load_state_dict(ck['sched'])
        if ema is not None:
            ema.load_state_dict(ck['ema'])
        if mw is not None:
            mw.load_state_dict(ck['meta'])
        torch.set_rng_state(ck['torch_rng'])
        start = ck['step']
        log(f'resumed from step {start}')
    log(f'steps {total} (from {start})')

    def checkpoint(step):
        tmp = ckpt_path.with_suffix('.tmp')
        torch.save(
            {
                'model': model.state_dict(),
                'opt': opt.state_dict(),
                'sched': sched.state_dict(),
                'step': step,
                'total': total,
                'ema': ema.state_dict() if ema is not None else None,
                'torch_rng': torch.get_rng_state(),
                'args': vars(a),
                **({'meta': mw.state_dict()} if mw is not None else {}),
            },
            tmp,
        )
        os.replace(tmp, ckpt_path)

    def evaluate_all(final=False) -> dict:
        res = {'raw': evaluate(model, va, dev, a.amp, val_key, final=final, workers=a.workers)}
        if ema is not None:
            res['ema'] = evaluate(ema, va, dev, a.amp, val_key, final=final, workers=a.workers)
        return res

    allst = trs + syns

    def assemble(x):
        nb = allst[x[0]].batch_np(x[1], epoch=x[2])
        if mw is not None and x[0] < len(trs):
            nb['phi'] = meta.feed_phi(trs[x[0]], x[1], nb)
        return nb

    feed = ordered_map(assemble, plan[start:total], a.workers, processes=a.proc_workers)
    run = rel = 0.0
    t_run, n_run, t_side = time.time(), 0, 0.0
    for step in range(start + 1, total + 1):
        b = to_device(next(feed), dev)
        syn_b = 'is_syn' in b
        if mw is not None and mw.due(step):
            mw.step(model, b, step)
        extended = bool(a.teacher) or a.aux > 0 or a.pos_dropout > 0
        with autocast(dev, a.amp):
            if syn_b:
                s = model(b, use_pos=False, syn=a.syn_head or a.syn_bias)
            elif extended:
                if a.aux > 0:
                    s0, aux = model(b, use_pos=False, return_aux=True)
                else:
                    s0, aux = model(b, use_pos=False), None
                gpos = model.pos(b['pos']).squeeze(-1)
                if a.pos_dropout > 0:
                    gpos = gpos * (torch.rand_like(gpos) >= a.pos_dropout)
                s = s0 + gpos
            else:
                s = model(b, use_pos=True)
        if syn_b or (a.lam == 0 and mw is None):
            loss = listwise_loss(s.float(), b)
        else:
            loss = click_loss(s.float(), b, a.lam, mw.weights(b) if mw is not None else None)
        if syn_b:
            if a.syn_kd > 0:
                loss = (1 - a.syn_kd) * loss + a.syn_kd * kd_loss(s.float(), b['kd'], b['kd_valid'], a.kd_temp)
            loss = a.syn_w * loss
        if a.teacher and not syn_b:
            loss = (1 - a.kd) * loss + a.kd * kd_loss(s0.float(), b['kd'], b['c_valid'], a.kd_temp)
        if a.aux > 0 and not syn_b:
            loss = loss + a.aux * production_order_loss(aux.float(), b['pos'], b['c_valid'], a.aux_depth)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if ema is not None:
            dcy = min(a.ema, (1 + step) / (10 + step))
            with torch.no_grad():
                torch._foreach_mul_(e_par, dcy)
                torch._foreach_add_(e_par, m_par, alpha=1 - dcy)

        with torch.no_grad():
            keep = b['tgt'].sum(-1) > 0
            base = float(torch.log(b['c_valid'].sum(-1)[keep].float()).mean())
        lv = float(loss.detach())
        first = step == start + 1
        run = lv if first else 0.98 * run + 0.02 * lv
        rel = lv - base if first else 0.98 * rel + 0.02 * (lv - base)
        n_run += 1
        if step % 200 == 0:
            sps = n_run / max(time.time() - t_run - t_side, 1e-6)
            n_ev = (total - step) // a.eval_every
            log(
                f'step {step}/{total} loss {run:.4f} rel {rel:+.4f} | {sps:.1f} steps/s, ETA {(total - step) / sps / 60:.0f} min '
                f'+ {n_ev} evaluations' + (f' | {mw.brief()}' if mw is not None else '')
            )
        t1 = time.time()
        if step % a.eval_every == 0 and step < total:
            r = evaluate_all()
            log(f'eval raw {r["raw"]}' + (f' | ema {r["ema"]}' if 'ema' in r else '') + f' ({time.time() - t1:.0f}s)')
        if step % ckpt_every == 0 and step < total:
            checkpoint(step)
            if a.stop_at and step >= a.stop_at:
                log(f'stopped at step {step} (--stop_at), checkpoint {ckpt_path.name}')
                feed.close()
                return {'stopped_at': step}
        t_side += time.time() - t1
    r = evaluate_all(final=True)
    final_model, which = (ema, 'ema') if ema is not None else (model, 'raw')
    res = {**r[which], 'weights': which, **({'raw': r['raw']} if which == 'ema' else {})}
    log(
        f'FINAL ({which} weights) {json.dumps(r[which])}'
        + (f'\nraw weights {json.dumps(r["raw"])}' if which == 'ema' else '')
    )
    if mw is not None:
        clean = {'val_a': 'B', 'val_b': 'A', 'val': None}[a.meta]
        res['meta_theta'], res['meta_steps'], res['meta_clean_half'] = mw.report(), mw.n, clean
        log(
            f'meta-weights after {mw.n} steps, largest |θ|: {mw.top(5)}; '
            + (
                f'the clicks of {a.meta} shaped them: the clean number of this run is val-{clean}'
                if clean
                else 'both val halves shaped them: this run has no clean val number'
            )
        )
    save_model(final_model, cfg, C.art(f'model_{a.tag}.pt'))
    if which == 'ema':
        save_model(model, cfg, C.art(f'model_{a.tag}_raw.pt'))
        C.art(f'result_{a.tag}_raw.json').write_text(json.dumps({**vars(a), **r['raw'], 'weights': 'raw'}, indent=1))
    C.art(f'result_{a.tag}.json').write_text(json.dumps({**vars(a), **res}, indent=1))
    if a.score_test:
        te = Store(C.STORE / 'test', a.lmax, **kw)
        write_outputs(final_model, a.tag, {'val': va, 'test': te}, dev, a.amp, log, a.workers)
    ckpt_path.unlink(missing_ok=True)
    log('done')
    return res


if __name__ == '__main__':
    sys.exit(0 if main() is not None else 1)
