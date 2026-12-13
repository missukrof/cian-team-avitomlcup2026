from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import polars as pl
import torch

from . import common as C
from .infer import frame, ordered_map, pick_device, write_submission
from .llm import (
    AVIBE,
    AVIBE_REV,
    PROMPTS,
    LLMRanker,
    build_ranker,
    default_cfg,
    load_backbone,
    load_ranker,
    lora_modules,
    save_ranker,
    tiny_backbone,
)
from .model import Store, kd_loss, listwise_loss, to_device
from .stats import StatsTable

C_KEYS = ('c_valid', 'c_emb', 'c_has', 'c_cat', 'xc', 'pos', 'tgt', 'kd')


def pick(name: str = 'auto') -> torch.device:
    return pick_device(name)


def store_for(split_or_tag: str, cfg: dict, seed: int = 0, teacher: str | None = None) -> Store:
    st = Store(
        C.STORE / split_or_tag, cfg['lmax'], stats=StatsTable() if cfg['stats'] else None, seed=seed, teacher=teacher
    )
    assert st.n_x == cfg['n_x'], f'{split_or_tag}: {st.n_x} candidate inputs, the model expects {cfg["n_x"]}'
    return st


def feed_tokens(model: LLMRanker, st: Store) -> np.ndarray:
    return model.n_text + 1 + st.L.astype(np.int64) + st.M.astype(np.int64)


def token_batches(tok: np.ndarray, idx: np.ndarray, budget: int, rng=None, max_batch: int = 256) -> list:
    if rng is not None:
        idx = idx[rng.permutation(len(idx))]
    out = []
    for k in range(0, len(idx), 4096):
        ch = idx[k : k + 4096]
        ch = ch[np.argsort(tok[ch], kind='stable')]
        i = 0
        while i < len(ch):
            j = i
            while j < len(ch) and (j - i + 1) * tok[ch[j]] <= budget and j - i < max_batch:
                j += 1
            j = max(j, i + 1)
            out.append(ch[i:j])
            i = j
    if rng is not None:
        out = [out[i] for i in rng.permutation(len(out))]
    return out


def score(
    model: LLMRanker, st: Store, dev, budget: int = 32768, workers: int = 4, feeds: np.ndarray | None = None
) -> np.ndarray:
    """score of every candidate row (store row order); rows of feeds outside `feeds` stay NaN"""
    was = model.training
    model.eval()
    tok = feed_tokens(model, st)
    idx = np.arange(st.n) if feeds is None else np.asarray(feeds)
    idx = idx[np.argsort(tok[idx], kind='stable')]
    bl = token_batches(tok, idx, budget, max_batch=1024)
    S = np.full(len(st.item), np.nan, np.float32)
    with torch.no_grad():
        for bi, nb in zip(bl, ordered_map(st.batch_np, bl, workers)):
            s = model(to_device(nb, dev)).float().cpu().numpy()
            for r, f in enumerate(bi):
                S[st.c_off[f] : st.c_off[f + 1]] = s[r, : st.M[f]]
    model.train(was)
    sel = np.zeros(st.n, bool)
    sel[idx] = True
    assert np.isfinite(S[np.repeat(sel, st.M)]).all(), 'non-finite scores'
    return S


def _within_rank(fe: np.ndarray, s: np.ndarray) -> np.ndarray:
    d = pl.DataFrame({'f': fe, 's': s})
    return d.select(pl.col('s').rank().over('f') / pl.len().over('f'))['s'].to_numpy()


def metrics(
    st: Store,
    S: np.ndarray,
    val_key: pl.DataFrame | None = None,
    final: bool = False,
    ref_scores: np.ndarray | None = None,
) -> dict:
    rm = np.isfinite(S)
    fe = np.repeat(st.feed_id, st.M).astype(np.int64)[rm]
    Bm = (C.msk_day(np.repeat(st.ts, st.M)) >= C.VAL_B_DAY)[rm]
    t, s = st.tgt[rm], S[rm]
    res = {'feeds': int(len(np.unique(fe)))}
    for h, m in (('A', ~Bm), ('B', Bm)):
        res[h] = round(float(C.ndcg_per_feed(fe[m], s[m], t[m]).mean()), 5) if m.any() else None
    if res['A'] is not None and res['B'] is not None:
        res['mean'] = round((res['A'] + res['B']) / 2, 5)
    if val_key is not None and 'mean' in res:
        df = (
            pl.DataFrame({'feed_id': fe, 'item_id': st.item[rm].astype(np.int64)})
            .with_row_index('r')
            .join(val_key.select('feed_id', 'item_id', 'key8'), on=['feed_id', 'item_id'], how='left')
            .sort('r')
        )
        assert df['key8'].null_count() == 0, 'key8_val.parquet does not cover the val store'
        k8 = df['key8'].to_numpy()
        for h, m in (('A', ~Bm), ('B', Bm)):
            res['key' + h] = round(float(C.ndcg_per_feed(fe[m], k8[m], t[m]).mean()), 5)
        res['g'] = round(res['mean'] - (res['keyA'] + res['keyB']) / 2, 5)
        res['rho'] = round(float(np.corrcoef(_within_rank(fe, s), _within_rank(fe, k8))[0, 1]), 4)
        if final:
            r1 = pl.DataFrame({'f': fe, 's': s}).select(pl.col('s').rank().over('f'))['s'].to_numpy()
            r0 = pl.DataFrame({'f': fe, 's': k8}).select(pl.col('s').rank().over('f'))['s'].to_numpy()
            jit = 1e-6 * np.random.default_rng(0).random(len(s))
            res['blend'] = {}
            for w in (0.1, 0.2, 0.3, 0.5):
                mix = (1 - w) * r0 + w * r1 + jit
                for h, m in (('A', ~Bm), ('B', Bm)):
                    res['blend'][f'w{w}_{h}'] = round(
                        float(C.ndcg_per_feed(fe[m], mix[m], t[m]).mean()) - res['key' + h], 5
                    )
    if ref_scores is not None:
        res['rho_ref'] = round(float(np.corrcoef(_within_rank(fe, s), _within_rank(fe, ref_scores[rm]))[0, 1]), 5)
    return res


def write_member(
    model: LLMRanker,
    cfg: dict,
    name: str,
    dev,
    budget: int,
    workers: int,
    val_key,
    score_test: bool,
    log,
    S_val: np.ndarray | None = None,
) -> dict:
    va = store_for('val', cfg)
    S = score(model, va, dev, budget, workers) if S_val is None else S_val
    frame(va, S).write_parquet(C.art(f'v2_{name}_val.parquet'))
    rep = metrics(va, S, val_key, final=True)
    log(f'val: v2_{name}_val.parquet {rep}')
    if score_test:
        te = store_for('test', cfg)
        fr = frame(te, score(model, te, dev, budget, workers))
        fr.write_parquet(C.art(f'v2_{name}_test.parquet'))
        write_submission(fr, C.art(f'sub_v2_{name}.parquet'))
        log(
            f'test: {fr.height} rows -> v2_{name}_test.parquet, sub_v2_{name}.parquet (checked against sample_submission)'
        )
    return rep


def clicks_loss(s: torch.Tensor, b: dict) -> torch.Tensor:
    if not bool((b['tgt'].sum(-1) > 0).any()):
        return s.sum() * 0.0
    return listwise_loss(s, b)


def accumulate(
    model: LLMRanker,
    nbs: list[dict],
    dev,
    no_pos: bool = False,
    teacher: bool = False,
    kd: float = 0.5,
    kd_temp: float = 1.0,
) -> tuple[float, float]:
    clicked = [int((nb['tgt'].sum(-1) > 0).sum()) for nb in nbs]
    rows = [len(nb['c_valid']) for nb in nbs]
    n_clicked, n_rows = max(sum(clicked), 1), sum(rows)
    lv = log_m = 0.0
    for nb, c_i, n_i in zip(nbs, clicked, rows):
        b = to_device(nb, dev)
        s0 = model(b)
        s = s0 if no_pos else (s0 + model.pos(b['pos']).squeeze(-1)).masked_fill(~b['c_valid'], -1e4)
        loss = clicks_loss(s.float(), b) * (c_i / n_clicked)
        if teacher:
            loss = (1 - kd) * loss + kd * kd_loss(s0.float(), b['kd'], b['c_valid'], kd_temp) * (n_i / n_rows)
        loss.backward()
        lv += float(loss.detach())
        with torch.no_grad():
            keep = b['tgt'].sum(-1) > 0
            log_m += float(torch.log(b['c_valid'].sum(-1)[keep].float()).sum())
    return lv, log_m / n_clicked


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog='avito-ranker-v2 llm-train', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('--train', action='append', required=True, help='train store tag (repeat)')
    ap.add_argument('--max_feeds', type=int, default=0, help='feeds drawn per store per epoch (0 = all)')
    ap.add_argument('--epochs', type=float, default=1.0)
    ap.add_argument('--tokens', type=int, default=16384, help='padded tokens per micro-batch (one forward / backward)')
    ap.add_argument(
        '--accum',
        type=int,
        default=1,
        help='micro-batches per optimizer step (gradient accumulation; a 24 GB GPU: '
        '--tokens 8192 --accum 4 = the 32 K tokens of a step on the H100)',
    )
    ap.add_argument('--max_batch', type=int, default=256, help='feeds per step at most')
    ap.add_argument('--lr', type=float, default=2e-4, help='LoRA')
    ap.add_argument('--lr_full', type=float, default=1e-5, help='fully trained top layers (--full_top)')
    ap.add_argument('--lr_new', type=float, default=1e-3, help='projectors, embeddings, head, position term')
    ap.add_argument('--r', type=int, default=16, help='LoRA rank (0 = no LoRA)')
    ap.add_argument('--alpha', type=float, default=32.0)
    ap.add_argument('--lora_dropout', type=float, default=0.05)
    ap.add_argument(
        '--full_top', type=int, default=0, help='train the top N decoder layers fully (float32; PHLoRA extracts them)'
    )
    ap.add_argument('--lmax', type=int, default=64, help='newest history events per feed (one token each)')
    ap.add_argument(
        '--cand_attn', default='all', choices=['all', 'self'], help='candidates see each other (all) or only themselves'
    )
    ap.add_argument('--prompt', default='ru', choices=sorted(PROMPTS))
    ap.add_argument(
        '--stats', action='store_true', help='+ 19 item statistics as of a cutoff (needs `avito-ranker-v2 build-stats`)'
    )
    ap.add_argument('--teacher', default=None, help='distil from teacher_<name>.npy of the train stores')
    ap.add_argument('--kd', type=float, default=0.5)
    ap.add_argument('--kd_temp', type=float, default=1.0)
    ap.add_argument('--no_pos', action='store_true', help='no train-only position term')
    ap.add_argument('--grad_ckpt', type=int, default=1, help='gradient checkpointing of the decoder layers (1 / 0)')
    ap.add_argument('--eval_every', type=int, default=1000)
    ap.add_argument(
        '--eval_feeds', type=int, default=2000, help='val feeds of the intermediate evaluations (fixed random subset)'
    )
    ap.add_argument('--ckpt_every', type=int, default=0, help='0 = same as --eval_every')
    ap.add_argument('--log_every', type=int, default=50)
    ap.add_argument('--max_steps', type=int, default=0)
    ap.add_argument(
        '--stop_at', type=int, default=0, help='exit right after the checkpoint at this step (tests --resume)'
    )
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--tag', default='llm')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--workers', type=int, default=4, help='threads assembling batches')
    ap.add_argument('--budget', type=int, default=32768, help='padded tokens per scoring batch')
    ap.add_argument('--score_test', action='store_true')
    ap.add_argument(
        '--final_fp32',
        action='store_true',
        help='the final val (+ test) scoring in float32 on the bf16 weights '
        '(LLMRanker.set_fp32; = llm-predict --fp32 without reloading the model)',
    )
    ap.add_argument('--tiny', action='store_true', help='random two-layer Qwen3 instead of avibe (tests, dry runs)')
    ap.add_argument('--base', default=AVIBE)
    ap.add_argument('--revision', default=AVIBE_REV)
    return ap


SAME = (
    'train',
    'max_feeds',
    'epochs',
    'tokens',
    'accum',
    'max_batch',
    'lr',
    'lr_full',
    'lr_new',
    'r',
    'alpha',
    'lora_dropout',
    'full_top',
    'lmax',
    'cand_attn',
    'prompt',
    'stats',
    'teacher',
    'kd',
    'kd_temp',
    'no_pos',
    'seed',
    'tiny',
    'base',
    'revision',
)
SAME_DEFAULT = {'accum': 1}


def big_gpu(dev) -> bool:
    """room for avibe in float32 (≈ 32 GB)"""
    dev = torch.device(dev)
    return dev.type == 'cuda' and torch.cuda.get_device_properties(dev).total_memory >= 40 * 2**30


def precision(model: LLMRanker) -> str:
    return 'float32 (bf16 weights, per-layer upcast)' if model.upcast else str(model.bb_dtype).replace('torch.', '')


def main(argv=None) -> dict:
    a = parser().parse_args(argv)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = pick(a.device)
    t0 = time.time()
    log = lambda m: print(f'[{time.time() - t0:7.0f}s] {m}', flush=True)
    stats = StatsTable() if a.stats else None
    trs = [Store(C.STORE / t, a.lmax, stats=stats, seed=a.seed, teacher=a.teacher) for t in a.train]
    va = Store(C.STORE / 'val', a.lmax, stats=stats)
    cfg = default_cfg(
        va.n_x,
        base=a.base,
        revision=a.revision,
        tiny=a.tiny,
        r=a.r,
        alpha=a.alpha,
        dropout=a.lora_dropout,
        full_top=a.full_top,
        lmax=a.lmax,
        stats=a.stats,
        cand_attn=a.cand_attn,
        token_budget=a.budget,
        prompt=a.prompt,
    )
    model = build_ranker(cfg, dev)
    if a.grad_ckpt:
        model.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    full_names = set(model.full_base)
    g_lora, g_full, g_new = [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (g_lora if '.lora_' in n else g_full if n in full_names else g_new).append(p)
    groups = [
        dict(params=g_lora, lr=a.lr, weight_decay=0.0),
        dict(params=g_full, lr=a.lr_full, weight_decay=0.0),
        dict(params=g_new, lr=a.lr_new, weight_decay=0.01),
    ]
    groups = [g for g in groups if g['params']]
    trainable = [p for g in groups for p in g['params']]
    cnt = lambda ps: sum(p.numel() for p in ps) / 1e6
    log(
        f'{"tiny Qwen3" if a.tiny else a.base + "@" + a.revision[:10]} on {dev}: hidden {model.D}, layers {len(model.backbone.layers)}, '
        f"prompt '{a.prompt}' {model.n_text} text tokens; trainable {cnt(trainable):.1f} M (LoRA r{a.r} {cnt(g_lora):.1f} M, "
        f'full top {a.full_top} {cnt(g_full):.1f} M, new {cnt(g_new):.1f} M); candidates see {a.cand_attn}; history {a.lmax}'
    )
    log(
        f'train feeds {sum(s.n for s in trs)} in {len(trs)} stores, val {va.n}, inputs per candidate {va.n_x}'
        + (f', distillation from teacher_{a.teacher} (w {a.kd}, T {a.kd_temp})' if a.teacher else '')
    )
    kp = C.ART / 'key8_val.parquet'
    val_key = pl.read_parquet(kp) if kp.exists() else None
    ev_feeds = np.sort(np.random.default_rng(0).choice(va.n, min(a.eval_feeds, va.n), replace=False))

    opt = torch.optim.AdamW(groups)
    rng = np.random.default_rng(a.seed)
    toks = [feed_tokens(model, st) for st in trs]
    plan, ep = [], 0
    while ep < a.epochs:
        for st_i, st in enumerate(trs):
            feeds = rng.choice(st.n, min(a.max_feeds, st.n), replace=False) if a.max_feeds else np.arange(st.n)
            bl = token_batches(toks[st_i], feeds, a.tokens, rng, a.max_batch)
            plan += [(st_i, bb, ep) for bb in bl[: int(len(bl) * min(1.0, a.epochs - ep))]]
        ep += 1
    plan = [plan[i] for i in rng.permutation(len(plan))]
    assert a.accum >= 1
    total = -(-len(plan) // a.accum)
    total = total if not a.max_steps else min(total, a.max_steps)
    n_micro = min(len(plan), total * a.accum)
    n_feeds = sum(len(p[1]) for p in plan[:n_micro])
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[g['lr'] for g in groups], total_steps=total, pct_start=0.03, anneal_strategy='cos'
    )
    ckpt_path, ckpt_every = C.art(f'ckpt_llm_{a.tag}.pt'), (a.ckpt_every or a.eval_every)
    start = 0
    if a.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        assert ck['total'] == total and all(ck['args'].get(k, SAME_DEFAULT.get(k)) == getattr(a, k) for k in SAME), (
            'checkpoint from another run (different stores or arguments)'
        )
        with torch.no_grad():
            for n, v in ck['train'].items():
                model.get_parameter(n).copy_(v)
        opt.load_state_dict(ck['opt'])
        sched.load_state_dict(ck['sched'])
        torch.set_rng_state(ck['torch_rng'])
        if dev.type == 'cuda' and ck.get('cuda_rng') is not None:
            torch.cuda.set_rng_state(ck['cuda_rng'])
        start = ck['step']
        log(f'resumed from step {start}')
    log(
        f'steps {total} (from {start}) x {a.accum} micro-batch(es) of <= {a.tokens} tokens, {n_feeds} feed passes, '
        f'{sum(int(toks[s][bb].sum()) for s, bb, _ in plan[:n_micro]) / 1e6:.1f} M tokens'
    )

    def checkpoint(step):
        tmp = ckpt_path.with_suffix('.tmp')
        torch.save(
            {
                'train': {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad},
                'opt': opt.state_dict(),
                'sched': sched.state_dict(),
                'step': step,
                'total': total,
                'args': vars(a),
                'torch_rng': torch.get_rng_state(),
                'cuda_rng': torch.cuda.get_rng_state() if dev.type == 'cuda' else None,
            },
            tmp,
        )
        os.replace(tmp, ckpt_path)

    feed = ordered_map(lambda x: trs[x[0]].batch_np(x[1], epoch=x[2]), plan[start * a.accum : n_micro], a.workers)
    model.train()
    run = rel = 0.0
    t_run, n_tok, n_fd, t_side = time.time(), 0, 0, 0.0
    if dev.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    for step in range(start + 1, total + 1):
        micro = plan[(step - 1) * a.accum : min(step * a.accum, n_micro)]
        opt.zero_grad(set_to_none=True)
        lv, base = accumulate(model, [next(feed) for _ in micro], dev, a.no_pos, a.teacher is not None, a.kd, a.kd_temp)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()
        first = step == start + 1
        run = lv if first else 0.98 * run + 0.02 * lv
        rel = lv - base if first else 0.98 * rel + 0.02 * (lv - base)
        n_tok += sum(int(toks[st_i][bb].sum()) for st_i, bb, _ in micro)
        n_fd += sum(len(bb) for _, bb, _ in micro)
        if step % a.log_every == 0 or step == total:
            dt = max(time.time() - t_run - t_side, 1e-6)
            mem = f', peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GB' if dev.type == 'cuda' else ''
            log(
                f'step {step}/{total} loss {run:.4f} rel {rel:+.4f} | {n_fd / dt:.1f} feeds/s, {n_tok / dt / 1e3:.1f} K tokens/s, '
                f'ETA {(total - step) / ((step - start) / dt) / 60:.0f} min{mem}'
            )
        t1 = time.time()
        if step % a.eval_every == 0 and step < total:
            r = metrics(va, score(model, va, dev, a.budget, a.workers, ev_feeds), val_key)
            log(f'eval ({len(ev_feeds)} val feeds) {r} ({time.time() - t1:.0f}s)')
        if step % ckpt_every == 0 and step < total:
            checkpoint(step)
            if a.stop_at and step >= a.stop_at:
                log(f'stopped at step {step} (--stop_at), checkpoint {ckpt_path.name}')
                feed.close()
                return {'stopped_at': step}
        t_side += time.time() - t1
    feed.close()
    save_ranker(model, cfg, C.art(f'llm_{a.tag}.pt'))
    if a.final_fp32:
        model.set_fp32(True)
    S = score(model, va, dev, a.budget, a.workers)
    rep = write_member(model, cfg, f'llm_{a.tag}', dev, a.budget, a.workers, val_key, a.score_test, log, S_val=S)
    rep['precision'] = precision(model)
    model.set_fp32(False)
    log(f'FINAL (last weights) {json.dumps(rep)}')
    C.art(f'result_llm_{a.tag}.json').write_text(
        json.dumps({**vars(a), **rep, 'minutes': round((time.time() - t0) / 60, 1)}, indent=1)
    )
    ckpt_path.unlink(missing_ok=True)
    log('done')
    return rep


def predict_main(argv=None) -> dict:
    ap = argparse.ArgumentParser(prog='avito-ranker-v2 llm-predict')
    ap.add_argument('tag', help='artifacts/llm_<tag>.pt (a PHLoRA file: <tag>_ph<k>)')
    ap.add_argument('--no_test', action='store_true')
    ap.add_argument('--budget', type=int, default=32768)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--device', default='auto')
    ap.add_argument(
        '--fp32',
        action='store_true',
        help='float32 scoring (TF32 matmuls): removes the bf16 noise of the batch layout '
        '(llm-check: 7-11%% of the within-feed spread); a GPU with >= 40 GB loads the '
        'base in float32 (≈ 32 GB), a smaller one keeps bf16 weights and casts each '
        'layer to float32 while it runs (same numbers)',
    )
    ap.add_argument('--no_tf32', action='store_true', help='with --fp32: full float32 matmuls (several times slower)')
    ap.add_argument('--suffix', default='', help='member name llm_<tag><suffix> (e.g. _fp32), so bf16 files are kept')
    a = ap.parse_args(argv)
    t0 = time.time()
    log = lambda m: print(f'[{time.time() - t0:7.0f}s] {m}', flush=True)
    dev = pick(a.device)
    if a.no_tf32:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    upcast = a.fp32 and dev.type == 'cuda' and not big_gpu(dev)
    model, cfg = load_ranker(
        C.ART / f'llm_{a.tag}.pt', dev, dtype=torch.float32 if (a.fp32 and not upcast) else torch.bfloat16
    )
    if upcast:
        model.set_fp32(True)
    log(f'llm_{a.tag}.pt scored in {precision(model)}')
    kp = C.ART / 'key8_val.parquet'
    rep = write_member(
        model,
        cfg,
        f'llm_{a.tag}{a.suffix}',
        dev,
        a.budget,
        a.workers,
        pl.read_parquet(kp) if kp.exists() else None,
        not a.no_test,
        log,
    )
    rep['precision'] = precision(model)
    return rep


def teacher_main(argv=None) -> dict:
    from .teacher import feed_log_softmax, train_tags

    ap = argparse.ArgumentParser(prog='avito-ranker-v2 llm-teacher')
    ap.add_argument('name')
    ap.add_argument('tag', help='artifacts/llm_<tag>.pt')
    ap.add_argument(
        '--train', action='append', default=None, help='train store tag (repeat; default: every finished train store)'
    )
    ap.add_argument('--budget', type=int, default=32768)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args(argv)
    t0 = time.time()
    log = lambda m: print(f'[{time.time() - t0:7.0f}s] {m}', flush=True)
    dev = pick(a.device)
    model, cfg = load_ranker(C.ART / f'llm_{a.tag}.pt', dev)
    members = [f'llm:{a.tag}']
    tags = a.train or train_tags()
    done = {}
    for i, tag in enumerate(tags):
        path = C.STORE / tag
        dst, meta_path = path / f'teacher_{a.name}.npy', path / f'teacher_{a.name}.json'
        if (
            dst.exists()
            and meta_path.exists()
            and not a.force
            and json.loads(meta_path.read_text()).get('members') == members
        ):
            log(f'{tag}: teacher_{a.name} ready, skipped')
            done[tag] = 'skipped'
            continue
        t1 = time.time()
        st = store_for(tag, cfg)
        lp = feed_log_softmax(score(model, st, dev, a.budget, a.workers), st.c_off).astype(np.float16)
        tmp = dst.with_suffix('.tmp.npy')
        np.save(tmp, lp)
        tmp.replace(dst)
        meta = {'members': members, 'rows': int(len(lp)), 'feeds': int(st.n), 'created': time.strftime('%F %T')}
        meta_path.write_text(json.dumps(meta))
        p = np.exp(lp.astype(np.float64))
        cf = st.npos > 0
        log(
            f'{tag}: {st.n} feeds in {time.time() - t1:.0f}s -> {dst.name}; teacher mass on the clicks per clicked feed '
            f'{p[st.tgt > 0].sum() / max(int(cf.sum()), 1):.3f} (uniform {np.mean(st.npos[cf] / st.M[cf]):.3f}); '
            f'ETA {(time.time() - t0) / (i + 1) * (len(tags) - i - 1) / 60:.0f} min'
        )
        done[tag] = meta
    log('done')
    return done


def _sub(b: dict, rows=None, slots=None) -> dict:
    out = {}
    for k, v in b.items():
        v = v if rows is None else v[rows]
        out[k] = v[:, slots] if (slots is not None and k in C_KEYS) else v
    return out


@torch.no_grad()
def run_checks(model: LLMRanker, b: dict, tol: float = 1e-4, log=print) -> dict:
    model.eval()
    g = torch.Generator(device='cpu').manual_seed(0)
    for m in lora_modules(model).values():
        m.lora_B.copy_(torch.randn(m.lora_B.shape, generator=g) * 0.02)
    model.head.weight.copy_(torch.randn(model.head.weight.shape, generator=g) / model.D**0.5)
    cv = b['c_valid']
    Bn, Mm = cv.shape
    res = {}

    def close(x, y, fe=None):
        x, y = (t.float().cpu().numpy().ravel().astype(np.float64) for t in (x, y))
        d = float(np.abs(x - y).max()) if len(x) else 0.0
        yc = (
            y
            if fe is None
            else y - pl.DataFrame({'f': fe, 'y': y}).select(pl.col('y').mean().over('f'))['y'].to_numpy()
        )
        rel = float(np.sqrt(np.mean((x - y) ** 2)) / max(float(np.sqrt(np.mean(yc**2))), 1e-12)) if len(x) else 0.0
        return d, rel, rel <= tol

    E, allow, pos_ids, bc, jc, cpos, pre = model.assemble(b)
    hs = model.hidden(E, allow, pos_ids)
    got, want = [], []
    for i in range(Bn):
        p = int(pre[i])
        got.append(hs[i, :p])
        want.append(model.backbone(inputs_embeds=E[i : i + 1, :p], use_cache=False).last_hidden_state[0])
    res['prefix'] = close(torch.cat(got), torch.cat(want))
    s = model(b)
    fe_rows = cv.nonzero(as_tuple=True)[0].cpu().numpy()
    perm = torch.arange(Mm, device=cv.device).repeat(Bn, 1)
    for i in range(Bn):
        mi = int(cv[i].sum())
        perm[i, :mi] = torch.randperm(mi, generator=g).to(cv.device)
    pb = {}
    for k, v in b.items():
        if k in C_KEYS:
            idx = perm.view(Bn, Mm, *([1] * (v.dim() - 2))).expand_as(v)
            pb[k] = v.gather(1, idx)
        else:
            pb[k] = v
    sp = model(pb)
    back = torch.empty_like(sp).scatter_(1, perm, sp)
    res['permutation'] = close(s[cv], back[cv], fe_rows)
    alone = torch.cat([model(_sub(b, slice(i, i + 1))) for i in range(Bn)], 0)
    res['batch'] = close(s[cv], alone[cv], fe_rows)
    old = model.cand_attn
    model.cand_attn = 'self'
    s_self = model(_sub(b, slice(0, 1)))
    m0 = int(cv[0].sum())
    single = torch.cat([model(_sub(b, slice(0, 1), slice(j, j + 1))) for j in range(m0)], 1)
    res['self'] = close(s_self[0, :m0], single[0, :m0], np.zeros(m0, np.int64))
    model.cand_attn = old
    for k, (d, rel, o) in res.items():
        log(f'check {k:12s} max |diff| {d:.2e}, relative RMS {rel:.2e} (tol {tol:g}) -> {"PASS" if o else "FAIL"}')
    return res


def check_main(argv=None) -> dict:
    ap = argparse.ArgumentParser(
        prog='avito-ranker-v2 llm-check',
        description=run_checks.__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument('--tiny', action='store_true')
    ap.add_argument('--feeds', type=int, default=6, help='val feeds of the invariance checks')
    ap.add_argument('--train', default='train_0_32', help='train store of the speed probe')
    ap.add_argument('--tokens', type=int, default=16384, help='padded tokens per step of the speed probe')
    ap.add_argument('--steps', type=int, default=4)
    ap.add_argument('--lmax', type=int, default=64)
    ap.add_argument('--stats', action='store_true')
    ap.add_argument('--device', default='auto')
    ap.add_argument(
        '--fp32',
        action='store_true',
        help='correctness mode: the real model in float32 without TF32 (a GPU < 40 GB: bf16 weights cast to float32 layer by '
        'layer, LLMRanker.set_fp32), relative tol 2e-3, no speed probe',
    )
    a = ap.parse_args(argv)
    t0 = time.time()
    log = lambda m: print(f'[{time.time() - t0:7.0f}s] {m}', flush=True)
    dev = pick(a.device)
    if a.fp32:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(0)
    va = Store(C.STORE / 'val', a.lmax, stats=StatsTable() if a.stats else None)
    upcast = a.fp32 and not a.tiny and dev.type == 'cuda' and not big_gpu(dev)
    bb = (
        load_backbone(dtype=torch.float32 if (a.fp32 and not upcast) else torch.bfloat16)
        if not a.tiny
        else tiny_backbone()
    )
    bb.to(dev)
    x = torch.randn(1, 48, bb.config.hidden_size, generator=torch.Generator().manual_seed(1)).to(
        dev, bb.embed_tokens.weight.dtype
    )
    x = x * 0.02
    with torch.no_grad():
        on = dev.type == 'cuda' and bb.embed_tokens.weight.dtype == torch.bfloat16
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=on):
            ref = bb(inputs_embeds=x, use_cache=False).last_hidden_state.float()
    cfg = default_cfg(va.n_x, tiny=a.tiny, lmax=a.lmax, stats=a.stats)
    model = build_ranker(cfg, dev, backbone=bb)
    log(
        f'loaded {"tiny Qwen3" if a.tiny else AVIBE}: prompt {model.n_text} text tokens {cfg["prompt_ids"]}, embedding RMS {cfg["emb_rms"]:.5f}'
    )
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=on):
        z = model.backbone(inputs_embeds=x, use_cache=False).last_hidden_state.float()
    d0 = float((z - ref).abs().max())
    ok0 = d0 <= (1e-6 if not on else 1e-3) * max(1.0, float(ref.abs().max()))
    log(
        f'check lora_zero   max |diff| {d0:.2e} -> {"PASS" if ok0 else "FAIL"} (zero-initialised adapters leave the model unchanged)'
    )
    rng = np.random.default_rng(0)
    pick_f = np.sort(rng.choice(va.n, a.feeds, replace=False))
    b = to_device(va.batch_np(pick_f), dev)
    if upcast:
        model.set_fp32(True)
    log(f'invariance checks in {precision(model)}')
    on = dev.type == 'cuda' and model.bb_dtype == torch.bfloat16 and not model.upcast
    tol = 0.3 if on else (2e-3 if dev.type == 'cuda' else 1e-4)
    if on:
        log('bf16: the numbers below are the inference noise of the batch layout (correctness: `llm-check --fp32`)')
    res = run_checks(model, b, tol, log=log)
    res['lora_zero'] = (d0, 0.0, ok0)
    if a.fp32:
        bad = [k for k, v in res.items() if not v[-1]]
        log('ALL CHECKS PASS' if not bad else f'FAILED: {bad}')
        if bad:
            sys.exit(1)
        return res

    model.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.train()
    tr_path = C.STORE / a.train
    tr = Store(tr_path, a.lmax, stats=StatsTable() if a.stats else None) if (tr_path / '.done').exists() else va
    tok = feed_tokens(model, tr)
    idx = rng.choice(tr.n, min(tr.n, 20000), replace=False)
    bl = token_batches(tok, idx, a.tokens, np.random.default_rng(1), 256)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)
    if dev.type == 'cuda':
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    times, ntok = [], []
    for k in range(a.steps + 1):
        bt = to_device(tr.batch_np(bl[k]), dev)
        t1 = time.time()
        loss = clicks_loss(model(bt).float(), bt)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if dev.type == 'cuda':
            torch.cuda.synchronize()
        if k:
            times.append(time.time() - t1)
            ntok.append(int(tok[bl[k]].sum()))
    tps = sum(ntok) / sum(times)
    mean_tok = float(tok.mean())
    mem = torch.cuda.max_memory_allocated() / 2**30 if dev.type == 'cuda' else 0.0
    log(
        f'speed: {tps / 1e3:.1f} K tokens/s ({np.mean([len(x) for x in bl[1 : a.steps + 1]]):.0f} feeds per step), peak GPU {mem:.1f} GB; '
        f'mean feed {mean_tok:.0f} tokens -> {100000 * mean_tok / tps / 3600:.2f} h per 100 K training feeds '
        f'(+ scoring val + test ≈ {43000 * mean_tok / (3 * tps) / 60:.0f} min)'
    )
    res['speed_tokens_per_s'] = tps
    bad = [k for k, v in res.items() if isinstance(v, tuple) and not v[-1]]
    log('ALL CHECKS PASS' if not bad else f'FAILED: {bad}')
    if bad:
        sys.exit(1)
    return res


def fetch_main(argv=None) -> str:
    from .llm import fetch, prompt_ids

    ap = argparse.ArgumentParser(prog='avito-ranker-v2 llm-fetch')
    ap.add_argument('--base', default=AVIBE)
    ap.add_argument('--revision', default=AVIBE_REV)
    a = ap.parse_args(argv)
    path = fetch(a.base, a.revision)
    cfgj = json.loads(open(os.path.join(path, 'config.json')).read())
    ids = prompt_ids('ru', a.base, a.revision)
    print(
        f'config: {cfgj["architectures"]} hidden {cfgj["hidden_size"]} layers {cfgj["num_hidden_layers"]} vocab {cfgj["vocab_size"]}; '
        f"prompt 'ru' token counts {[len(x) for x in ids]}",
        flush=True,
    )
    return path


if __name__ == '__main__':
    sys.exit(0 if main() is not None else 1)
