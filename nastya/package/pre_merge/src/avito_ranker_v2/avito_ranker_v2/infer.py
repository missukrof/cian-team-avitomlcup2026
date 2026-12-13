from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
import os
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import polars as pl
import torch

from . import common as C
from .model import IRS, Store, to_device


_FORK_FN = None


def _fork_call(x):
    return _FORK_FN(x)


def _worker_init():
    os.environ['OMP_NUM_THREADS'] = '1'
    torch.set_num_threads(1)


def ordered_map(fn, items, workers: int, depth: int | None = None, processes: bool = False):
    global _FORK_FN
    it = iter(items)
    depth = depth or 2 * workers + 2
    if processes:
        _FORK_FN = fn
        ex = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('fork'), initializer=_worker_init)
        call = _fork_call
    else:
        ex = ThreadPoolExecutor(max_workers=workers)
        call = fn
    try:
        dq = deque(ex.submit(call, x) for x in itertools.islice(it, depth))
        while dq:
            res = dq.popleft().result()
            nxt = next(it, None)
            if nxt is not None:
                dq.append(ex.submit(call, nxt))
            yield res
    finally:
        ex.shutdown(wait=True, cancel_futures=True)


def pick_device(name: str = 'auto') -> torch.device:
    if name != 'auto':
        return torch.device(name)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        return torch.device('cuda')
    return torch.device('mps' if torch.backends.mps.is_available() else 'cpu')


def autocast(device: torch.device, amp: str):
    if amp == 'bf16' and device.type == 'cuda':
        return torch.autocast('cuda', dtype=torch.bfloat16)
    return torch.autocast('cpu', enabled=False)


def eval_batches(st: Store, budget: int = 12000) -> list:
    idx = np.argsort(st.M, kind='stable')
    out, i = [], 0
    while i < len(idx):
        j = i
        while j < len(idx) and (j - i + 1) * st.M[idx[j]] <= budget:
            j += 1
        j = max(j, i + 1)
        out.append(idx[i:j])
        i = j
    return out


def tta_keep(feed_id: np.ndarray, L: int, k: int, drop: float, seed: int = 0) -> np.ndarray:
    c = np.uint64((k * 0x94D049BB133111EB + seed * 0xD6E8FEB86659FD93 + 0x2545F4914F6CDD1D) % 2**64)
    slot = np.arange(L, dtype=np.uint64)[None] * np.uint64(0xC2B2AE3D27D4EB4F)
    x = feed_id.astype(np.uint64)[:, None] * np.uint64(0x9E3779B97F4A7C15) + slot + c
    x ^= x >> np.uint64(30)
    x *= np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(27)
    x *= np.uint64(0x94D049BB133111EB)
    x ^= x >> np.uint64(31)
    return (x >> np.uint64(11)).astype(np.float64) * 2.0**-53 >= drop


def feed_z(s: np.ndarray, cv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = np.maximum(cv.sum(1, keepdims=True), 1)
    m = np.where(cv, s, 0.0).sum(1, keepdims=True) / n
    sd = np.sqrt(np.where(cv, (s - m) ** 2, 0.0).sum(1, keepdims=True) / n)
    return np.where(cv, (s - m) / np.where(sd > 0, sd, 1.0), 0.0), m, sd


def tta_average(
    model: IRS, b: dict, nb: dict, s0: np.ndarray, feed_id: np.ndarray, k: int, drop: float, seed: int
) -> np.ndarray:
    cv = nb['c_valid']
    z0, _, sd0 = feed_z(s0.astype(np.float64), cv)
    acc = np.zeros_like(z0)
    keys = [x for x in ('h_valid', 'h_any') if x in nb]
    ev = nb['h_any'] if 'h_any' in nb else nb['h_valid']
    rows, newest = np.arange(len(feed_id)), nb['h_valid'].argmax(1)
    for p in range(1, k + 1):
        keep = tta_keep(feed_id, ev.shape[1], p, drop, seed)
        keep[:, 0] = True
        keep[rows, newest] = True
        ch = (ev & ~keep).any(1)
        if not ch.any():
            continue
        kt = torch.from_numpy(keep).to(b['h_valid'].device)
        zp = feed_z(model({**b, **{x: b[x] & kt for x in keys}}).float().cpu().numpy().astype(np.float64), cv)[0]
        acc[ch] += zp[ch] - z0[ch]
    return (s0 + sd0 * acc / (k + 1)).astype(np.float32)


def score_passes(
    model: IRS,
    st: Store,
    device,
    amp: str = 'off',
    workers: int = 6,
    tta: int = 0,
    tta_drop: float = 0.15,
    tta_seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    was = model.training
    model.eval()
    S = np.empty(len(st.item), np.float32)
    S0 = np.empty(len(st.item), np.float32) if tta > 0 else S
    bl = eval_batches(st)
    with torch.no_grad(), autocast(device, amp):
        for bi, nb in zip(bl, ordered_map(st.batch_np, bl, workers)):
            b = to_device(nb, device)
            s0 = model(b).float().cpu().numpy()
            s = tta_average(model, b, nb, s0, st.feed_id[bi], tta, tta_drop, tta_seed) if tta > 0 else s0
            M = st.M[bi]
            for r, f in enumerate(bi):
                S[st.c_off[f] : st.c_off[f + 1]] = s[r, : M[r]]
                if tta > 0:
                    S0[st.c_off[f] : st.c_off[f + 1]] = s0[r, : M[r]]
    model.train(was)
    assert np.isfinite(S).all(), 'non-finite scores'
    return S, S0


def score_store(
    model: IRS,
    st: Store,
    device,
    amp: str = 'off',
    workers: int = 6,
    tta: int = 0,
    tta_drop: float = 0.15,
    tta_seed: int = 0,
) -> np.ndarray:
    return score_passes(model, st, device, amp, workers, tta, tta_drop, tta_seed)[0]


def frame(st: Store, S: np.ndarray) -> pl.DataFrame:
    return pl.DataFrame(
        {'feed_id': np.repeat(st.feed_id, st.M).astype(np.int64), 'item_id': st.item.astype(np.int64), 'score': S}
    )


def val_report(st: Store, S: np.ndarray) -> dict:
    """NDCG of the score alone on the val halves"""
    fe = np.repeat(st.feed_id, st.M).astype(np.int64)
    day = C.msk_day(np.repeat(st.ts, st.M))
    out = {}
    for h, m in (('A', day < C.VAL_B_DAY), ('B', day >= C.VAL_B_DAY)):
        out[h] = round(float(C.ndcg_per_feed(fe[m], S[m], st.tgt[m]).mean()), 5) if m.any() else None
    return out


def paired_ndcg(st: Store, S_new: np.ndarray, S_base: np.ndarray, feeds: np.ndarray) -> dict:
    m = np.repeat(feeds, st.M)
    fe = np.repeat(st.feed_id, st.M).astype(np.int64)[m]
    new, base = C.ndcg_per_feed(fe, S_new[m], st.tgt[m]), C.ndcg_per_feed(fe, S_base[m], st.tgt[m])
    d = new - base
    clicked = np.bincount(np.repeat(np.arange(st.n), st.M), weights=st.tgt, minlength=st.n) > 0
    return {
        'feeds': int(len(d)),
        'feeds_with_clicks': int(clicked[feeds].sum()),
        'base': round(float(base.mean()), 5),
        'new': round(float(new.mean()), 5),
        'gain': round(float(d.mean()), 6),
        'se': round(float(d.std(ddof=1) / np.sqrt(len(d))), 6) if len(d) > 1 else 0.0,
        'changed': round(float((d != 0).mean()), 4),
    }


def write_submission(test_frame: pl.DataFrame, path) -> pl.DataFrame:
    """join to sample_submission and check: every pair once, no extra pairs, finite float32 scores"""
    tmpl = pl.read_parquet(C.DATA / 'sample_submission.parquet').select('feed_id', 'item_id')
    assert test_frame.select('feed_id', 'item_id').n_unique() == test_frame.height, 'duplicate pairs in scores'
    sub = (
        tmpl.with_row_index('r')
        .join(
            test_frame.with_columns(pl.col('feed_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32)),
            on=['feed_id', 'item_id'],
            how='left',
        )
        .sort('r')
        .drop('r')
    )
    assert sub.height == tmpl.height == test_frame.height, (
        f'rows: joined {sub.height}, template {tmpl.height}, scores {test_frame.height}'
    )
    assert sub['score'].null_count() == 0, 'pairs of the template without a score'
    sub = sub.select(
        pl.col('feed_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32), pl.col('score').cast(pl.Float32)
    )
    assert np.isfinite(sub['score'].to_numpy()).all()
    sub.write_parquet(path)
    return sub


def save_model(model: IRS, cfg: dict, path, extra: dict | None = None) -> None:
    torch.save({'state': model.state_dict(), 'cfg': cfg, **(extra or {})}, path)


def load_model(tag: str, device) -> tuple[IRS, dict]:
    obj = torch.load(C.ART / f'model_{tag}.pt', map_location='cpu', weights_only=False)
    if 'state' in obj:
        state, cfg = obj['state'], obj['cfg']
    else:
        r = json.loads((C.ART / f'result_{tag}.json').read_text())
        state, cfg = obj, {'d': r['d'], 'lmax': r['lmax'], 'n_x': int(obj['x_mlp.0.weight'].shape[1])}
    if hasattr(IRS, 'from_cfg'):
        model = IRS.from_cfg(cfg)
    else:
        model = IRS(
            n_x=cfg['n_x'],
            d=cfg['d'],
            aux=bool(cfg.get('aux', False)),
            syn_head=bool(cfg.get('syn_head', False)),
            syn_bias=bool(cfg.get('syn_bias', False)),
            len_attn=bool(cfg.get('len_attn', False)),
        )
    model.load_state_dict(state)

    model.val_fit = (obj.get('adapt') or {}).get('fit') if 'state' in obj else None
    return model.to(device), cfg


def store_kw(cfg: dict) -> dict:
    from . import model as model_module

    if hasattr(model_module, 'store_kwargs'):
        return dict(model_module.store_kwargs(cfg))
    from .stats import StatsTable

    return {'stats': StatsTable() if cfg.get('stats') else None, 'syn_col': bool(cfg.get('syn_col'))}


def write_outputs(model: IRS, tag: str, stores: dict, device, amp: str = 'off', log=print, workers: int = 6) -> dict:
    rep = {}
    for split, st in stores.items():
        if split == 'val' and getattr(model, 'val_fit', None):
            log(
                f'val: skipped — model_{tag}.pt was adapted on the val labels (halves {model.val_fit}), its val scores are in-sample '
                f'(honest val scores: the out-of-fold file of `avito-ranker-v2 adapt --mode full`)'
            )
            continue
        S = score_store(model, st, device, amp, workers)
        fr = frame(st, S)
        fr.write_parquet(C.art(f'v2_{tag}_{split}.parquet'))
        msg = f'{split}: {fr.height} rows scored -> v2_{tag}_{split}.parquet'
        if split == 'val':
            rep = val_report(st, S)
        if split == 'test':
            write_submission(fr, C.art(f'sub_v2_{tag}.parquet'))
            msg += f', sub_v2_{tag}.parquet (checked against sample_submission)'
        log(msg)
    return rep


def tta_main(argv=None) -> dict:
    ap = argparse.ArgumentParser(
        prog='avito-ranker-v2 tta', description=tta_main.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('tag')
    ap.add_argument('--k', type=int, default=4, help='passes with dropped history events, on top of the plain pass')
    ap.add_argument('--drop', type=float, default=0.15, help='probability of dropping a history event in a pass')
    ap.add_argument('--seed', type=int, default=0, help='seed of the masks')
    ap.add_argument('--splits', default='val,test')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--amp', default='off', choices=['off', 'bf16'])
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args(argv)
    if a.k < 1 or not 0 < a.drop < 1:
        raise SystemExit('--k must be >= 1 and --drop inside (0, 1)')
    t0 = time.time()
    log = lambda m: print(f'[{time.time() - t0:6.0f}s] {m}', flush=True)
    dev = pick_device(a.device)
    model, cfg = load_model(a.tag, dev)
    kw = store_kw(cfg)
    out = {'tag': a.tag, 'k': a.k, 'drop': a.drop, 'seed': a.seed}
    name = f'{a.tag}_tta{a.k}'
    for split in a.splits.split(','):
        if split == 'val' and model.val_fit:
            log(
                f'val: skipped — model_{a.tag}.pt was adapted on the val labels (halves {model.val_fit}), its val scores are in-sample'
            )
            continue
        st = Store(C.STORE / split, cfg['lmax'], **kw)
        S, S0 = score_passes(model, st, dev, a.amp, a.workers, a.k, a.drop, a.seed)
        fr = frame(st, S)
        fr.write_parquet(C.art(f'v2_{name}_{split}.parquet'))
        log(f'{split}: {fr.height} rows, {a.k} + 1 passes -> v2_{name}_{split}.parquet')
        if split == 'val':
            B = st.day >= C.VAL_B_DAY
            out['val'] = {h: paired_ndcg(st, S, S0, m) for h, m in (('A', ~B), ('B', B)) if m.any()}
            for h, r in out['val'].items():
                log(
                    f'val-{h}: plain {r["base"]:.5f} -> averaged {r["new"]:.5f}, gain {r["gain"]:+.5f} ± {r["se"]:.5f} '
                    f'(NDCG changed on {100 * r["changed"]:.1f}% of {r["feeds"]} feeds)'
                )
        if split == 'test':
            write_submission(fr, C.art(f'sub_v2_{name}.parquet'))
            log(f'test: sub_v2_{name}.parquet (checked against sample_submission)')
    C.art(f'tta_{a.tag}.json').write_text(json.dumps(out, indent=1))
    return out
