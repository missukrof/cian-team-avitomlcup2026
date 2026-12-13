from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import polars as pl

from ..data import read_feeds

RAW = [
    'feed_id',
    'user_id',
    'timestamp',
    'item_id',
    'category_id',
    'item_id__embedding_idx',
    'history__item_id',
    'history__category_id',
    'history__event_type',
    'history__event_source',
    'history__item_id__embedding_idx',
]
TRACES = ('x', 'h', 'h1', 'h1r')
RECENT = 16
KEYS = ('it', 'cl')


def _pseudo_user(user: pl.Expr, feed: pl.Expr) -> pl.Expr:
    """user 0 (anonymous) -> one pseudo-user per feed (-feed_id), every other id unchanged."""
    return pl.when(user == 0).then(-feed.cast(pl.Int64)).otherwise(user.cast(pl.Int64))


def tables(feeds: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    f = feeds.with_columns(
        pl.col('feed_id').cast(pl.Int64),
        _pseudo_user(pl.col('user_id'), pl.col('feed_id')).alias('user'),
        pl.col('timestamp').cast(pl.Int64).alias('ts'),
    )
    cand = (
        f.select(
            'feed_id',
            'user',
            'ts',
            pl.col('item_id').cast(pl.List(pl.Int64)),
            pl.col('category_id').alias('cat'),
            pl.col('item_id__embedding_idx').alias('emb'),
        )
        .explode(['item_id', 'cat', 'emb'])
        .drop_nulls('item_id')
    )
    hist = (
        f.select(
            'feed_id',
            'user',
            'ts',
            pl.col('history__item_id').cast(pl.List(pl.Int64)).alias('item_id'),
            pl.col('history__category_id').alias('cat'),
            pl.col('history__item_id__embedding_idx').alias('emb'),
            pl.col('history__event_type').alias('et'),
            pl.col('history__event_source').alias('es'),
        )
        .with_columns(pl.int_ranges(0, pl.col('item_id').list.len()).alias('pos'))
        .explode(['item_id', 'cat', 'emb', 'et', 'es', 'pos'])
        .drop_nulls('item_id')
    )
    return cand, hist


def universe(cand: pl.DataFrame, hist: pl.DataFrame) -> pl.DataFrame:
    a = pl.concat([cand.select('item_id', 'emb', 'cat'), hist.select('item_id', 'emb', 'cat')])
    return (
        a.filter(pl.col('item_id') > 0)
        .sort('emb', descending=True)
        .group_by('item_id')
        .agg(pl.col('emb').first(), pl.col('cat').first())
        .sort('item_id')
    )


def _edges(
    x: np.ndarray, thr: float, k: int, device: str, max_elems: int = 150_000_000
) -> tuple[np.ndarray, np.ndarray]:
    import torch

    n = len(x)
    if n < 2:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    dt = torch.float16 if device != 'cpu' else torch.float32
    xt = torch.from_numpy(x).to(device=device, dtype=dt)
    block = max(16, min(n, max_elems // n))
    ri, rj = [], []
    for s in range(0, n, block):
        q = xt[s : s + block]
        sim = q @ xt.T
        b = len(q)
        sim[torch.arange(b, device=device), torch.arange(s, s + b, device=device)] = -2.0
        mask = sim >= thr
        cnt = mask.sum(1)
        heavy = torch.nonzero(cnt > k).flatten()
        if len(heavy):
            v, j = torch.topk(sim[heavy], k, dim=1)
            ok = v >= thr
            hi = heavy.unsqueeze(1).expand_as(j)[ok]
            ri.append((hi + s).cpu().numpy()), rj.append(j[ok].cpu().numpy())
            mask[heavy] = False
        nz = torch.nonzero(mask)
        if len(nz):
            ri.append((nz[:, 0] + s).cpu().numpy()), rj.append(nz[:, 1].cpu().numpy())
    if not ri:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(ri).astype(np.int64), np.concatenate(rj).astype(np.int64)


def _components(n: int, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    g = coo_matrix((np.ones(len(i), np.int8), (i, j)), shape=(n, n))
    return connected_components(g, directed=False)[1].astype(np.int64)


def clusters_of(
    x: np.ndarray,
    thr: float = 0.95,
    k: int = 8,
    max_size: int = 200,
    step: float = 0.01,
    top: float = 0.995,
    device: str = 'cpu',
) -> np.ndarray:
    lab = _components(len(x), *_edges(x, thr, k, device))
    out = np.full(len(x), -1, np.int64)
    nxt = 0
    sizes = np.bincount(lab)
    for c in np.flatnonzero(sizes > max_size):
        idx = np.flatnonzero(lab == c)
        if thr + step <= top + 1e-9:
            sub = clusters_of(x[idx], thr + step, k, max_size, step, top, device)
        else:
            sub = np.arange(len(idx))
        out[idx] = sub + nxt
        nxt += int(sub.max()) + 1
    small = sizes[lab] <= max_size
    _, inv = np.unique(lab[small], return_inverse=True)
    out[small] = inv + nxt
    return out


def near_dup_clusters(
    uni: pl.DataFrame,
    table: np.ndarray,
    thr: float = 0.95,
    k: int = 8,
    max_size: int = 200,
    device: str = 'cpu',
    log=print,
) -> pl.DataFrame:
    item = uni['item_id'].to_numpy()
    emb = uni['emb'].fill_null(-1).to_numpy().astype(np.int64)
    cat = uni['cat'].fill_null(0).to_numpy().astype(np.int64)
    cl = np.full(len(item), -1, np.int64)
    nxt = 0
    t0 = time.time()
    for c in np.unique(cat):
        idx = np.flatnonzero((cat == c) & (emb >= 0))
        if len(idx) == 0:
            continue
        x = np.asarray(table[emb[idx]], np.float32)
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
        lab = clusters_of(x, thr, k, max_size, device=device)
        cl[idx] = lab + nxt
        nxt += int(lab.max()) + 1
        if len(idx) > 200_000:
            log(f'   category {c}: {len(idx)} items -> {int(lab.max()) + 1} clusters ({time.time() - t0:.0f}s)')
    none = cl < 0
    cl[none] = nxt + np.arange(int(none.sum()))
    return pl.DataFrame({'item_id': item, 'cl': cl})


def _count_before(ev: pl.DataFrame, q: pl.DataFrame) -> np.ndarray:
    qq = q.select('key', 'ts', pl.lit(0, pl.Int8).alias('kind'), pl.int_range(pl.len(), dtype=pl.Int64).alias('qi'))
    ee = ev.select('key', 'ts', pl.lit(1, pl.Int8).alias('kind'), pl.lit(None, pl.Int64).alias('qi'))
    a = pl.concat([qq, ee]).sort(['key', 'ts', 'kind'])
    a = a.with_columns(pl.col('kind').cast(pl.Int32).cum_sum().over('key').alias('n'))
    return a.filter(pl.col('kind') == 0).sort('qi')['n'].to_numpy().astype(np.int64)


def distinct_user_counts(events: pl.DataFrame, queries: pl.DataFrame, causal: bool) -> np.ndarray:
    first = events.group_by('user', 'key').agg(pl.col('ts').min())
    q = queries.select('user', 'key', 'ts').with_row_index('qi')
    own = q.join(first.rename({'ts': 'own'}), on=['user', 'key'], how='left').sort('qi')['own'].to_numpy()
    own = np.where(np.isnan(own.astype(np.float64)), np.inf, own.astype(np.float64))
    if causal:
        n = _count_before(first.select('key', 'ts'), q.select('key', 'ts'))
        mine = own < q['ts'].to_numpy()
    else:
        tot = first.group_by('key').agg(pl.len().alias('n'))
        n = q.join(tot, on='key', how='left').sort('qi')['n'].fill_null(0).to_numpy().astype(np.int64)
        mine = np.isfinite(own)
    return n - mine.astype(np.int64)


def trace_events(cand: pl.DataFrame, hist: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """trace -> rows (user, item_id, ts)"""
    h = hist.select('user', 'item_id', 'ts', 'et', 'es', 'pos')
    clk = (pl.col('et') == 1) & (pl.col('es') == 1)
    return {
        'x': cand.select('user', 'item_id', 'ts'),
        'h': h.select('user', 'item_id', 'ts'),
        'h1': h.filter(clk).select('user', 'item_id', 'ts'),
        'h1r': h.filter(clk & (pl.col('pos') < RECENT)).select('user', 'item_id', 'ts'),
    }


def raw_counts(cand: pl.DataFrame, hist: pl.DataFrame, clusters: pl.DataFrame) -> pl.DataFrame:
    ev = trace_events(cand, hist)
    q = cand.select('feed_id', 'user', 'ts', 'item_id', 'cat').join(clusters, on='item_id', how='left')
    out = q.select('feed_id', 'item_id', 'cat')
    for key, col in (('it', 'item_id'), ('cl', 'cl')):
        qk = q.select('user', 'ts', pl.col(col).alias('key'))
        for tr, e in ev.items():
            ek = e.join(clusters, on='item_id', how='left') if key == 'cl' else e
            ek = ek.select('user', 'ts', pl.col(col).alias('key')).drop_nulls('key')
            for v, causal in (('c', True), ('w', False)):
                out = out.with_columns(
                    pl.Series(f'{v}_{tr}_{key}', distinct_user_counts(ek, qk, causal), dtype=pl.Int32)
                )
    return out


def eb_fit(h: np.ndarray, x: np.ndarray, cat: np.ndarray, min_keys: int = 200) -> dict[int, tuple[float, float]]:
    d = x.astype(np.float64) + 1.0
    h = h.astype(np.float64)

    def one(m):
        mu = h[m].sum() / d[m].sum()
        if mu <= 0:
            return 1e-9, 1e6
        inv_a = (((h[m] - mu * d[m]) ** 2 - mu * d[m]).sum()) / ((mu * d[m]) ** 2).sum()
        return float(mu), float(np.clip(1.0 / inv_a, 0.05, 1e6)) if inv_a > 0 else 1e6

    pri = {-1: one(np.ones(len(h), bool))}
    for c in np.unique(cat):
        m = cat == c
        pri[int(c)] = one(m) if m.sum() >= min_keys else pri[-1]
    return pri


def eb_log_rate(h: np.ndarray, x: np.ndarray, cat: np.ndarray, prior: dict[int, tuple[float, float]]) -> np.ndarray:
    mu = np.array([prior.get(int(c), prior[-1])[0] for c in cat]) if len(cat) else np.zeros(0)
    a = np.array([prior.get(int(c), prior[-1])[1] for c in cat]) if len(cat) else np.zeros(0)
    d = x.astype(np.float64) + 1.0
    return np.log((h + a) / (d + a / mu) / mu)


def key_level(cand: pl.DataFrame, hist: pl.DataFrame, clusters: pl.DataFrame, key: str) -> pl.DataFrame:
    ev = trace_events(cand, hist)
    col = 'item_id' if key == 'it' else 'cl'
    cats = cand.select('item_id', 'cat').unique('item_id')
    if key == 'cl':
        cats = cats.join(clusters, on='item_id', how='left').group_by('cl').agg(pl.col('cat').first())
    res = cats.rename({col: 'key'}) if key == 'cl' else cats.rename({'item_id': 'key'})
    for tr in ('x', 'h1'):
        e = ev[tr].join(clusters, on='item_id', how='left') if key == 'cl' else ev[tr]
        n = e.select('user', pl.col(col).alias('key')).unique().group_by('key').agg(pl.len().alias(tr))
        res = res.join(n, on='key', how='left')
    return res.with_columns(pl.col('x').fill_null(0), pl.col('h1').fill_null(0))


def features(counts: pl.DataFrame, priors: dict[str, dict]) -> pl.DataFrame:
    """Feature table: log1p of every count + {c,w}_eb_{it,cl} (EB log rate of h1 per exposure)."""
    cat = counts['cat'].fill_null(0).to_numpy()
    out = counts.select('feed_id', 'item_id')
    for c in counts.columns:
        if c[:2] in ('c_', 'w_'):
            out = out.with_columns(pl.Series(c, np.log1p(counts[c].to_numpy().astype(np.float64))))
    for v in ('c', 'w'):
        for key in KEYS:
            out = out.with_columns(
                pl.Series(
                    f'{v}_eb_{key}',
                    eb_log_rate(
                        counts[f'{v}_h1_{key}'].to_numpy(), counts[f'{v}_x_{key}'].to_numpy(), cat, priors[key]
                    ),
                )
            )
    return out


def build(
    files: list[Path],
    table: np.ndarray,
    priors: dict[str, dict] | None = None,
    thr: float = 0.95,
    device: str = 'cpu',
    log=print,
) -> tuple[pl.DataFrame, dict[str, dict], dict]:
    t0 = time.time()
    feeds = read_feeds(files, RAW)
    cand, hist = tables(feeds)
    del feeds
    uni = universe(cand, hist)
    log(f'   {cand.height} candidate rows, {hist.height} history rows, {uni.height} items ({time.time() - t0:.0f}s)')
    clusters = near_dup_clusters(uni, table, thr=thr, device=device, log=log)
    sz = clusters.group_by('cl').len()['len'].to_numpy()
    info = {
        'items': uni.height,
        'clusters': int(len(sz)),
        'items_in_multi': float((sz[sz > 1]).sum() / uni.height),
        'max_cluster': int(sz.max()),
    }
    log(
        f'   clusters: {info["clusters"]} for {info["items"]} items, items in clusters of 2+ {info["items_in_multi"]:.3f}, largest '
        f'{info["max_cluster"]} ({time.time() - t0:.0f}s)'
    )
    counts = raw_counts(cand, hist, clusters)
    log(f'   counts ready ({time.time() - t0:.0f}s)')
    if priors is None:
        priors = {}
        for key in KEYS:
            kl = key_level(cand, hist, clusters, key)
            priors[key] = eb_fit(kl['h1'].to_numpy(), kl['x'].to_numpy(), kl['cat'].fill_null(0).to_numpy())
        log(
            '   EB priors (pooled mu, a): '
            + ', '.join(f'{k} {priors[k][-1][0]:.4f} / {priors[k][-1][1]:.3g}' for k in KEYS)
        )
    return features(counts, priors), priors, info
