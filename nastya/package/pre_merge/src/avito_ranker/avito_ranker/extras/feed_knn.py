from __future__ import annotations

import time

import numpy as np
import torch

SHIFT = 24
PAYLOAD_MASK = (1 << SHIFT) - 1


def pack_keys(emb_idx: np.ndarray, payload: np.ndarray) -> np.ndarray:
    """int64 keys of the rows with an embedding (emb_idx >= 0); payload must fit in SHIFT bits."""
    emb_idx = np.asarray(emb_idx, np.int64)
    payload = np.asarray(payload, np.int64)
    if len(payload) and (payload.min() < 0 or payload.max() > PAYLOAD_MASK):
        raise ValueError(f'payload out of range [0, {PAYLOAD_MASK}]: {payload.min()}..{payload.max()}')
    ok = emb_idx >= 0
    return (emb_idx[ok] << SHIFT) | payload[ok]


def normalise(rows: np.ndarray) -> torch.Tensor:
    """int8 / float rows -> float32 L2-normalised torch rows (zero rows stay zero)."""
    x = torch.from_numpy(np.ascontiguousarray(rows)).float()
    return x / x.norm(dim=1, keepdim=True).clamp_min(1e-6)


def stream_rows(table: np.ndarray, keys: np.ndarray, block_rows: int | None = None, keys_per_block: int = 1_000_000):
    if len(keys) and np.any(keys[1:] < keys[:-1]):
        raise ValueError('keys must be sorted')
    n = table.shape[0]
    if block_rows is None:
        block_rows = max(10_000, int(n * keys_per_block / max(len(keys), 1)))
    lo = 0
    for s in range(0, n, block_rows):
        e = min(n, s + block_rows)
        hi = int(np.searchsorted(keys, np.int64(e) << SHIFT, side='left'))
        if hi > lo:
            k = keys[lo:hi]
            ridx = (k >> SHIFT) - s
            first, last = int(ridx[0]), int(ridx[-1]) + 1
            blk = np.asarray(table[s + first : s + last])
            yield k & PAYLOAD_MASK, normalise(blk[ridx - first])
        lo = hi
    if lo != len(keys):
        raise ValueError(f'{len(keys) - lo} keys point past the table ({n} rows)')


def group_sums(
    table: np.ndarray, keys: np.ndarray, n_groups: int, block_rows: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    sums = torch.zeros(n_groups, table.shape[1], dtype=torch.float32)
    cnt = np.zeros(n_groups, np.int64)
    for g, x in stream_rows(table, keys, block_rows):
        sums.index_add_(0, torch.from_numpy(g), x)
        cnt += np.bincount(g, minlength=n_groups)
    return sums.numpy(), cnt


def pca_basis(x: np.ndarray, dim: int, sample: int = 400_000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(x), min(sample, len(x)), replace=False))
    s = np.asarray(x[idx], np.float64)
    mu = s.mean(0)
    cov = np.cov(s - mu, rowvar=False)
    val, vec = np.linalg.eigh(cov)
    vec = vec[:, np.argsort(val)[::-1][:dim]]
    vec *= np.sign(vec[np.abs(vec).argmax(0), np.arange(vec.shape[1])])
    return mu.astype(np.float32), vec.astype(np.float32)


def project(x: np.ndarray, mu: np.ndarray, basis: np.ndarray, chunk: int = 1_000_000) -> np.ndarray:
    """L2-normalised ((x - mu) @ basis) as float16 (zero rows of x -> zero)."""
    out = np.zeros((len(x), basis.shape[1]), np.float16)
    for s in range(0, len(x), chunk):
        xx = np.asarray(x[s : s + chunk], np.float32)
        p = (xx - mu) @ basis
        nrm = np.linalg.norm(p, axis=1, keepdims=True)
        p = np.where(nrm > 1e-9, p / np.maximum(nrm, 1e-9), 0.0)
        p[~np.any(xx != 0, axis=1)] = 0.0
        out[s : s + chunk] = p
    return out


def knn_other(
    q: np.ndarray,
    q_user: np.ndarray,
    base: np.ndarray,
    base_user: np.ndarray,
    k: int,
    chunk: int = 512,
    device: str | None = None,
    extra: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    dev = torch.device(device or ('mps' if torch.backends.mps.is_available() else 'cpu'))
    B = torch.from_numpy(np.ascontiguousarray(base, np.float16)).to(dev)
    bu = np.asarray(base_user, np.int64)
    out_i = np.full((len(q), k), -1, np.int64)
    out_s = np.full((len(q), k), -np.inf, np.float32)
    zero = ~np.any(np.asarray(q) != 0, axis=1)
    for s in range(0, len(q), chunk):
        qq = torch.from_numpy(np.ascontiguousarray(q[s : s + chunk], np.float16)).to(dev)
        sim = qq @ B.T
        if dev.type == 'cpu':
            sim = sim.float()
        kk = min(k + extra, B.shape[0])
        while True:
            v, ix = torch.topk(sim, kk, dim=1)
            v, ix = v.float().cpu().numpy(), ix.cpu().numpy()
            own = (q_user[s : s + chunk, None] != 0) & (bu[ix] == q_user[s : s + chunk, None])
            enough = (~own).sum(1) >= min(k, B.shape[0])
            if enough.all() or kk == B.shape[0]:
                break
            kk = min(B.shape[0], kk * 4)
        for r in range(len(ix)):
            keep = np.flatnonzero(~own[r])[:k]
            out_i[s + r, : len(keep)], out_s[s + r, : len(keep)] = ix[r, keep], v[r, keep]
        del sim
    out_i[zero], out_s[zero] = -1, -np.inf
    return out_i, out_s


def position_curve(pos: np.ndarray, y: np.ndarray, cap: int = 255) -> np.ndarray:
    p = np.minimum(np.asarray(pos, np.int64), cap)
    shows = np.bincount(p, minlength=cap + 1).astype(np.float64)
    clicks = np.bincount(p, np.asarray(y, np.float64), minlength=cap + 1)
    rate = clicks / np.maximum(shows, 1)
    rate[shows == 0] = clicks.sum() / max(shows.sum(), 1)
    return rate


def context_sums(
    group: np.ndarray,
    feed: np.ndarray,
    y: np.ndarray,
    e: np.ndarray,
    comp: np.ndarray,
    n_groups: int,
    chunk: int = 4_000_000,
) -> dict[str, np.ndarray]:
    group = np.asarray(group, np.int64)
    d = comp.shape[1]
    s_all = torch.zeros(n_groups, d)
    s_clk = torch.zeros(n_groups, d)
    for s in range(0, len(group), chunk):
        g = torch.from_numpy(group[s : s + chunk])
        c = torch.from_numpy(np.asarray(comp[feed[s : s + chunk]], np.float32))
        s_all.index_add_(0, g, c)
        yy = np.asarray(y[s : s + chunk]) > 0
        if yy.any():
            s_clk.index_add_(0, g[torch.from_numpy(yy)], c[torch.from_numpy(yy)])
    return {
        'n': np.bincount(group, minlength=n_groups).astype(np.int64),
        'k': np.bincount(group, (np.asarray(y) > 0).astype(np.float64), minlength=n_groups).round().astype(np.int64),
        'E': np.bincount(group, np.asarray(e, np.float64), minlength=n_groups),
        's_all': s_all.numpy(),
        's_clk': s_clk.numpy(),
    }


def features_a(n, k, E, s_all, s_clk, c_q, kappa: float = 3.0, alpha: float = 1.0) -> dict[str, np.ndarray]:
    n = np.asarray(n, np.float64)
    k = np.asarray(k, np.float64)
    c_q = np.asarray(c_q, np.float32)
    has = n > 0
    mu_all = s_all / np.maximum(n, 1)[:, None]
    mu_clk = s_clk / np.maximum(k, 1)[:, None]
    na = np.linalg.norm(mu_all, axis=1)
    fit = np.where(has & (na > 1e-9), (c_q * mu_all).sum(1) / np.maximum(na, 1e-9), 0.0)
    ctx = np.where(k > 0, (c_q * (mu_clk - mu_all)).sum(1) * k / (k + kappa), 0.0)
    return {
        'a_has': has.astype(np.float32),
        'a_pop': np.log1p(n).astype(np.float32),
        'a_coec': np.where(has, np.log((k + alpha) / (np.asarray(E, np.float64) + alpha)), 0.0).astype(np.float32),
        'a_fit': fit.astype(np.float32),
        'a_kpos': (k > 0).astype(np.float32),
        'a_ctx': ctx.astype(np.float32),
    }


def next_feed(user: np.ndarray, ts: np.ndarray) -> np.ndarray:
    user = np.asarray(user, np.int64)
    ts = np.asarray(ts, np.int64)
    o = np.lexsort((np.arange(len(user)), ts, user))
    u, t = user[o], ts[o]
    out = np.full(len(user), -1, np.int64)
    new_grp = np.r_[True, (u[1:] != u[:-1]) | (t[1:] != t[:-1])]
    starts = np.flatnonzero(new_grp)
    gid = np.cumsum(new_grp) - 1
    nxt_start = np.r_[starts[1:], len(o)]
    cand = nxt_start[gid]
    ok = (cand < len(o)) & (u != 0)
    ok[ok] &= u[cand[ok]] == u[ok]
    out[o[ok]] = o[cand[ok]]
    return out


def weighted_centroids(nb: np.ndarray, w: np.ndarray, vec: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    out = np.zeros((nb.shape[0], vec.shape[1]), np.float32)
    for j in range(nb.shape[1]):
        ok = nb[:, j] >= 0
        if valid is not None:
            ok[ok] &= valid[nb[ok, j]]
        out[ok] += w[ok, j, None] * np.asarray(vec[nb[ok, j]], np.float32)
    return out


def row_cos(emb_rows: np.ndarray, cent: np.ndarray) -> np.ndarray:
    nrm = np.linalg.norm(cent, axis=1)
    return np.where(nrm > 1e-9, (emb_rows * cent).sum(1) / np.maximum(nrm, 1e-9), 0.0).astype(np.float32)


def max_cos(
    cand: torch.Tensor, cand_q: np.ndarray, pool: torch.Tensor, pool_q: np.ndarray, n_q: int, chunk: int = 32
) -> np.ndarray:
    out = np.zeros(len(cand_q), np.float32)
    cs = np.searchsorted(cand_q, np.arange(n_q + 1))
    ps = np.searchsorted(pool_q, np.arange(n_q + 1))
    for s in range(0, n_q, chunk):
        e = min(n_q, s + chunk)
        if ps[e] == ps[s] or cs[e] == cs[s]:
            continue
        C = cand[cs[s] : cs[e]]
        P = pool[ps[s] : ps[e]]
        sim = C @ P.T
        same = torch.from_numpy(cand_q[cs[s] : cs[e]])[:, None] == torch.from_numpy(pool_q[ps[s] : ps[e]])[None, :]
        sim = torch.where(same, sim, torch.full_like(sim, -2.0))
        m = sim.max(1).values.numpy()
        out[cs[s] : cs[e]] = np.where(m > -1.5, m, 0.0)
    return out


def subtract_pairs(
    item_stats: dict, row_item: np.ndarray, pair_stats: dict | None, row_pair: np.ndarray | None
) -> dict:
    ri = np.asarray(row_item, np.int64)
    has = ri >= 0
    out = {}
    for c in ('n', 'k', 'E', 's_all', 's_clk'):
        a = item_stats[c]
        v = np.zeros((len(ri),) + a.shape[1:], a.dtype)
        v[has] = a[ri[has]]
        if pair_stats is not None and row_pair is not None:
            rp = np.asarray(row_pair, np.int64)
            hp = rp >= 0
            if np.any(hp & ~has):
                raise ValueError('a row has own-person impressions of an item without item statistics')
            v[hp] = v[hp] - pair_stats[c][rp[hp]]
        out[c] = v
    if np.any(out['n'] < 0) or np.any(out['k'] < 0) or np.any(out['k'] > out['n']):
        raise ValueError('negative counts after subtracting own-person impressions')
    return out


def new_events_frame(prev, excl, nxt, cap: int = 32):
    import polars as pl

    blocked = pl.concat([prev.select('r', 'item'), excl.select('r', 'item')]).unique()
    out = (
        nxt.join(blocked, on=['r', 'item'], how='anti')
        .sort('r', 'pos')
        .unique(subset=['r', 'item'], keep='first', maintain_order=True)
        .with_columns(pl.int_range(pl.len()).over('r').alias('k'))
        .filter(pl.col('k') < cap)
    )
    return out.select('r', 'item', 'emb')


def match_rows(
    row_q: np.ndarray, row_item: np.ndarray, pair_q: np.ndarray, pair_item: np.ndarray, pair_w: np.ndarray
) -> np.ndarray:
    import polars as pl

    if len(pair_q) == 0:
        return np.zeros(len(row_q), np.float32)
    agg = (
        pl.DataFrame(
            {
                'q': np.asarray(pair_q, np.int64),
                'i': np.asarray(pair_item, np.int64),
                'w': np.asarray(pair_w, np.float64),
            }
        )
        .group_by('q', 'i')
        .agg(pl.col('w').sum())
    )
    j = (
        pl.DataFrame({'q': np.asarray(row_q, np.int64), 'i': np.asarray(row_item, np.int64)})
        .with_row_index('r')
        .join(agg, on=['q', 'i'], how='left')
        .sort('r')
    )
    assert j.height == len(row_q)
    return j['w'].fill_null(0.0).to_numpy().astype(np.float32)


def new_events(prev_hist: list, next_hist: list, exclude: list, head: int = 64, cap: int = 32) -> list:
    seen = set(prev_hist) | set(exclude)
    out = []
    for it in next_hist[:head]:
        if it not in seen:
            out.append(it)
            seen.add(it)
            if len(out) == cap:
                break
    return out


def log_time(t0: float, msg: str) -> None:
    print(f'[{time.time() - t0:7.0f}s] {msg}', flush=True)


__all__ = [
    'SHIFT',
    'PAYLOAD_MASK',
    'pack_keys',
    'normalise',
    'stream_rows',
    'group_sums',
    'pca_basis',
    'project',
    'knn_other',
    'position_curve',
    'context_sums',
    'features_a',
    'subtract_pairs',
    'next_feed',
    'weighted_centroids',
    'row_cos',
    'max_cos',
    'new_events_frame',
    'match_rows',
    'new_events',
    'log_time',
]
