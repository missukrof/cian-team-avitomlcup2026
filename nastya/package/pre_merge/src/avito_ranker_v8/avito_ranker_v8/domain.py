from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.nn import functional as F

from avito_ranker_v2 import common as C


MASS_Q = (56.0, 64.0, 62.0, 64.0, 62.0)
MASS_ZERO = (1, 4)
N_MASS = 2 * len(MASS_Q) + len(MASS_ZERO)
FLOOR_TOL, CEIL_TOL = 1e-4, 3e-4
X_SRC = 31
LEN_BANDS = (10, 20, 40, 80, 120, 160)


def mass_flags(xc: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """xc [B, M, >= 5] (raw f1-f5 first) -> [B, M, N_MASS] float32: per feature «at the floor», «at the ceiling», then «exact 0»
    of f2 and f5; 0 on padding"""
    f = xc[..., :5].float()
    q = f.new_tensor(MASS_Q)
    floor = ((f - 1 / q).abs() < FLOOR_TOL).float()
    ceil = (f > 1 - 1 / q - CEIL_TOL).float()
    zero = (f[..., list(MASS_ZERO)].abs() < 1e-6).float()
    return torch.cat([floor, ceil, zero], dim=-1) * valid.unsqueeze(-1).float()


class DataCond(nn.Module):
    """The zero-initialised data inputs of one contour (E4 / JX): at the start the contour is the function of the arm without them.
    domain  dom [B] in [0, 1] = P(the feed is test-domain); + dom * v_u on the user token, + dom * v_c on every candidate's
            feature token (which also enters the scoring head);
    mass    the mass-point flags of f1-f5 through a zero linear map into the feature token;
    xcand   K extra per-candidate columns (b["xk"]) through a small MLP with a zero output layer (own RNG stream);
    xhist   recovered history events: their own recency table (index lmax + j) and a «recovered» vector, both zero at the start."""

    def __init__(self, d: int, *, domain: bool = False, mass: bool = False, xcand: int = 0, xhist: int = 0):
        super().__init__()
        self.dom_u = nn.Parameter(torch.zeros(d)) if domain else None
        self.dom_c = nn.Parameter(torch.zeros(d)) if domain else None

        self.mass = nn.Parameter(torch.zeros(d, N_MASS)) if mass else None
        self.xcand = None
        if xcand:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(32452843 + int(xcand))
                self.xcand = nn.Sequential(nn.Linear(int(xcand), 64), nn.GELU(), nn.Linear(64, d))
            nn.init.zeros_(self.xcand[2].weight)
            nn.init.zeros_(self.xcand[2].bias)
        self.x_rec = self.x_tok = None
        if xhist:
            self.x_rec = nn.Parameter(torch.zeros(int(xhist), d))
            self.x_tok = nn.Parameter(torch.zeros(d))

    @staticmethod
    def _dom(b: dict) -> torch.Tensor:
        if 'dom' not in b:
            raise ValueError('a model with the domain input needs batches from a store opened with domain=')
        return b['dom'].float().clamp(0, 1)

    def cand_add(self, b: dict):
        """[B, M, d] added to the candidates' feature token (None if nothing is on)"""
        valid, out = b['c_valid'], None
        if self.mass is not None:
            out = F.linear(mass_flags(b['xc'], valid), self.mass)
        if self.dom_c is not None:
            term = self._dom(b)[:, None, None] * self.dom_c
            out = term if out is None else out + term
        if self.xcand is not None:
            if 'xk' not in b:
                raise ValueError('a model with extra candidate columns needs batches from a store opened with xcand=')
            term = self.xcand(b['xk'].float())
            out = term if out is None else out + term
        if out is not None and out.dim() == 3 and out.shape[1] == 1:
            out = out.expand(-1, valid.shape[1], -1)
        return out

    def user_add(self, b: dict):
        """[B, d] added to the user token (None without the domain input)"""
        return self._dom(b)[:, None] * self.dom_u if self.dom_u is not None else None

    def positions(self, b: dict, rec: torch.Tensor):
        """recency vectors of the history slots [B, L, d] when the batch carries recovered events, else None (the caller's table)"""
        if self.x_rec is None or 'h_pos' not in b:
            return None
        table = torch.cat([rec, self.x_rec.to(rec.dtype)], dim=0)
        return table[b['h_pos']] + b['h_x'].unsqueeze(-1).to(table.dtype) * self.x_tok


def cond_kwargs(cfg: dict, content: bool = False) -> dict:
    """DataCond switches of a contour's cfg (the content contour never reads the extra candidate columns)"""
    return {
        'domain': bool(cfg.get('domain')),
        'mass': bool(cfg.get('mass_flags')),
        'xcand': 0 if content else int(cfg.get('xcand') or 0),
        'xhist': int(cfg.get('xhist') or 0),
    }


def plan_view(st):
    """what the batch planner reads of a store (n, L, M); with recovered events the history length is the extended one, so the
    token budget of a batch counts them. Without them: the store itself (the old plan, bit for bit)."""
    extra = getattr(st, 'X', None)
    if extra is None:
        return st
    return SimpleNamespace(n=st.n, L=st.L + extra, M=st.M)


def load_hold(path, name: str, st) -> np.ndarray:
    """hold_<name>.npy of a train store: True = the feed is never trained on"""
    hold = np.load(path / f'hold_{name}.npy')
    if hold.dtype != np.bool_ or hold.shape != (st.n,):
        raise ValueError(f'{path}: hold_{name} must hold one boolean per feed')
    return hold


def cool_plan(
    plan: list,
    stores: list,
    holds,
    share: float,
    dose: float,
    dom_min: float,
    budget: int,
    max_b: int,
    seed: int,
    planner,
) -> tuple[int, list, int]:
    """Cool-down of the batch plan [(store, feeds, epoch)]: the last `share` of the steps; each of them is replaced with
    probability `dose` by a batch of test-domain feeds only (dom >= dom_min, never a hold-out feed), planned under the same token
    budget. Own RNG stream: the rest of the plan and the number of steps do not change. -> (first cool-down step, 1-based; the
    plan; replaced batches)"""
    total = len(plan)
    first = total - int(round(total * share)) + 1
    if dose <= 0 or first > total:
        return first, plan, 0
    rng = np.random.default_rng([int(seed), 7907])
    queue = []
    for i, st in enumerate(stores):
        dom = getattr(st, 'dom', None)
        if dom is None:
            raise ValueError('the cool-down dose needs train stores opened with domain=')
        keep = dom >= dom_min
        if holds is not None:
            keep &= ~holds[i]
        pool = np.flatnonzero(keep)
        if len(pool):
            queue += [(i, bb) for bb in planner(plan_view(st), budget, rng, feeds=pool, max_b=max_b)]
    if not queue:
        raise ValueError(f'no train feed with dom >= {dom_min}: the cool-down dose has nothing to draw')
    queue = [queue[k] for k in rng.permutation(len(queue))]
    out, n, epoch = list(plan), 0, plan[-1][2]
    for s in range(first - 1, total):
        if rng.random() < dose:
            i, bb = queue[n % len(queue)]
            out[s] = (i, bb, epoch)
            n += 1
    return first, out, n


def band_weights(m: np.ndarray, ref_m: np.ndarray) -> np.ndarray:
    """per-feed weights that give the feeds `m` (lengths) the length-band shares of the reference lengths `ref_m`; mean 1"""
    edges = np.asarray(LEN_BANDS)
    band, ref = np.digitize(m, edges, right=True), np.digitize(ref_m, edges, right=True)
    own = np.bincount(band, minlength=len(edges) + 1) / max(len(m), 1)
    want = np.bincount(ref, minlength=len(edges) + 1) / max(len(ref_m), 1)
    w = (want / np.maximum(own, 1e-12))[band]
    return w / w.mean() if w.sum() > 0 else np.ones(len(m))


def hold_metrics(frames: list, ref_m=None) -> dict:
    """NDCG (official form: FP32 scores, full depth, pessimistic ties) of hold-out score frames (feed_id, score, target) over the
    feeds with a click: plain mean and the mean re-weighted to the reference feed-length composition (the test's)"""
    if not frames:
        return {'hold': None, 'hold_feeds': 0}
    df = pl.concat(frames) if len(frames) > 1 else frames[0]
    feed = df['feed_id'].to_numpy().astype(np.int64)
    order = np.argsort(feed, kind='stable')
    feed, score, tgt = feed[order], df['score'].to_numpy()[order], df['target'].to_numpy()[order]
    ndcg = C.ndcg_per_feed(feed, score, tgt, pessimistic=True, full_depth=True)
    starts = np.r_[0, np.flatnonzero(np.diff(feed)) + 1]
    m = np.diff(np.r_[starts, len(feed)])
    use = np.add.reduceat(tgt.astype(np.int64), starts) > 0
    if not use.any():
        return {'hold': None, 'hold_feeds': 0}
    out = {'hold': round(float(ndcg[use].mean()), 5), 'hold_feeds': int(use.sum())}
    if ref_m is not None and len(ref_m):
        out['hold_w'] = round(float(np.average(ndcg[use], weights=band_weights(m[use], np.asarray(ref_m)))), 5)
    return out


def reference_lengths():
    """feed lengths of the test store (val if there is no test store): the composition the hold-out reading is re-weighted to"""
    for split in ('test', 'val'):
        p = C.STORE / split / 'feeds.npz'
        if p.exists():
            with np.load(p) as f:
                return np.diff(f['c_off'])
    return None


def column_for(feed_ids: np.ndarray, table: pl.DataFrame, col: str) -> tuple[np.ndarray, int]:
    """table[col] per feed id in the given order (NaN where the feed is absent) -> (float32 values, number missing)"""
    q = pl.DataFrame({'feed_id': np.asarray(feed_ids).astype(np.int64), '_i': np.arange(len(feed_ids))})
    j = q.join(
        table.select(pl.col('feed_id').cast(pl.Int64), pl.col(col).cast(pl.Float32).alias('v')),
        on='feed_id',
        how='left',
    ).sort('_i')
    v = j['v'].to_numpy().astype(np.float32)
    return v, int(np.isnan(v).sum())


def feed_hash(feed_ids: np.ndarray, seed: int) -> np.ndarray:
    """deterministic pseudo-random key of a feed (the hold-out is the eligible feeds with the smallest keys)"""
    h = (np.asarray(feed_ids).astype(np.uint64) + np.uint64(seed) * np.uint64(0x9E3779B97F4A7C15)) * np.uint64(
        0xBF58476D1CE4E5B9
    )
    h ^= h >> np.uint64(31)
    return (h * np.uint64(0x94D049BB133111EB)) >> np.uint64(11)


def build(
    name: str,
    table: pl.DataFrame,
    col: str,
    stores: list,
    *,
    order_col=None,
    order_name=None,
    holdout: int = 0,
    hold_min: float = 0.9,
    hold_name=None,
    hold_min_m: int = 5,
    seed: int = 0,
    max_missing: float = 0.001,
    log=print,
) -> dict:
    """dom_<name>.npy (+ order_w_<order_name>.npy = 1 - table[order_col], + hold_<hold_name>.npy) in every train store"""
    if table['feed_id'].n_unique() != table.height:
        raise ValueError('duplicate feed ids in the table')
    per, cand = {}, []
    for s in stores:
        with np.load(C.STORE / s / 'feeds.npz') as fe, np.load(C.STORE / s / 'cand.npz') as c:
            feed_id, c_off, tgt = fe['feed_id'], fe['c_off'], c['tgt']
        dom, missing = column_for(feed_id, table, col)
        if missing > max_missing * len(dom):
            raise ValueError(f'{s}: {missing} of {len(dom)} feeds are not in the table - wrong table?')
        dom = np.nan_to_num(dom, nan=0.0)
        if dom.min() < 0 or dom.max() > 1:
            raise ValueError(f'{col} must lie in [0, 1]')
        np.save(C.STORE / s / f'dom_{name}.npy', dom)
        info = {
            'feeds': len(dom),
            'missing': missing,
            'mean': round(float(dom.mean()), 5),
            'share_above_0.5': round(float((dom > 0.5).mean()), 5),
        }
        if order_col:
            p, miss_p = column_for(feed_id, table, order_col)
            w = (1 - np.nan_to_num(p, nan=0.0)).clip(0, 1).astype(np.float32)
            np.save(C.STORE / s / f'order_w_{order_name}.npy', w)
            info.update(order_missing=miss_p, mean_order_w=round(float(w.mean()), 5))
        if holdout:
            m = np.diff(c_off)
            npos = np.add.reduceat(tgt.astype(np.int64), c_off[:-1]) if len(tgt) else np.zeros(len(m), np.int64)
            ok = np.flatnonzero((dom >= hold_min) & (npos > 0) & (m >= hold_min_m))
            cand.append((s, ok, feed_hash(feed_id[ok], seed), m))
        per[s] = info
        log(f'{s}: dom_{name}.npy {info}')
    meta = {'name': name, 'column': col, 'stores': per}
    if holdout:
        keys = np.concatenate([k for _, _, k, _ in cand]) if cand else np.zeros(0, np.uint64)
        if len(keys) < holdout:
            raise ValueError(
                f'only {len(keys)} eligible feeds (dom >= {hold_min}, a click, M >= {hold_min_m}) for a hold-out of {holdout}'
            )
        cut = np.partition(keys, holdout - 1)[holdout - 1]
        lengths = []
        for s, ok, k, m in cand:
            hold = np.zeros(len(m), np.bool_)
            hold[ok[k <= cut]] = True
            np.save(C.STORE / s / f'hold_{hold_name}.npy', hold)
            lengths.append(m[hold])
        lengths = np.concatenate(lengths)
        ref = reference_lengths()
        edges = np.asarray(LEN_BANDS)
        share = lambda x: (
            (np.bincount(np.digitize(x, edges, right=True), minlength=len(edges) + 1) / max(len(x), 1))
            .round(4)
            .tolist()
        )
        meta['holdout'] = {
            'name': hold_name,
            'feeds': int(len(lengths)),
            'eligible': int(len(keys)),
            'min_dom': hold_min,
            'seed': seed,
            'bands': list(LEN_BANDS),
            'band_share': share(lengths),
            'reference_band_share': share(ref) if ref is not None else None,
        }
        log(
            f'hold-out hold_{hold_name}.npy: {len(lengths)} of {len(keys)} eligible feeds; length bands {meta["holdout"]["band_share"]} '
            f'(reference {meta["holdout"]["reference_band_share"]})'
        )
    (C.STORE / f'domain_{name}.json').write_text(json.dumps(meta, indent=1))
    return meta


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('name')
    ap.add_argument('table')
    ap.add_argument('--col', default='pc', help='column with P(test domain) in [0, 1]')
    ap.add_argument('--order_col', default=None, help='column with P(random display order); order weight = 1 - it')
    ap.add_argument('--order_name', default='det1')
    ap.add_argument('--holdout', type=int, default=0, help='feeds of the hold-out (0 = none)')
    ap.add_argument('--hold_min', type=float, default=0.9)
    ap.add_argument('--hold_name', default='h30')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--train', action='append', default=None)
    ap.add_argument('--max_missing', type=float, default=0.001)
    a = ap.parse_args(argv)
    cols = ['feed_id', a.col] + ([a.order_col] if a.order_col and a.order_col != a.col else [])
    stores = a.train or [f'train_{i}_{i + 32}' for i in range(0, 512, 32)]
    build(
        a.name,
        pl.read_parquet(a.table, columns=cols),
        a.col,
        stores,
        order_col=a.order_col,
        order_name=a.order_name,
        holdout=a.holdout,
        hold_min=a.hold_min,
        hold_name=a.hold_name,
        seed=a.seed,
        max_missing=a.max_missing,
        log=lambda m: print(m, flush=True),
    )


if __name__ == '__main__':
    main()
