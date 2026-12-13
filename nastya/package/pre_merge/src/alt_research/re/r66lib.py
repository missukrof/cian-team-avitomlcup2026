from __future__ import annotations

import os
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

A = os.environ.get('WORK_ROOT', '.')
STORE = A + '/store'
DATA = os.environ.get('AVITO_RAW', 'data/competition')
WORK = A + '/work/r66'
DAY0, LAST = 20702, 20715
CUT = {'fresh': 20716, 'pub': 20712, 'priv': 20709}
TAGS = [f'train_{t}_{t + 32}' for t in range(0, 512, 32)]
PUB_TS = 1790497920
T0 = time.time()


def say(*a, fh=None):
    line = f'[{time.time() - T0:7.0f}s] ' + ' '.join(str(x) for x in a)
    print(line, flush=True)
    if fh is not None:
        with open(fh, 'a') as f:
            f.write(line + '\n')


def msk_day(ts):
    return (np.asarray(ts, np.int64) + 10800) // 86400


def table(part):
    d = Path(DATA) / part / 'item_embeddings'
    shape = tuple(json.loads((d / 'data.meta').read_text())['shape'])
    return np.memmap(d / 'data.memmap', dtype=np.int8, mode='r', shape=shape)


def unit(x):
    x = np.asarray(x, np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)


def gather_unit(mm, idx):
    idx = np.asarray(idx, np.int64)
    out = np.zeros((len(idx), mm.shape[1]), np.float32)
    ok = idx >= 0
    if ok.any():
        u, inv = np.unique(idx[ok], return_inverse=True)
        out[ok] = unit(mm[u])[inv]
    return out


def load_store(tag, hist=False, hitem=False):
    s = Path(STORE) / tag
    out = {}
    with np.load(s / 'feeds.npz') as f:
        for k in ('feed_id', 'user_id', 'ts'):
            out[k] = f[k].astype(np.int64)
        out['c_off'] = f['c_off'].astype(np.int64)
        out['h_off_'] = f['h_off'].astype(np.int64)
        out['uemb'] = f['uemb']
    out['day'] = msk_day(out['ts'])
    out['M'] = np.diff(out['c_off'])
    with np.load(s / 'cand.npz') as c:
        out['item'] = c['item'].astype(np.int64)
        out['eidx'] = c['eidx'].astype(np.int64)
        out['cat'] = c['cat'].astype(np.int64)
        out['f'] = c['f'].astype(np.float64)
        out['tgt'] = c['tgt'].astype(np.int64)
        out['pos'] = c['pos'].astype(np.int64)
    out['code'] = np.repeat(np.arange(len(out['feed_id'])), out['M'])
    if hist or hitem:
        out['H'] = np.diff(out['h_off_'])
        out['h_code'] = np.repeat(np.arange(len(out['feed_id'])), out['H'])
    if hist:
        with np.load(s / 'hist.npz') as h:
            out['h_eidx'] = h['eidx'].astype(np.int64)
            out['h_typ'] = h['typ'].astype(np.int64)
    if hitem:
        out['h_item'] = np.load(s / 'hitem.npy').astype(np.int64)
        assert len(out['h_item']) == out['h_off_'][-1], tag
    return out


def isin_sorted(x, sorted_u):
    """membership of x in a sorted unique array (fast np.isin)"""
    i = np.searchsorted(sorted_u, x)
    i = np.minimum(i, len(sorted_u) - 1)
    return sorted_u[i] == x


def item_day_counts(needed: np.ndarray, cache: str) -> pl.DataFrame:
    p = Path(cache)
    if p.exists():
        return pl.read_parquet(p)
    parts = []
    for tag in TAGS:
        s = load_store(tag)
        m = isin_sorted(s['item'], needed)
        d = pl.DataFrame(
            {'it': s['item'][m], 'day': s['day'][s['code'][m]].astype(np.int16), 'tgt': s['tgt'][m].astype(np.int8)}
        )
        parts.append(
            d.group_by('it', 'day').agg(
                pl.len().cast(pl.Int32).alias('n'), pl.col('tgt').cast(pl.Int32).sum().alias('clk')
            )
        )
    out = pl.concat(parts).group_by('it', 'day').agg(pl.col('n').sum(), pl.col('clk').sum()).sort('it', 'day')
    p.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(p)
    return out


def counts_before(cnt: pl.DataFrame, items: np.ndarray, cut_day: np.ndarray):
    """impressions and clicks of each item in train days < cut_day (per row) -> (n, clk) float arrays"""
    cs = cnt.sort('it', 'day')
    it_u, first = np.unique(cs['it'].to_numpy(), return_index=True)
    day = cs['day'].to_numpy().astype(np.int64)
    cn = np.r_[0, np.cumsum(cs['n'].to_numpy().astype(np.int64))]
    cc = np.r_[0, np.cumsum(cs['clk'].to_numpy().astype(np.int64))]
    last = np.r_[first[1:], len(day)]
    j = np.searchsorted(it_u, items)
    j = np.minimum(j, len(it_u) - 1)
    has = it_u[j] == items
    lo, hi = first[j], last[j]

    key = np.repeat(np.arange(len(it_u)), last - first) * 64 + (day - DAY0)
    q = j * 64 + (np.asarray(cut_day, np.int64) - DAY0)
    k = np.searchsorted(key, q)
    k = np.clip(k, lo, hi)
    n = np.where(has, cn[k] - cn[lo], 0).astype(np.float64)
    c = np.where(has, cc[k] - cc[lo], 0).astype(np.float64)
    return n, c


def hist_first_day(needed: np.ndarray, cache: str) -> pl.DataFrame:
    """first train day on which each item of `needed` appears in some history -> it, d0 (cached)"""
    p = Path(cache)
    if p.exists():
        return pl.read_parquet(p)
    parts = []
    for tag in TAGS:
        s = load_store(tag, hitem=True)
        m = isin_sorted(s['h_item'], needed)
        d = pl.DataFrame({'it': s['h_item'][m], 'day': s['day'][s['h_code'][m]].astype(np.int16)})
        parts.append(d.group_by('it').agg(pl.col('day').min().alias('d0')))
    out = pl.concat(parts).group_by('it').agg(pl.col('d0').min()).sort('it')
    out.write_parquet(p)
    return out


def ranks_in_feed(code, x, n):
    """centred within-feed rank of x in [-0.5, 0.5] (ties averaged); rows grouped by code (contiguous)"""
    o = np.lexsort((x, code))
    cnt = np.bincount(code, minlength=n)
    start = np.r_[0, np.cumsum(cnt)[:-1]]
    r = np.empty(len(x))
    r[o] = np.arange(len(x)) - start[code[o]]

    df = pl.DataFrame({'c': code, 'x': x, 'r': r})
    r = df.with_columns(pl.col('r').mean().over('c', 'x'))['r'].to_numpy()
    return np.where(cnt[code] > 1, r / np.maximum(cnt[code] - 1, 1) - 0.5, 0.0)


class Judge:
    def __init__(self, log):
        import sys

        sys.path.insert(0, 're')
        import stackjudge as sj
        import wrake_alt, fastndcg

        self.sj, self.log = sj, log
        self.kish = wrake_alt.install(sj)
        self.fn = fastndcg.use(sj)
        j10 = sj.member(sj.H + 'e10_results/x/e5j_e10_s80_{}.parquet')
        e11j = sj.member(sj.H + 'e11_results/x/e5j_e11_s82_{}.parquet')
        LONG = (sj.Mf[sj.code] > 120).astype(float)
        self.REST = {rg: sj.B[rg] + 0.05 * j10[rg] + 0.2 * LONG * e11j[rg] for rg in sj.RG}
        self.S10 = {rg: self.REST[rg] + 0.3 * sj.LAY for rg in sj.RG}
        self.Z10 = {rg: sj.zf(self.S10[rg]) for rg in sj.RG}
        self.N10 = {rg: self.fn(self.S10[rg]) for rg in sj.RG}
        self.members = {'e10j': j10, 'e11j': e11j}
        self.SIDES = [h for hh in sj.halves for h in (hh, ~hh)]
        self.keys = sj.K
        self.log(
            f'judge: alt10 val fresh {self.wm(self.N10["fresh"], "fresh"):.5f} pub {self.wm(self.N10["pub"], "pub"):.5f} '
            f'priv {self.wm(self.N10["priv"], "priv"):.5f}; Kish {self.kish}'
        )

    def wm(self, x, rg, m=None):
        return self.sj.wm(x, rg, m)

    def align(self, feed_id, item_id, values: dict) -> dict:
        """values given on rows (feed_id, item_id) -> arrays in judge order (missing -> nan)"""
        d = pl.DataFrame(
            {
                'feed_id': np.asarray(feed_id, np.int64),
                'item_id': np.asarray(item_id, np.int64),
                **{k: np.asarray(v, np.float64) for k, v in values.items()},
            }
        )
        assert d.select(pl.struct('feed_id', 'item_id').n_unique()).item() == d.height, 'duplicate (feed, item) keys'
        j = self.keys.join(d, on=['feed_id', 'item_id'], how='left').sort('_r')
        return {k: j[k].to_numpy() for k in values}

    def line(self, name, d):
        sj = self.sj
        return f'  {name:28s} ' + ' | '.join(
            f'{rg} {sj.wm(d[rg], rg):+.5f}±{sj.wse(d[rg], rg):.5f} (A {sj.wm(d[rg], rg, sj.dayA):+.5f} / B {sj.wm(d[rg], rg, ~sj.dayA):+.5f}; '
            f'{sum(sj.wm(d[rg], rg, h) > 0 for h in self.SIDES)}/6)'
            for rg in sj.RG
        )

    def honest(self, opts: dict, keys=None):
        sj = self.sj
        keys = list(opts) if keys is None else keys
        reads = {rg: [] for rg in sj.RG}
        picks = []
        for i, sd in enumerate(self.SIDES):
            k = max(
                keys, key=lambda o: 0.3 * sj.wm(opts[o]['pub'], 'pub', sd) + 0.7 * sj.wm(opts[o]['priv'], 'priv', sd)
            )
            picks.append(k)
            for rg in sj.RG:
                reads[rg].append(sj.wm(opts[k][rg], rg, self.SIDES[i ^ 1]))
        res = {rg: (float(np.mean(reads[rg])), int(sum(r > 0 for r in reads[rg]))) for rg in sj.RG}
        ok = all(res[rg][0] > 0.0002 and res[rg][1] >= 4 for rg in ('pub', 'priv'))
        return res, picks, ok

    def run(self, family: str, scores: dict, out_json=None):
        sj = self.sj
        opts = {'nothing': {rg: np.zeros(sj.n) for rg in sj.RG}}
        for k, s in scores.items():
            opts[k] = {rg: self.fn(s[rg]) - self.N10[rg] for rg in sj.RG}
            self.log(self.line(k, opts[k]))
        res, picks, ok = self.honest(opts)
        self.log(
            f'HONEST {family}: '
            + ' | '.join(f'{rg} {res[rg][0]:+.5f} ({res[rg][1]}/6)' for rg in sj.RG)
            + f' | picks {picks}'
        )
        self.log(f'RULE {family}: {"PASS" if ok else "not passed"}')
        if out_json:
            Path(out_json).write_text(
                json.dumps(
                    {
                        'family': family,
                        'honest': res,
                        'picks': picks,
                        'pass': ok,
                        'fixed': {k: {rg: sj.wm(v[rg], rg) for rg in sj.RG} for k, v in opts.items()},
                    },
                    indent=1,
                )
            )
        return res, ok
