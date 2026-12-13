import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
IFACE = ROOT / 'interface'
REGIMES = {'fresh': 'val', 'pub': 'val_k4', 'priv': 'val_k7'}
KEY = ['feed_id', 'item_id']


def load_val():
    v = (
        pl.scan_parquet(str(DATA / 'val/impressions/*.parquet'))
        .select(
            'feed_id',
            'user_id',
            'timestamp',
            'item_id',
            'target',
            pl.col('history__item_id').list.len().alias('H'),
            pl.col('item_id').list.len().alias('M'),
        )
        .collect()
    )
    f = (
        v.select('feed_id', 'user_id', 'timestamp', 'H', 'M')
        .sort('timestamp', 'feed_id')
        .with_columns(
            ((pl.col('user_id') == 0) | (pl.col('feed_id') == pl.col('feed_id').last().over('user_id'))).alias('keep'),
            ((pl.col('timestamp') + 3 * 3600) // 86400).alias('day'),
            pl.when(pl.col('user_id') == 0).then(-pl.col('feed_id')).otherwise(pl.col('user_id')).alias('ukey'),
        )
    )
    e = v.select('feed_id', 'item_id', 'target').explode('item_id', 'target')
    e = e.with_columns(
        pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), pl.col('target').cast(pl.Float64)
    )
    return e.sort('feed_id'), f.with_columns(pl.col('feed_id').cast(pl.Int64)).sort('feed_id')


def per_feed_ndcg(code, target, score, seed=0):
    n = code.max() + 1
    rng = np.random.default_rng(seed)
    start = np.r_[0, np.cumsum(np.bincount(code, minlength=n))[:-1]]
    o = np.lexsort((rng.random(len(code)), -score, code))
    r = np.arange(len(code)) - start[code[o]]
    dcg = np.bincount(code[o], target[o] / np.log2(r + 2), minlength=n)
    o2 = np.lexsort((-target, code))
    r2 = np.arange(len(code)) - start[code[o2]]
    idcg = np.bincount(code[o2], target[o2] / np.log2(r2 + 2), minlength=n)
    return np.where(idcg > 0, dcg / np.where(idcg > 0, idcg, 1), 1.0)


def zfeed(code, s):
    n = code.max() + 1
    cnt = np.bincount(code, minlength=n)
    mu = np.bincount(code, s, minlength=n) / cnt
    sd = np.sqrt(np.maximum(np.bincount(code, (s - mu[code]) ** 2, minlength=n) / cnt, 0))
    return (s - mu[code]) / np.where(sd[code] > 0, sd[code], 1.0)


def feed_spearman(code, a, b):
    """mean over feeds of the rank correlation of two scores"""
    df = pl.DataFrame({'c': code, 'a': a, 'b': b}).with_columns(
        pl.col('a').rank().over('c'), pl.col('b').rank().over('c')
    )
    return float(df.group_by('c').agg(pl.corr('a', 'b')).drop_nulls()['a'].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('prefix')
    ap.add_argument('--base', default=str(IFACE / 'base96'))
    ap.add_argument('--grid', default='0.05,0.1,0.2,0.3,0.5')
    a = ap.parse_args()
    grid = [float(x) for x in a.grid.split(',')]
    e, f = load_val()
    code = e['feed_id'].to_numpy()
    fid = f['feed_id'].to_numpy()
    code = np.searchsorted(fid, code)
    t = e['target'].to_numpy()
    keep = f['keep'].to_numpy()
    days = sorted(f['day'].unique().to_list())
    dayA = f['day'].to_numpy() == days[0]
    seg = {
        'M<=40': f['M'].to_numpy() <= 40,
        'M41-120': (f['M'].to_numpy() > 40) & (f['M'].to_numpy() <= 120),
        'M>120': f['M'].to_numpy() > 120,
        'H=0': f['H'].to_numpy() == 0,
        'H1-20': (f['H'].to_numpy() > 0) & (f['H'].to_numpy() <= 20),
        'H>20': f['H'].to_numpy() > 20,
    }
    ukeys = f['ukey'].to_numpy()
    halves = []
    for s in range(3):
        uu = np.unique(ukeys)
        side = dict(zip(uu, np.random.default_rng(100 + s).random(len(uu)) < 0.5))
        halves.append(np.array([side[u] for u in ukeys]))
    out = {}
    for rg, suf in REGIMES.items():

        def get(prefix, col):
            d = pl.read_parquet(f'{prefix}_{suf}.parquet').select(
                pl.col('feed_id').cast(pl.Int64),
                pl.col('item_id').cast(pl.Int64),
                pl.col('score').cast(pl.Float64).alias(col),
            )
            j = e.select(KEY).with_row_count('_r').join(d, on=KEY, how='left').sort('_r')
            assert j.height == e.height and j[col].null_count() == 0, f'{prefix}_{suf}: missing rows'
            x = j[col].to_numpy()
            assert np.isfinite(x).all(), f'{prefix}_{suf}: non-finite scores'
            return x

        b, m = get(a.base, 'b'), get(a.prefix, 'm')
        nb, nm = per_feed_ndcg(code, t, b), per_feed_ndcg(code, t, m)
        zb, zm = zfeed(code, b), zfeed(code, m)
        gains = {w: per_feed_ndcg(code, t, zb + w * zm) - nb for w in grid}
        mean = lambda g, msk: float(g[keep & msk].mean())
        full = np.ones_like(keep)
        reads = []
        for h in halves:
            for side in (h, ~h):
                w = max(grid, key=lambda w_: mean(gains[w_], side))
                reads.append(mean(gains[w], ~side))
        r = {
            'base': mean(nb, full),
            'member': mean(nm, full),
            'spearman_vs_base': feed_spearman(code, b, m),
            'gain': {
                w: {
                    'all': mean(g, full),
                    'A': mean(g, dayA),
                    'B': mean(g, ~dayA),
                    'se': float(g[keep].std() / np.sqrt(keep.sum())),
                }
                for w, g in gains.items()
            },
            'honest': {'mean': float(np.mean(reads)), 'pos': int(sum(x > 0 for x in reads)), 'reads': reads},
        }
        wbest = max(grid, key=lambda w_: r['gain'][w_]['all'])
        r['segments_at_best_w'] = {
            k: {'share': float(v[keep].mean()), 'gain': mean(gains[wbest], v)} for k, v in seg.items()
        }
        out[rg] = r
        print(
            f'== {rg} ({suf}): base {r["base"]:.5f} | member alone {r["member"]:.5f} | feed rank corr with base {r["spearman_vs_base"]:.3f}'
        )
        for w in grid:
            gg = r['gain'][w]
            print(f'   w {w:<5} gain {gg["all"]:+.5f} (A {gg["A"]:+.5f} / B {gg["B"]:+.5f}; se {gg["se"]:.5f})')
        print(
            f'   HONEST (w picked on one user half, read on the other): {r["honest"]["mean"]:+.5f} ({r["honest"]["pos"]}/6 > 0)'
        )
        print(
            '   segments at w=%s: ' % wbest
            + ' | '.join(f'{k} {v["gain"]:+.5f} ({v["share"]:.0%})' for k, v in r['segments_at_best_w'].items())
        )
    tp = Path(f'{a.prefix}_test.parquet')
    if tp.exists():
        sub = pl.read_parquet(DATA / 'sample_submission.parquet').select(
            pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64)
        )
        d = pl.read_parquet(tp).select(pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), 'score')
        j = sub.join(d, on=KEY, how='left')
        ok = (
            j.height == sub.height == d.height
            and j['score'].null_count() == 0
            and bool(np.isfinite(j['score'].to_numpy()).all())
        )
        print(f'test file: {"OK" if ok else "BROKEN"} ({d.height} rows vs {sub.height} expected)')
        out['test_ok'] = ok
    else:
        print('test file: MISSING')
    Path(f'{a.prefix}_complement.json').write_text(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    main()
