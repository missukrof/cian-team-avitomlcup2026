import glob, numpy as np, polars as pl

D = 'data'
v = pl.concat(
    [
        pl.read_parquet(f, columns=['feed_id', 'user_id', 'timestamp', 'item_id', 'target', 'f4', 'f5'])
        for f in sorted(glob.glob(D + '/val/impressions/*.parquet'))
    ]
).sort('feed_id')
f = (
    v.select('feed_id', 'user_id', 'timestamp')
    .sort('timestamp', 'feed_id')
    .with_columns(
        ((pl.col('user_id') == 0) | (pl.col('feed_id') == pl.col('feed_id').last().over('user_id'))).alias('keep')
    )
    .sort('feed_id')
)
e = v.explode('item_id', 'target', 'f4', 'f5').with_columns(
    pl.col('timestamp').cast(pl.Int64).alias('ts'), pl.int_range(pl.len()).alias('r')
)
fid = f['feed_id'].to_numpy()
code = np.searchsorted(fid, e['feed_id'].to_numpy())
n = len(fid)
t = e['target'].to_numpy().astype(np.float64)
keep = f['keep'].to_numpy()
cnt = np.bincount(code, minlength=n)
start = np.r_[0, np.cumsum(cnt)[:-1]]
npos = np.bincount(code, t, minlength=n).astype(int)
cs = np.r_[0, np.cumsum(1 / np.log2(np.arange(400) + 2))]
uid = f['user_id'].to_numpy().astype(np.int64)
ukey = np.where(uid == 0, -fid.astype(np.int64), uid)
fts = f['timestamp'].to_numpy().astype(np.int64)


def ndcg(s):
    o = np.lexsort((np.random.default_rng(0).random(len(code)), -s, code))
    r = np.arange(len(code)) - start[code[o]]
    return np.bincount(code[o], t[o] / np.log2(r + 2), minlength=n) / cs[npos]


def zf(s):
    mu = np.bincount(code, s, minlength=n) / cnt
    sd = np.sqrt(np.maximum(np.bincount(code, (s - mu[code]) ** 2, minlength=n) / cnt, 0))
    return (s - mu[code]) / np.where(sd[code] > 0, sd[code], 1)


def base(suf):
    b = pl.read_parquet(f'interface/base96_{suf}.parquet').select(
        pl.col('feed_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32), pl.col('score').alias('b')
    )
    j = e.select('feed_id', 'item_id').with_row_index('_r').join(b, on=['feed_id', 'item_id'], how='left').sort('_r')
    assert j['b'].null_count() == 0
    return j['b'].to_numpy().astype(np.float64)


s = e.sort('item_id', 'ts', 'feed_id')


def shifted(k, sfx):
    return [pl.col(c).shift(k).over('item_id').alias(c + sfx) for c in ('f5', 'ts', 'user_id')]


s = s.with_columns(shifted(-1, '_n') + shifted(1, '_p'))
okn = (pl.col('ts_n') > pl.col('ts')) & ((pl.col('user_id_n') != pl.col('user_id')) | (pl.col('user_id') == 0))
okp = (pl.col('ts_p') < pl.col('ts')) & ((pl.col('user_id_p') != pl.col('user_id')) | (pl.col('user_id') == 0))
s = s.with_columns(
    pl.when(okn).then(pl.col('f5_n') - pl.col('f5')).otherwise(None).alias('dn'),
    pl.when(okn).then(pl.col('ts_n') - pl.col('ts')).otherwise(None).alias('dtn'),
    pl.when(okp).then(pl.col('f5') - pl.col('f5_p')).otherwise(None).alias('dp'),
).sort('r')
dn = s['dn'].fill_null(0.0).to_numpy()
hasn = s['dn'].is_not_null().to_numpy()
dtn = s['dtn'].fill_null(10**9).to_numpy()
dp = s['dp'].fill_null(0.0).to_numpy()
hasp = s['dp'].is_not_null().to_numpy()
f4 = e['f4'].to_numpy().astype(np.float64)
f5 = e['f5'].to_numpy().astype(np.float64)
print(
    f'coverage: next appearance {hasn.mean():.3f}, previous {hasp.mean():.3f} | CTR: next up {t[hasn & (dn > 0)].mean():.4f}, same {t[hasn & (dn == 0)].mean():.4f}, down {t[hasn & (dn < 0)].mean():.4f} | prev up {t[hasp & (dp > 0)].mean():.4f}, same {t[hasp & (dp == 0)].mean():.4f}, down {t[hasp & (dp < 0)].mean():.4f}'
)
print(
    "lift of 'next up' over 'next down' by item age (f4 terciles of covered rows):",
    [
        round(float(t[hasn & (dn > 0) & m].mean() / t[hasn & (dn < 0) & m].mean()), 2)
        for m in [
            (f4 <= np.quantile(f4[hasn], 1 / 3)),
            (f4 > np.quantile(f4[hasn], 1 / 3)) & (f4 <= np.quantile(f4[hasn], 2 / 3)),
            f4 > np.quantile(f4[hasn], 2 / 3),
        ]
    ],
    '| by gap: <=1h',
    round(float(t[hasn & (dn > 0) & (dtn <= 3600)].mean() / t[hasn & (dn < 0) & (dtn <= 3600)].mean()), 2),
    '1-6h',
    round(
        float(
            t[hasn & (dn > 0) & (dtn > 3600) & (dtn <= 21600)].mean()
            / t[hasn & (dn < 0) & (dtn > 3600) & (dtn <= 21600)].mean()
        ),
        2,
    ),
    '>6h',
    round(float(t[hasn & (dn > 0) & (dtn > 21600)].mean() / t[hasn & (dn < 0) & (dtn > 21600)].mean()), 2),
)
F = {
    '1 sign of next change': np.sign(dn),
    '2 next change clipped': np.clip(dn, -0.2, 0.2) * 5,
    '3 sign, next within 6 h': np.sign(dn) * (dtn <= 21600),
    '4 past change sign (control, not future)': np.sign(dp),
    '5 sign x (1 - f4)': np.sign(dn) * (1 - f4),
}
halves = []
for sd_ in range(3):
    uu = np.unique(ukey)
    side = dict(zip(uu, np.random.default_rng(100 + sd_).random(len(uu)) < 0.5))
    halves.append(np.array([side[u] for u in ukey]))
GRID = (0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2)
day = (fts + 10800) // 86400
q = np.quantile(fts[keep], [1 / 3, 2 / 3])
third = np.digitize(fts, q)
for rg, suf in [('fresh', 'val'), ('pub', 'val_k4'), ('priv', 'val_k7')]:
    zb = zf(base(suf))
    nb = ndcg(zb)
    print(f'\n== regime {rg}: base {nb[keep].mean():.5f}')
    for nm, x in F.items():
        g = {w: ndcg(zb + w * x) - nb for w in GRID}
        reads = []
        for h in halves:
            for sd_ in (h, ~h):
                w = max(GRID, key=lambda w_: g[w_][keep & sd_].mean())
                reads.append(g[w][keep & ~sd_].mean())
        bw = max(GRID, key=lambda w_: g[w_][keep].mean())
        gd = g[bw]
        print(
            f'   {nm:40s} HONEST {np.mean(reads):+.5f} ({sum(r_ > 0 for r_ in reads)}/6) | best w {bw}: {gd[keep].mean():+.5f} | by third of the period (early/mid/late): '
            + ' '.join(f'{gd[keep & (third == k)].mean():+.5f}' for k in range(3))
            + ' | by day: '
            + ' '.join(
                f'{d_}:{gd[keep & (day == d_)].mean():+.5f}'
                for d_ in sorted(set(day[keep]))
                if (keep & (day == d_)).sum() > 500
            )
        )
print(
    "\ncoverage of 'next appearance' by third of the val period:",
    [
        round(
            float(np.bincount(code, hasn, minlength=n)[keep & (third == k)].sum() / cnt[keep & (third == k)].sum()), 3
        )
        for k in range(3)
    ],
)
