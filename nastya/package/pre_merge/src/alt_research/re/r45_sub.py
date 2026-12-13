import os
import sys
import numpy as np, polars as pl

H = os.environ.get('MAIN_DATA_ROOT', '.') + '/'
pool, w, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
SRC = {
    'b96': 'interface/base96_test.parquet',
    'lay': 'deliveries/f5t2/f5t2_test.parquet',
    'e10j': H + 'e10_results/x/e5j_e10_s80_test.parquet',
    'e11j': H + 'e11_results/x/e5j_e11_s82_test.parquet',
    'pool': pool.rstrip('_') + '_test.parquet',
}


def read(p, name):
    return pl.read_parquet(p).select(
        pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), pl.col('score').cast(pl.Float64).alias(name)
    )


sub = read(H + 'submissions/alt10_alt09_e11jlong20.parquet', 'alt10')
d = sub.with_row_index('_r')
for c, p in SRC.items():
    d = d.join(read(p, c), on=['feed_id', 'item_id'], how='left')
d = d.sort('_r')
assert d.null_count().sum_horizontal().item() == 0 and d.height == sub.height, 'missing rows'
fid = d['feed_id'].to_numpy()
u, code = np.unique(fid, return_inverse=True)
n = len(u)
cnt = np.bincount(code, minlength=n).astype(float)


def zf(x):
    mu = np.bincount(code, x, minlength=n) / cnt
    sd = np.sqrt(np.maximum(np.bincount(code, (x - mu[code]) ** 2, minlength=n) / cnt, 0))
    return (x - mu[code]) / np.where(sd[code] > 0, sd[code], 1)


X = {c: d[c].to_numpy() for c in SRC}
LONG = (cnt[code] > 120).astype(float)


def stack(w):
    return (
        zf(X['b96'])
        + (1 + w) * 0.3 * np.maximum(X['lay'], 0)
        + 0.05 * zf(X['e10j'])
        + 0.2 * LONG * zf(X['e11j'])
        + w * zf(X['pool'])
    )


def rank(x):
    o = np.lexsort((np.arange(len(x)), x, code))
    r = np.empty(len(x))
    start = np.r_[0, np.cumsum(cnt)[:-1]].astype(int)
    r[o] = np.arange(len(x)) - start[code[o]] + 1
    return r


def spear(a, b):
    ra, rb = rank(a), rank(b)
    ma = np.bincount(code, ra, minlength=n) / cnt
    num = np.bincount(code, (ra - ma[code]) * (rb - ma[code]), minlength=n)
    den = np.bincount(code, (ra - ma[code]) ** 2, minlength=n)
    return np.where(den > 0, num / np.where(den > 0, den, 1), 1.0)


a10 = d['alt10'].to_numpy()
s0 = spear(stack(0.0), a10)
print(
    f'w=0 rebuild vs submitted alt10: mean within-feed Spearman {s0.mean():.6f}, feeds < 0.999: {(s0 < 0.999).sum()} of {n}'
)
assert s0.mean() > 0.9999, 'rebuild of alt10 does not match'
s = stack(w)
sp = spear(s, a10)
pub = set(pl.read_parquet(H + 'solution/artifacts/public_feed_ids_guess.parquet').to_series().cast(pl.Int64).to_list())
isp = np.array([x in pub for x in u.tolist()])
top = lambda x: np.bincount(code, (rank(x) > cnt[code] - 5).astype(float), minlength=n)
same5 = np.bincount(
    code, ((rank(s) > cnt[code] - 5) & (rank(a10) > cnt[code] - 5)).astype(float), minlength=n
) / np.minimum(cnt, 5)
print(
    f'w={w}: Spearman vs alt10 all {sp.mean():.4f} | Public {sp[isp].mean():.4f} | Private {sp[~isp].mean():.4f}; top-5 overlap {same5.mean():.3f}; '
    f'corr z(pool) vs z(alt10) {np.corrcoef(zf(X["pool"]), zf(stack(0.0)))[0, 1]:.3f}'
)
r = rank(s).astype(np.float32)
o = pl.DataFrame({'feed_id': fid.astype(np.int32), 'item_id': d['item_id'].to_numpy().astype(np.int32), 'score': r})
assert o.select(pl.struct('feed_id', 'item_id').n_unique()).item() == o.height and o['score'].is_finite().all()
o.write_parquet(out, compression='zstd')
print('written', out, o.height)
