import sys
import numpy as np, polars as pl

R, adjp, W, out = sys.argv[1].rstrip('/') + '/', sys.argv[2], float(sys.argv[3]), sys.argv[4]
SRC = {
    'b96': 'interface/base96_test.parquet',
    'lay': 'deliveries/f5t2/f5t2_test.parquet',
    'e10j': 'e10_results/x/e5j_e10_s80_test.parquet',
    'e11j': 'e11_results/x/e5j_e11_s82_test.parquet',
}


def read(p, name):
    return pl.read_parquet(p).select(
        pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), pl.col('score').cast(pl.Float64).alias(name)
    )


sub = read(R + 'submissions/alt10_alt09_e11jlong20.parquet', 'alt10')
d = sub.with_row_index('_r')
for c, p in SRC.items():
    d = d.join(read(R + p, c), on=['feed_id', 'item_id'], how='left')
a = read(adjp, 'adj')
assert a.select(pl.struct('feed_id', 'item_id').n_unique()).item() == a.height == sub.height, 'adj keys'
d = d.join(a, on=['feed_id', 'item_id'], how='left').sort('_r')
assert d.null_count().sum_horizontal().item() == 0 and d.height == sub.height, 'missing rows'
fid = d['feed_id'].to_numpy()
u, code = np.unique(fid, return_inverse=True)
n = len(u)
cnt = np.bincount(code, minlength=n).astype(float)


def zf(x):
    mu = np.bincount(code, x, minlength=n) / cnt
    sd = np.sqrt(np.maximum(np.bincount(code, (x - mu[code]) ** 2, minlength=n) / cnt, 0))
    return (x - mu[code]) / np.where(sd[code] > 0, sd[code], 1)


X = {c: d[c].to_numpy() for c in list(SRC) + ['adj']}
LONG = (cnt[code] > 120).astype(float)
base = zf(X['b96']) + 0.3 * np.maximum(X['lay'], 0) + 0.05 * zf(X['e10j']) + 0.2 * LONG * zf(X['e11j'])


def rank(x):
    o = np.lexsort((np.arange(len(x)), x, code))
    r = np.empty(len(x))
    start = np.r_[0, np.cumsum(cnt)[:-1]].astype(int)
    r[o] = np.arange(len(x)) - start[code[o]] + 1
    return r


a10 = d['alt10'].to_numpy()
r0, rs = rank(base), rank(a10)
print(f'W=0 rebuild vs submitted alt10: rows with a different rank {int((r0 != rs).sum())} of {len(r0)}')
assert (r0 != rs).mean() < 1e-4, 'rebuild of alt10 does not match'
pub = set(
    pl.read_parquet(sys.argv[5] if len(sys.argv) > 5 else R + 'H/solution/artifacts/public_feed_ids_guess.parquet')
    .to_series()
    .cast(pl.Int64)
    .to_list()
)
isp = np.array([x in pub for x in u.tolist()])[code]
nz = X['adj'] != 0
for nm, m in (('all', np.ones_like(nz)), ('Public', isp), ('Private', ~isp)):
    print(
        f'adj non-zero on {nz[m].mean():.4f} of {nm} rows; > 0 on {(X["adj"][m] > 0).mean():.4f}; sd on non-zero {X["adj"][m & nz].std():.4f}'
    )
s = base + W * np.maximum(X['adj'], 0)
r = rank(s)
top1 = lambda rr: rr == cnt[code]
ch = np.bincount(code, (top1(r) != top1(rs)).astype(float), minlength=n) > 0
print(
    f'W={W}: rows with a changed rank {(r != rs).mean():.4f}; feeds whose top-1 changed: all {ch.mean():.4f} | Public {ch[np.isin(u, list(pub))].mean():.4f} | '
    f'Private {ch[~np.isin(u, list(pub))].mean():.4f}'
)
o = pl.DataFrame(
    {
        'feed_id': fid.astype(np.int32),
        'item_id': d['item_id'].to_numpy().astype(np.int32),
        'score': r.astype(np.float32),
    }
)
assert o.select(pl.struct('feed_id', 'item_id').n_unique()).item() == o.height == 2_902_501 or o.height == sub.height
assert o['score'].is_finite().all()
o.write_parquet(out, compression='zstd')
print('written', out, o.height, 'rows', n, 'feeds')
