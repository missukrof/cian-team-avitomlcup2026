import sys
import numpy as np, polars as pl

R, W, out, files = sys.argv[1].rstrip('/') + '/', float(sys.argv[2]), sys.argv[3], sys.argv[4:]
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
for i, p in enumerate(files):
    m = read(p, f'm{i}')
    assert m.select(pl.struct('feed_id', 'item_id').n_unique()).item() == m.height == sub.height, p
    d = d.join(m, on=['feed_id', 'item_id'], how='left')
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


LONG = (cnt[code] > 120).astype(float)
X = {c: d[c].to_numpy() for c in SRC}
base = zf(X['b96']) + 0.3 * np.maximum(X['lay'], 0) + 0.05 * zf(X['e10j']) + 0.2 * LONG * zf(X['e11j'])
zp = zf(sum(zf(d[f'm{i}'].to_numpy()) for i in range(len(files))) / len(files))


def rank(x):
    o = np.lexsort((np.arange(len(x)), x, code))
    r = np.empty(len(x))
    start = np.r_[0, np.cumsum(cnt)[:-1]].astype(int)
    r[o] = np.arange(len(x)) - start[code[o]] + 1
    return r


rs = rank(d['alt10'].to_numpy())
r0 = rank(base)
print(f'W=0 rebuild vs submitted alt10: rows with a different rank {int((r0 != rs).sum())} of {len(r0)}')
assert (r0 != rs).mean() < 1e-4
print(f'pool corr with alt10 on test: {np.corrcoef(zp, zf(base))[0, 1]:.3f}')
r = rank(base + W * zp)
top1 = lambda rr: rr == cnt[code]
ch = np.bincount(code, (top1(r) != top1(rs)).astype(float), minlength=n) > 0
print(f'W={W}: rows with a changed rank {(r != rs).mean():.4f}; feeds whose top-1 changed {ch.mean():.4f}')
o = pl.DataFrame(
    {
        'feed_id': fid.astype(np.int32),
        'item_id': d['item_id'].to_numpy().astype(np.int32),
        'score': r.astype(np.float32),
    }
)
assert (
    o.select(pl.struct('feed_id', 'item_id').n_unique()).item() == o.height == sub.height
    and o['score'].is_finite().all()
)
o.write_parquet(out, compression='zstd')
print('written', out, o.height, 'rows', n, 'feeds')
