import os, sys, hashlib, numpy as np, polars as pl
from pathlib import Path

ROOT = Path(os.environ.get('ALT_ROOT', '.')).resolve()
W = float(sys.argv[1]) if len(sys.argv) > 1 else 0.2
DEL = ROOT / 'deliveries/f5t2'
DEL.mkdir(parents=True, exist_ok=True)
for part in ('val', 'test'):
    d = pl.read_parquet(ROOT / f'analysis/cache/f5t2_{part}.parquet').select(
        pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), pl.col('score').cast(pl.Float32)
    )
    assert d['score'].is_finite().all() and d.select(pl.struct('feed_id', 'item_id').n_unique()).item() == d.height
    for suf in ('val', 'val_k4', 'val_k7') if part == 'val' else ('test',):
        d.write_parquet(DEL / f'f5t2_{suf}.parquet', compression='zstd')
    print(part, 'rows', d.height, 'nonzero', round(float((d['score'] != 0).mean()), 4))
te = (
    pl.read_parquet(str(ROOT / 'data/test/impressions/*.parquet'), columns=['feed_id', 'item_id'])
    .sort('feed_id')
    .explode('item_id')
)
fidt = te['feed_id'].unique(maintain_order=True).to_numpy()
codet = np.searchsorted(fidt, te['feed_id'].to_numpy())
nt = len(fidt)


def join(path, name):
    d = pl.read_parquet(path).select(
        pl.col('feed_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32), pl.col('score').cast(pl.Float64).alias(name)
    )
    j = te.with_row_index('_r').join(d, on=['feed_id', 'item_id'], how='left').sort('_r')
    assert j[name].null_count() == 0
    return j[name].to_numpy()


bt = join(ROOT / 'interface/base96_test.parquet', 'b')
lt = join(DEL / 'f5t2_test.parquet', 'l')
cnt = np.bincount(codet, minlength=nt)
mu = np.bincount(codet, bt, minlength=nt) / cnt
sd = np.sqrt(np.maximum(np.bincount(codet, (bt - mu[codet]) ** 2, minlength=nt) / cnt, 0))
zb = (bt - mu[codet]) / np.where(sd[codet] > 0, sd[codet], 1)
s = zb + W * lt
st = np.r_[0, np.cumsum(cnt)[:-1]]
it = te['item_id'].to_numpy()


def ranks(x):
    o = np.lexsort((it, bt, x, codet))
    r = np.empty(len(x), np.float32)
    r[o] = (np.arange(len(x)) - st[codet[o]] + 1).astype(np.float32)
    return r


rk, rb = ranks(s), ranks(zb)
sub = pl.read_parquet(ROOT / 'data/sample_submission.parquet').select('feed_id', 'item_id')
j = sub.join(te.with_columns(pl.Series('score', rk)), on=['feed_id', 'item_id'], how='left')
assert (
    j.height == sub.height
    and j['score'].null_count() == 0
    and (j['feed_id'] == sub['feed_id']).all()
    and (j['item_id'] == sub['item_id']).all()
)
assert j.group_by('feed_id').agg((pl.col('score').n_unique() == pl.len()).alias('ok'))['ok'].all(), 'ties'
out = ROOT / 'submissions/alt04_base96_f5t2.parquet'
j.with_columns(
    pl.col('feed_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32), pl.col('score').cast(pl.Float32)
).write_parquet(out, compression='zstd')
ts = (
    pl.read_parquet(str(ROOT / 'data/test/impressions/*.parquet'), columns=['feed_id', 'timestamp'])
    .sort('feed_id')['timestamp']
    .to_numpy()
)
pub = ts <= 1790497920
top1 = np.bincount(codet, (rk == cnt[codet]) & (rb != cnt[codet]), minlength=nt) > 0
ch = np.bincount(codet, rk != rb, minlength=nt) > 0
print(
    f'{out.name}: weight {W}, rows {j.height}, sha256 {hashlib.sha256(out.read_bytes()).hexdigest()[:12]} | feeds with any change: Public {ch[pub].mean():.3f}, Private {ch[~pub].mean():.3f} | top-1 changed: Public {top1[pub].mean():.4f}, Private {top1[~pub].mean():.4f} | rows with changed rank {np.mean(rk != rb):.3f}'
)
