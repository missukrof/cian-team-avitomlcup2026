import sys
from pathlib import Path
import numpy as np, polars as pl

res, name, branch, members = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4:]
assert branch in ('to', 'ft', 'mix') and members
out = Path('deliveries') / name
out.mkdir(parents=True, exist_ok=True)


def zfeed(s, fid):
    cut = np.flatnonzero(np.r_[True, fid[1:] != fid[:-1]])
    n = np.diff(np.r_[cut, len(fid)])
    mu = np.add.reduceat(s, cut) / n
    sd = np.sqrt(np.maximum(np.add.reduceat(s * s, cut) / n - mu * mu, 0))
    return (s - np.repeat(mu, n)) / (np.repeat(sd, n) + 1e-9)


def pool(part, files, fid):
    return np.mean([zfeed(np.load(res / m / f).astype(np.float64), fid) for m in members for f in [files]], 0)


for suf, reg in (('val', 'fresh'), ('val_k4', 'k4'), ('val_k7', 'k7'), ('test', None)):
    part = 'test' if reg is None else 'val'
    rows = np.load(res / f'rows_{part}.npz')
    fid = rows['feed_id'].astype(np.int64)
    to = pool(part, 'test.npy' if reg is None else f'val_{reg}.npy', fid) if branch in ('to', 'mix') else None
    ft = pool(part, 'ft_test.npy' if reg is None else f'ft_val_{reg}.npy', fid) if branch in ('ft', 'mix') else None
    s = to if branch == 'to' else ft if branch == 'ft' else 0.5 * zfeed(to, fid) + 0.5 * zfeed(ft, fid)
    d = pl.DataFrame({'feed_id': fid, 'item_id': rows['item_id'].astype(np.int64), 'score': s.astype(np.float32)})
    assert d['score'].is_finite().all() and d.select(pl.struct('feed_id', 'item_id').n_unique()).item() == d.height, (
        'non-finite scores or duplicate keys'
    )
    if part == 'test':
        k = pl.read_parquet('data/sample_submission.parquet').select(
            pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64)
        )
        assert d.height == k.height and d.join(k, on=['feed_id', 'item_id'], how='inner').height == k.height, (
            'test keys differ from the sample submission'
        )
    d.write_parquet(out / f'{name}_{suf}.parquet', compression='zstd')
    print(f'{suf}: {d.height} rows -> {out / f"{name}_{suf}.parquet"}')
