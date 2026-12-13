"""Align v7 causal CF features (18 cols, float16) from parquet to cup3 row order."""

import glob, os, time
import numpy as np
import polars as pl

T0 = time.time()
D3 = os.environ.get('CUP3_DATA', './data/cup3')
PQ = os.environ.get('CF_PARQUET_DIR', './data/cup7/cf_parquet')
OUT = os.environ.get('CUP3_CF18', './data/cf18')
os.makedirs(OUT, exist_ok=True)

CFC = [
    'cf_s_all',
    'cf_n_all',
    'cf_s100',
    'cf_n100',
    'cf_s_f20',
    'cf_n_f20',
    'cf_s_f5',
    'cf_n_f5',
    'cf_ss_all',
    'cf_ss_f20',
    'cf_ss_f5',
    'cf_ldf',
    'cf_seen',
    'cf_own',
    'cf_lbase',
    'cf_mx_all',
    'cf_mx_f20',
    'cf_nl_all',
]


def align_part(part, files):
    t1 = time.time()
    fid = np.load(f'{D3}/{part}/feed_id.npy').astype(np.int64)
    cl = np.load(f'{D3}/{part}/c_len.npy').astype(np.int64)
    it = np.load(f'{D3}/{part}/c_item.npy').astype(np.int64)
    N = len(it)
    key = np.repeat(fid, cl) * (1 << 32) + it
    del fid, cl, it
    ko = np.argsort(key)
    ks = key[ko]
    print(f'[{part}] N={N}, sorted keys in {time.time() - t1:.1f}s', flush=True)

    out = np.lib.format.open_memmap(f'{OUT}/{part}_cf.npy', mode='w+', dtype=np.float16, shape=(N, len(CFC)))
    seen = np.zeros(N, dtype=bool)
    tot = 0
    for f in files:
        df = pl.read_parquet(f, columns=['feed_id', 'item_id'] + CFC)
        k = df['feed_id'].to_numpy().astype(np.int64) * (1 << 32) + df['item_id'].to_numpy().astype(np.int64)
        idx = np.searchsorted(ks, k)
        assert (idx < N).all() and np.array_equal(ks[idx], k), f'key mismatch in {f}'
        pos = ko[idx]
        vals = df.select(CFC).to_numpy().astype(np.float32)
        assert np.isfinite(vals).all(), f'non-finite in {f}'
        out[pos] = vals.astype(np.float16)
        seen[pos] = True
        tot += len(k)
        del df, k, idx, pos, vals
        print(f'  {os.path.basename(f)}: tot={tot}/{N} ({time.time() - t1:.1f}s)', flush=True)
    assert tot == N and seen.all(), (part, tot, N, int(seen.sum()))
    out.flush()
    del out, seen, ko, ks, key
    print(f'[{part}] DONE in {time.time() - t1:.1f}s', flush=True)


align_part('val', [f'{PQ}/val.parquet'])
align_part('test', [f'{PQ}/test.parquet'])
align_part('train', sorted(glob.glob(f'{PQ}/train_part*.parquet')))
print(f'ALL_CF_ALIGNED in {time.time() - T0:.1f}s', flush=True)
