import glob, numpy as np, polars as pl

D = 'data'
v = pl.concat(
    [
        pl.read_parquet(
            f,
            columns=[
                'feed_id',
                'user_id',
                'timestamp',
                'user_embedding',
                'item_id__embedding_idx',
                'f1',
                'f2',
                'f3',
                'f5',
                'target',
                'history__item_id',
            ],
        )
        for f in sorted(glob.glob(D + '/val/impressions/*.parquet'))
    ]
)
E = np.fromfile(D + '/val/item_embeddings/data.memmap', dtype=np.int8).reshape(-1, 128)
ue = np.stack(v['user_embedding'].to_numpy()).astype(np.float32)
M = v['target'].list.len().to_numpy()
H = v['history__item_id'].list.len().to_numpy()
n = v.height
idx = v['item_id__embedding_idx'].explode().to_numpy().astype(np.int64)
code = np.repeat(np.arange(n), M)
ok = idx >= 0
cos = np.zeros(len(idx), np.float32)
un = ue / np.maximum(np.linalg.norm(ue, axis=1, keepdims=True), 1e-6)
for s0 in range(0, len(idx), 200000):
    sl = slice(s0, s0 + 200000)
    x = E[np.maximum(idx[sl], 0)].astype(np.float32) / 256.0
    cos[sl] = (x * un[code[sl]]).sum(1)


def within_feed_spearman(a, b, mask):
    d = pl.DataFrame({'c': code[mask], 'a': a[mask], 'b': b[mask]}).with_columns(
        pl.col('a').rank().over('c'), pl.col('b').rank().over('c')
    )
    return float(d.group_by('c').agg(pl.corr('a', 'b')).drop_nulls()['a'].mean())


print('== within-feed rank correlation with cosine(user vector, item vector):')
for c in ('f1', 'f2', 'f3', 'f5'):
    x = v[c].explode().to_numpy().astype(np.float32)
    print(f'   {c}: {within_feed_spearman(x, cos, ok):+.3f}')
f1 = v['f1'].explode().to_numpy().astype(np.float32)
t = v['target'].explode().to_numpy()
fl = f1 == f1.min()
print(
    f'   f1 floor share {fl.mean():.3f}; above the floor: within-feed corr(f1, cos) {within_feed_spearman(f1, cos, ok & ~fl):+.3f} | CTR at floor {t[fl].mean():.4f}, above {t[~fl].mean():.4f} | within-feed corr with the target: f1 {within_feed_spearman(f1, t.astype(np.float32), ok):+.4f}, cos {within_feed_spearman(cos, t.astype(np.float32), ok):+.4f}'
)
nz = np.abs(ue).sum(1) == 0
uid = v['user_id'].to_numpy()
print(
    f'\n== zero user vector: feeds {nz.sum()} ({nz.mean():.3f}) | their H: mean {H[nz].mean():.1f}, H=0 share {np.mean(H[nz] == 0):.3f}, H<=3 share {np.mean(H[nz] <= 3):.3f} | among feeds with H=0: zero vector {nz[H == 0].mean():.3f} | among feeds with H>=10: zero vector {nz[H >= 10].mean():.4f}'
)
ts = v['timestamp'].to_numpy().astype(np.int64) + 10800
day = ts // 86400
hr = (ts % 86400) // 3600
print('\n== val feeds by MSK day and hour:')
for d_ in sorted(set(day)):
    print(
        f'   day {d_} ({np.datetime64(int(d_), "D")}): total {int((day == d_).sum())} | by hour: {np.bincount(hr[day == d_], minlength=24).tolist()}'
    )
te = (
    pl.concat(
        [pl.read_parquet(f, columns=['timestamp']) for f in sorted(glob.glob(D + '/test/impressions/*.parquet'))]
    )['timestamp']
    .to_numpy()
    .astype(np.int64)
    + 10800
)
dt_ = te // 86400
ht = (te % 86400) // 3600
print('== test feeds by MSK day and hour:')
for d_ in sorted(set(dt_)):
    print(
        f'   day {d_} ({np.datetime64(int(d_), "D")}): total {int((dt_ == d_).sum())} | by hour: {np.bincount(ht[dt_ == d_], minlength=24).tolist()}'
    )
print(
    f'   public boundary 1790497920 = {np.datetime64(1790497920 + 10800, "s")} MSK; feeds at or before it: {int((te - 10800 <= 1790497920).sum())}'
)
vals, cn = np.unique(M, return_counts=True)
o = np.argsort(-cn)[:12]
print(
    '\n== feed length M (val): most frequent values:',
    [(int(vals[i]), int(cn[i])) for i in o],
    '| M <= 10:',
    int((M <= 10).sum()),
    '| M == 300:',
    int((M == 300).sum()),
    '| max',
    int(M.max()),
)
npos = v['target'].list.sum().to_numpy()
sh = npos / M
print(
    '== share of positives in a feed: > 0.2:',
    int((sh > 0.2).sum()),
    '| > 0.5:',
    int((sh > 0.5).sum()),
    '| feeds with >= 10 positives:',
    int((npos >= 10).sum()),
    '| mean positives in feeds with >= 3:',
    round(float(npos[npos >= 3].mean()), 2),
)
