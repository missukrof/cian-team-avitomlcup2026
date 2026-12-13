import glob, sys, numpy as np, polars as pl
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

D = sys.argv[1]
F = ['f1', 'f2', 'f3', 'f4', 'f5']
tf = sorted(glob.glob(D + '/train/impressions/*.parquet'))[::4]
e = pl.concat(
    [
        pl.read_parquet(f, columns=['user_id', 'timestamp', 'item_id', *F, 'target']).explode('item_id', *F, 'target')
        for f in tf
    ]
).with_columns(pl.col('timestamp').cast(pl.Int64).alias('ts'))
print('train sample rows', e.height, 'files', len(tf), flush=True)
for f in F:
    x = e[f]
    print(
        f'  {f}: distinct (first 5M) {x.head(5_000_000).n_unique()}, min {x.min():.4f} max {x.max():.4f} mean {x.mean():.4f} sd {x.std():.4f}, nulls {x.null_count()}',
        flush=True,
    )
s = e.sort('item_id', 'ts').with_columns(
    [pl.col(f).shift(-1).over('item_id').alias(f + 'n') for f in F]
    + [pl.col('ts').shift(-1).over('item_id').alias('tsn'), pl.col('user_id').shift(-1).over('item_id').alias('un')]
)
del e
same = s.filter((pl.col('tsn') == pl.col('ts')) & ((pl.col('un') != pl.col('user_id')) | (pl.col('user_id') == 0)))
print(
    f'(0) same timestamp, different users: pairs {same.height}; identical share '
    + ' '.join(f'{f} {float((same[f + "n"] == same[f]).mean()):.4f}' for f in F),
    flush=True,
)
del same
p = (
    s.filter(
        pl.col('tsn').is_not_null()
        & (pl.col('tsn') > pl.col('ts'))
        & ((pl.col('un') != pl.col('user_id')) | (pl.col('user_id') == 0))
    )
    .with_columns(
        [(pl.col('tsn') - pl.col('ts')).alias('dt')] + [(pl.col(f + 'n') - pl.col(f)).alias('d' + f) for f in F]
    )
    .select('dt', 'target', *F, *['d' + f for f in F])
)
del s
print(
    "pairs (next appearance in another user's feed, later):", p.height, '| clicks', int(p['target'].sum()), flush=True
)


def auc(y, x):
    return float(roc_auc_score(y, x)) if 0 < y.sum() < len(y) else float('nan')


print('(1) per gap window: after click vs no click; AUC of the change for the click')
for lo, hi in [(128, 600), (600, 1800), (1800, 7200), (7200, 86400), (86400, 10**9)]:
    q = p.filter((pl.col('dt') >= lo) & (pl.col('dt') < hi))
    y = q['target'].to_numpy() > 0
    if y.sum() < 200:
        continue
    print(
        f'  gap {lo / 60:.0f}-{hi / 60 if hi < 10**8 else float("inf"):.0f} min: pairs {q.height} clicks {int(y.sum())}',
        flush=True,
    )
    for f in F:
        d = q['d' + f].to_numpy().astype(np.float64)
        d = np.nan_to_num(d)
        print(
            f'     {f}: changed share {np.mean(d != 0):.3f} | click: up {np.mean(d[y] > 0):.3f} down {np.mean(d[y] < 0):.3f} mean {d[y].mean():+.5f} | '
            f'no click: up {np.mean(d[~y] > 0):.3f} down {np.mean(d[~y] < 0):.3f} mean {d[~y].mean():+.5f} | AUC {auc(y, d):.4f}',
            flush=True,
        )
print('(2) gap 10-120 min: information beyond f5')
q = p.filter((pl.col('dt') >= 600) & (pl.col('dt') < 7200))
y = q['target'].to_numpy() > 0
D5 = np.nan_to_num(q['df5'].to_numpy().astype(np.float64))
no5 = D5 <= 0
print(
    f'  pairs {q.height} clicks {int(y.sum())}; df5 <= 0: pairs {int(no5.sum())} clicks {int(y[no5].sum())}; df5 > 0: pairs {int((~no5).sum())} clicks {int(y[~no5].sum())}',
    flush=True,
)
for f in ['f1', 'f2', 'f3', 'f4']:
    d = np.nan_to_num(q['d' + f].to_numpy().astype(np.float64))
    print(
        f'     {f}: AUC all {auc(y, d):.4f} | among df5<=0 {auc(y[no5], d[no5]):.4f} | among df5>0 {auc(y[~no5], d[~no5]):.4f} | AUC(-d) all {auc(y, -d):.4f}',
        flush=True,
    )
rng = np.random.default_rng(0)
idx = rng.permutation(q.height)[:4_000_000]
tr, te = idx[: len(idx) // 2], idx[len(idx) // 2 :]


def feats(cols):
    X = np.column_stack([np.nan_to_num(q[c].to_numpy().astype(np.float64)) for c in cols])
    return np.column_stack([X, (X > 0).astype(float), (X < 0).astype(float)])


def ll(cols):
    X = feats(cols)
    m = LogisticRegression(max_iter=300).fit(X[tr], y[tr])
    pr = np.clip(m.predict_proba(X[te])[:, 1], 1e-6, 1 - 1e-6)
    return float(-np.mean(y[te] * np.log(pr) + (~y[te]) * np.log(1 - pr))), float(roc_auc_score(y[te], pr))


base_cols = ['f1', 'f2', 'f3', 'f4', 'f5']
b = ll(base_cols + ['df5', 'df4'])
print(f'  logistic (levels + df5 + df4): logloss {b[0]:.5f} AUC {b[1]:.4f}', flush=True)
for f in ['f1', 'f2', 'f3']:
    r = ll(base_cols + ['df5', 'df4', 'd' + f])
    print(f'     + d{f}: logloss {r[0]:.5f} ({r[0] - b[0]:+.5f}) AUC {r[1]:.4f} ({r[1] - b[1]:+.4f})', flush=True)
r = ll(base_cols + ['df5', 'df4', 'df1', 'df2', 'df3'])
print(f'     + df1..df3: logloss {r[0]:.5f} ({r[0] - b[0]:+.5f}) AUC {r[1]:.4f} ({r[1] - b[1]:+.4f})', flush=True)
print('done')
