import glob, sys, time, numpy as np, polars as pl, lightgbm as lgb

D = 'data'
t0 = time.time()
NG = int(sys.argv[1]) if len(sys.argv) > 1 else 6


def feats(files, part):
    cols = ['feed_id', 'user_id', 'timestamp', 'item_id', 'f4', 'f5'] + (['target'] if part != 'test' else [])
    v = pl.concat([pl.read_parquet(f, columns=cols) for f in files])
    ex = ['item_id', 'f4', 'f5'] + (['target'] if part != 'test' else [])
    e = (
        v.with_columns(pl.col('item_id').list.len().alias('M'))
        .explode(ex)
        .with_columns(
            pl.col('timestamp').cast(pl.Int64).alias('ts'),
            pl.col('user_id').cast(pl.Int64),
            pl.int_range(pl.len()).alias('r'),
        )
    )

    e = e.with_columns((((pl.col('ts') + 10800) // 86400 - 20702) // 4 if part == 'train' else pl.lit(0)).alias('win'))
    e = e.with_columns(pl.col('ts').max().over('win').alias('tmax'), pl.col('ts').min().over('win').alias('tmin'))
    G = ['item_id', 'win']
    s = e.sort('item_id', 'win', 'ts', 'feed_id')
    cs = []
    for k in (1, 2, 3):
        for sg, sfx in ((-k, f'n{k}'), (k, f'p{k}')):
            cs += [
                pl.col('f5').shift(sg).over(G).alias('f5_' + sfx),
                pl.col('ts').shift(sg).over(G).alias('ts_' + sfx),
                pl.col('user_id').shift(sg).over(G).alias('u_' + sfx),
            ]
    s = s.with_columns(cs + [pl.len().over(G).alias('napp'), pl.col('ts').rank('ordinal').over(G).alias('ord')])
    out = []
    for k in (1, 2, 3):
        okn = (pl.col(f'ts_n{k}') > pl.col('ts')) & (
            (pl.col(f'u_n{k}') != pl.col('user_id')) | (pl.col('user_id') == 0)
        )
        okp = (pl.col(f'ts_p{k}') < pl.col('ts')) & (
            (pl.col(f'u_p{k}') != pl.col('user_id')) | (pl.col('user_id') == 0)
        )
        out += [
            pl.when(okn).then(pl.col(f'f5_n{k}') - pl.col('f5')).otherwise(None).alias(f'dn{k}'),
            pl.when(okn).then((pl.col(f'ts_n{k}') - pl.col('ts')) / 3600).otherwise(None).alias(f'gn{k}'),
            pl.when(okp).then(pl.col('f5') - pl.col(f'f5_p{k}')).otherwise(None).alias(f'dp{k}'),
            pl.when(okp).then((pl.col('ts') - pl.col(f'ts_p{k}')) / 3600).otherwise(None).alias(f'gp{k}'),
        ]
    s = (
        s.with_columns(out)
        .with_columns(
            (pl.col('napp') - pl.col('ord')).alias('nlater'),
            (pl.col('ord') - 1).alias('nearlier'),
            ((pl.col('tmax') - pl.col('ts')) / 3600).alias('to_end'),
            ((pl.col('ts') - pl.col('tmin')) / 3600).alias('from_start'),
        )
        .sort('r')
    )
    return s


TRAJ = [f'{a}{k}' for k in (1, 2, 3) for a in ('dn', 'gn', 'dp', 'gp')] + ['nlater', 'nearlier', 'to_end', 'from_start']
BASEF = ['f5', 'f4', 'M']
tf = sorted(glob.glob(D + '/train/impressions/*.parquet'))
rng = np.random.default_rng(0)
perm = rng.permutation(len(tf))
Xs = []
ys = []
for g in range(NG):
    files = [tf[i] for i in perm[g * 17 : (g + 1) * 17]]
    s = feats(files, 'train')
    cov = s['dn1'].is_not_null() | s['dp1'].is_not_null()
    keep = cov.to_numpy() | (rng.random(s.height) < 0.10)
    x = s.select(BASEF + TRAJ).to_numpy().astype(np.float32)[keep]
    y = s['target'].to_numpy()[keep]
    w = np.where(cov.to_numpy()[keep], 1.0, 1 / 0.10)
    Xs.append((x, y, w))
    print(
        f'group {g}: feeds {len(files) * 6155}, rows {s.height}, covered next {s["dn1"].is_not_null().mean():.3f} prev {s["dp1"].is_not_null().mean():.3f}, kept {keep.sum()} [{time.time() - t0:.0f}s]',
        flush=True,
    )
X = np.concatenate([a for a, _, _ in Xs])
y = np.concatenate([b for _, b, _ in Xs])
w = np.concatenate([c for _, _, c in Xs])
del Xs
nb = len(BASEF)
hold = rng.random(len(y)) < 0.1
P = dict(
    objective='binary',
    learning_rate=0.05,
    num_leaves=63,
    min_child_samples=200,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=5.0,
    verbose=-1,
    n_estimators=400,
)
mf = lgb.LGBMClassifier(**P).fit(X[~hold], y[~hold], sample_weight=w[~hold])
mb = lgb.LGBMClassifier(**P).fit(X[~hold][:, :nb], y[~hold], sample_weight=w[~hold])


def ll(p, yy, ww):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-(ww * (yy * np.log(p) + (1 - yy) * np.log(1 - p))).sum() / ww.sum())


pf = mf.predict_proba(X[hold])[:, 1]
pb = mb.predict_proba(X[hold][:, :nb])[:, 1]
print(
    f'train rows {len(y)} | hold-out logloss: f5/f4/M only {ll(pb, y[hold], w[hold]):.5f}, with trajectory {ll(pf, y[hold], w[hold]):.5f} | importance (gain): '
    + ', '.join(
        f'{n_}:{int(i)}'
        for i, n_ in sorted(zip(mf.booster_.feature_importance('gain') / 1e3, BASEF + TRAJ), reverse=True)[:10]
    ),
    f'[{time.time() - t0:.0f}s]',
    flush=True,
)
lo = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
for part in ('val', 'test'):
    s = feats(sorted(glob.glob(f'{D}/{part}/impressions/*.parquet')), part)
    x = s.select(BASEF + TRAJ).to_numpy().astype(np.float32)
    sc = lo(mf.predict_proba(x)[:, 1]) - lo(mb.predict_proba(x[:, :nb])[:, 1])
    cov = (s['dn1'].is_not_null() | s['dp1'].is_not_null()).to_numpy()
    sc = np.where(cov, sc, 0.0)
    pl.DataFrame(
        {
            'feed_id': s['feed_id'].cast(pl.Int64),
            'item_id': s['item_id'].cast(pl.Int64),
            'score': sc.astype(np.float32),
            'cov_next': s['dn1'].is_not_null(),
            'cov_prev': s['dp1'].is_not_null(),
        }
    ).write_parquet(f'analysis/cache/f5t_{part}.parquet')
    print(
        f'{part}: rows {s.height}, covered next {s["dn1"].is_not_null().mean():.3f} prev {s["dp1"].is_not_null().mean():.3f}, layer score sd on covered rows {sc[cov].std():.3f} [{time.time() - t0:.0f}s]',
        flush=True,
    )
