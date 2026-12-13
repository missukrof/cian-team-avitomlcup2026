import glob, sys, time, numpy as np, polars as pl, lightgbm as lgb

D = 'data'
t0 = time.time()
NG = int(sys.argv[1]) if len(sys.argv) > 1 else 6


def feats(files, part):
    cols = ['feed_id', 'user_id', 'timestamp', 'item_id', 'f4', 'f5'] + (['target'] if part != 'test' else [])
    ex = ['item_id', 'f4', 'f5'] + (['target'] if part != 'test' else [])
    e = (
        pl.concat([pl.read_parquet(f, columns=cols) for f in files])
        .explode(ex)
        .with_columns(
            pl.col('timestamp').cast(pl.Int64).alias('ts'),
            pl.col('user_id').cast(pl.Int64),
            pl.int_range(pl.len()).alias('r'),
        )
    )
    e = e.with_columns((((pl.col('ts') + 10800) // 86400 - 20702) // 4 if part == 'train' else pl.lit(0)).alias('win'))
    G = ['item_id', 'win']
    s = e.sort('item_id', 'win', 'ts', 'feed_id')
    cs = []
    for k in (1, 2, 3):
        cs += [
            pl.col('f5').shift(-k).over(G).alias(f'f5_n{k}'),
            pl.col('ts').shift(-k).over(G).alias(f'ts_n{k}'),
            pl.col('user_id').shift(-k).over(G).alias(f'u_n{k}'),
        ]
    cs += [
        pl.col('f5').shift(1).over(G).alias('f5_p'),
        pl.col('ts').shift(1).over(G).alias('ts_p'),
        pl.col('user_id').shift(1).over(G).alias('u_p'),
        pl.col('f5').last().over(G).alias('f5_l'),
        pl.col('ts').last().over(G).alias('ts_l'),
        pl.col('user_id').last().over(G).alias('u_l'),
        pl.len().over(G).alias('napp'),
    ]
    s = s.with_columns(cs)
    other = lambda u: (pl.col(u) != pl.col('user_id')) | (pl.col('user_id') == 0)

    def first(thr, what):
        ex_ = None
        for k in (3, 2, 1):
            ok = (pl.col(f'ts_n{k}') - pl.col('ts') >= thr) & other(f'u_n{k}')
            val = (pl.col(f'f5_n{k}') - pl.col('f5')) if what == 'd' else (pl.col(f'ts_n{k}') - pl.col('ts')) / 3600
            ex_ = pl.when(ok).then(val).otherwise(ex_ if ex_ is not None else pl.lit(None, dtype=pl.Float64))
        return ex_

    okl = (pl.col('ts_l') - pl.col('ts') >= 600) & other('u_l')
    okp = (pl.col('ts_p') < pl.col('ts')) & other('u_p')
    s = s.with_columns(
        first(600, 'd').alias('dnA'),
        first(600, 'g').alias('gA'),
        first(3600, 'd').alias('dnB'),
        first(3600, 'g').alias('gB'),
        pl.when(okl).then(pl.col('f5_l') - pl.col('f5')).otherwise(None).alias('dnL'),
        pl.when(okl).then((pl.col('ts_l') - pl.col('ts')) / 3600).otherwise(None).alias('gL'),
        pl.when(okp).then(pl.col('f5') - pl.col('f5_p')).otherwise(None).alias('dp1'),
        pl.when(okp).then((pl.col('ts') - pl.col('ts_p')) / 3600).otherwise(None).alias('gp1'),
    ).sort('r')
    return s


CTX = ['f5', 'f4', 'napp', 'gA', 'gB', 'gL', 'gp1']
STEP = ['dnA', 'dnB', 'dnL', 'dp1']
tf = sorted(glob.glob(D + '/train/impressions/*.parquet'))
rng = np.random.default_rng(0)
perm = rng.permutation(len(tf))
Xs = []
for g in range(NG):
    s = feats([tf[i] for i in perm[g * 17 : (g + 1) * 17]], 'train')
    cov = (s['dnA'].is_not_null() | s['dp1'].is_not_null()).to_numpy()
    keep = cov | (rng.random(s.height) < 0.10)
    Xs.append(
        (
            s.select(CTX + STEP).to_numpy().astype(np.float32)[keep],
            s['target'].to_numpy()[keep],
            np.where(cov[keep], 1.0, 10.0),
        )
    )
    print(
        f'group {g}: rows {s.height}, later appearance >= 10 min {s["dnA"].is_not_null().mean():.3f}, kept {keep.sum()} [{time.time() - t0:.0f}s]',
        flush=True,
    )
X = np.concatenate([a for a, _, _ in Xs])
y = np.concatenate([b for _, b, _ in Xs])
w = np.concatenate([c for _, _, c in Xs])
del Xs
nc = len(CTX)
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
mb = lgb.LGBMClassifier(**P).fit(X[~hold][:, :nc], y[~hold], sample_weight=w[~hold])


def ll(p, yy, ww):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-(ww * (yy * np.log(p) + (1 - yy) * np.log(1 - p))).sum() / ww.sum())


print(
    f'train rows {len(y)} | hold-out logloss: context only {ll(mb.predict_proba(X[hold][:, :nc])[:, 1], y[hold], w[hold]):.5f}, with f5 changes {ll(mf.predict_proba(X[hold])[:, 1], y[hold], w[hold]):.5f} | importance (gain): '
    + ', '.join(
        f'{n_}:{int(i)}'
        for i, n_ in sorted(zip(mf.booster_.feature_importance('gain') / 1e3, CTX + STEP), reverse=True)
    ),
    f'[{time.time() - t0:.0f}s]',
    flush=True,
)
lo = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
for part in ('val', 'test'):
    s = feats(sorted(glob.glob(f'{D}/{part}/impressions/*.parquet')), part)
    x = s.select(CTX + STEP).to_numpy().astype(np.float32)
    cn = s['dnA'].is_not_null().to_numpy()
    sc = np.where(cn, lo(mf.predict_proba(x)[:, 1]) - lo(mb.predict_proba(x[:, :nc])[:, 1]), 0.0)
    pl.DataFrame(
        {
            'feed_id': s['feed_id'].cast(pl.Int64),
            'item_id': s['item_id'].cast(pl.Int64),
            'score': sc.astype(np.float32),
            'cov_next': cn,
            'cov_prev': s['dp1'].is_not_null(),
        }
    ).write_parquet(f'analysis/cache/f5t2_{part}.parquet')
    print(
        f'{part}: rows {s.height}, later appearance >= 10 min {cn.mean():.3f}, layer sd on covered rows {sc[cn].std():.3f} [{time.time() - t0:.0f}s]',
        flush=True,
    )
