import glob, sys, time, numpy as np, polars as pl, lightgbm as lgb

D = 'data'
t0 = time.time()
NG = int(sys.argv[1]) if len(sys.argv) > 1 else 12
KN = 5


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
    for k in range(1, KN + 1):
        cs += [
            pl.col('f5').shift(-k).over(G).alias(f'f5_n{k}'),
            pl.col('ts').shift(-k).over(G).alias(f'ts_n{k}'),
            pl.col('user_id').shift(-k).over(G).alias(f'u_n{k}'),
        ]
    for k in (1, 2):
        cs += [
            pl.col('f5').shift(k).over(G).alias(f'f5_p{k}'),
            pl.col('ts').shift(k).over(G).alias(f'ts_p{k}'),
            pl.col('user_id').shift(k).over(G).alias(f'u_p{k}'),
        ]
    cs += [
        pl.col('f5').last().over(G).alias('f5_l'),
        pl.col('ts').last().over(G).alias('ts_l'),
        pl.col('user_id').last().over(G).alias('u_l'),
        pl.len().over(G).alias('napp'),
    ]
    s = s.with_columns(cs)
    other = lambda u: (pl.col(u) != pl.col('user_id')) | (pl.col('user_id') == 0)
    NUL = pl.lit(None, dtype=pl.Float64)

    def first(thr, what):
        ex_ = NUL
        for k in range(KN, 0, -1):
            ok = (pl.col(f'ts_n{k}') - pl.col('ts') >= thr) & other(f'u_n{k}')
            ex_ = (
                pl.when(ok)
                .then(
                    (pl.col(f'f5_n{k}') - pl.col('f5')) if what == 'd' else (pl.col(f'ts_n{k}') - pl.col('ts')) / 3600
                )
                .otherwise(ex_)
            )
        return ex_

    dk = [
        pl.when((pl.col(f'ts_n{k}') - pl.col('ts') >= 600) & other(f'u_n{k}'))
        .then(pl.col(f'f5_n{k}') - pl.col('f5'))
        .otherwise(None)
        for k in range(1, KN + 1)
    ]
    okl = (pl.col('ts_l') - pl.col('ts') >= 600) & other('u_l')
    okp1 = (pl.col('ts_p1') < pl.col('ts')) & other('u_p1')
    okp2 = okp1 & (pl.col('ts_p2') < pl.col('ts_p1'))
    s = s.with_columns(
        first(600, 'd').alias('dnA'),
        first(600, 'g').alias('gA'),
        first(3600, 'd').alias('dnB'),
        first(3600, 'g').alias('gB'),
        first(21600, 'd').alias('dnC'),
        first(21600, 'g').alias('gC'),
        pl.when(okl).then(pl.col('f5_l') - pl.col('f5')).otherwise(None).alias('dnL'),
        pl.when(okl).then((pl.col('ts_l') - pl.col('ts')) / 3600).otherwise(None).alias('gL'),
        pl.max_horizontal(dk).alias('dmx'),
        pl.min_horizontal(dk).alias('dmn'),
        pl.sum_horizontal(
            [((pl.col(f'ts_n{k}') - pl.col('ts')) <= 86400).fill_null(False).cast(pl.Int8) for k in range(1, KN + 1)]
        ).alias('n24'),
        pl.when(okp1).then(pl.col('f5') - pl.col('f5_p1')).otherwise(None).alias('dp1'),
        pl.when(okp1).then((pl.col('ts') - pl.col('ts_p1')) / 3600).otherwise(None).alias('gp1'),
        pl.when(okp2).then(pl.col('f5_p1') - pl.col('f5_p2')).otherwise(None).alias('dp2'),
        pl.when(okp2).then((pl.col('ts_p1') - pl.col('ts_p2')) / 3600).otherwise(None).alias('gp2'),
    ).sort('r')
    return s


CTX2 = ['f5', 'f4', 'napp', 'gA', 'gB', 'gL', 'gp1']
STEP2 = ['dnA', 'dnB', 'dnL', 'dp1']
CTX3 = CTX2 + ['gC', 'gp2', 'n24']
STEP3 = STEP2 + ['dnC', 'dmx', 'dmn', 'dp2']
ALLF = CTX3 + STEP3
ix = lambda names: [ALLF.index(c) for c in names]
tf = sorted(glob.glob(D + '/train/impressions/*.parquet'))
rng = np.random.default_rng(0)
perm = rng.permutation(len(tf))
Xs = []
for g in range(NG):
    s = feats([tf[i] for i in perm[g * 17 : (g + 1) * 17]], 'train').filter(pl.col('dnA').is_not_null())
    Xs.append(
        (
            s.select(ALLF).to_numpy().astype(np.float32),
            s['target'].to_numpy().astype(np.int8),
            np.full(s.height, g, np.int8),
        )
    )
    print(f'group {g}: covered rows {s.height}, CTR {s["target"].mean():.4f} [{time.time() - t0:.0f}s]', flush=True)
X = np.concatenate([a for a, _, _ in Xs])
y = np.concatenate([b for _, b, _ in Xs])
gid = np.concatenate([c for _, _, c in Xs])
del Xs
hold = gid >= NG - 2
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
    n_estimators=500,
)


def ll(p, yy):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-(yy * np.log(p) + (1 - yy) * np.log(1 - p)).mean())


def fit(cols, seeds):
    return [lgb.LGBMClassifier(**P, random_state=sd).fit(X[~hold][:, ix(cols)], y[~hold]) for sd in seeds]


def pred(ms, A, cols):
    return np.mean([m.predict_proba(A[:, ix(cols)])[:, 1] for m in ms], 0)


M = {
    'ctx2': fit(CTX2, [0]),
    'full2': fit(CTX2 + STEP2, [0, 1, 2]),
    'ctx3': fit(CTX3, [0]),
    'full3': fit(CTX3 + STEP3, [0, 1, 2]),
}
print(
    f'models fitted on {int((~hold).sum())} rows, hold-out rows {int(hold.sum())} [{time.time() - t0:.0f}s]', flush=True
)
C = {'ctx2': CTX2, 'full2': CTX2 + STEP2, 'ctx3': CTX3, 'full3': CTX3 + STEP3}
L = {k: ll(pred(M[k], X[hold], C[k]), y[hold]) for k in M}
print(
    f'HOLD-OUT GROUPS logloss: context T2 {L["ctx2"]:.5f} -> full T2 {L["full2"]:.5f} (gain {L["ctx2"] - L["full2"]:.5f}) | context T3 {L["ctx3"]:.5f} -> full T3 {L["full3"]:.5f} (gain {L["ctx3"] - L["full3"]:.5f}) | full T3 vs full T2: {L["full2"] - L["full3"]:+.5f} | constant-rate logloss {ll(np.full(int(hold.sum()), y[~hold].mean()), y[hold]):.5f}'
)
print(
    'importance T3 (gain): '
    + ', '.join(
        f'{n_}:{int(i)}'
        for i, n_ in sorted(zip(M['full3'][0].booster_.feature_importance('gain') / 1e3, CTX3 + STEP3), reverse=True)
    ),
    flush=True,
)
lo = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
for part in ('val', 'test'):
    s = feats(sorted(glob.glob(f'{D}/{part}/impressions/*.parquet')), part)
    x = s.select(ALLF).to_numpy().astype(np.float32)
    cn = s['dnA'].is_not_null().to_numpy()
    for tag, a, b in (('f5t3', 'full3', 'ctx3'), ('f5t2b', 'full2', 'ctx2')):
        sc = np.zeros(s.height)
        sc[cn] = lo(pred(M[a], x[cn], C[a])) - lo(pred(M[b], x[cn], C[b]))
        pl.DataFrame(
            {
                'feed_id': s['feed_id'].cast(pl.Int64),
                'item_id': s['item_id'].cast(pl.Int64),
                'score': sc.astype(np.float32),
                'cov_next': cn,
                'cov_prev': s['dp1'].is_not_null(),
            }
        ).write_parquet(f'analysis/cache/{tag}_{part}.parquet')
        print(
            f'{part} {tag}: covered {cn.mean():.3f}, layer mean {sc[cn].mean():+.3f} sd {sc[cn].std():.3f} [{time.time() - t0:.0f}s]',
            flush=True,
        )
