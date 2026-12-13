import polars as pl

KN = 5
ALLF = [
    'f5',
    'f4',
    'napp',
    'gA',
    'gB',
    'gL',
    'gp1',
    'gC',
    'gp2',
    'n24',
    'dnA',
    'dnB',
    'dnL',
    'dp1',
    'dnC',
    'dmx',
    'dmn',
    'dp2',
]
NCTX = 10


def footprint(e, world=None):
    key = (
        pl.col('item_id').cast(pl.Int64) * 16
        + pl.col('win').cast(pl.Int64) * 4
        + (pl.col(world).cast(pl.Int64) if world else 0)
    )
    s = e.with_columns(key.alias('key')).sort('key', 'ts', 'feed_id')
    cs = []
    for k in range(1, KN + 1):
        same = pl.col('key').shift(-k) == pl.col('key')
        cs += [
            pl.when(same).then(pl.col(c).shift(-k)).alias(f'{a}_n{k}')
            for c, a in (('f5', 'f5'), ('ts', 'ts'), ('user_id', 'u'))
        ]
    for k in (1, 2):
        same = pl.col('key').shift(k) == pl.col('key')
        cs += [
            pl.when(same).then(pl.col(c).shift(k)).alias(f'{a}_p{k}')
            for c, a in (('f5', 'f5'), ('ts', 'ts'), ('user_id', 'u'))
        ]
    s = s.with_columns(cs)
    g = s.group_by('key', maintain_order=True).agg(
        pl.col('f5').last().alias('f5_l'),
        pl.col('ts').last().alias('ts_l'),
        pl.col('user_id').last().alias('u_l'),
        pl.len().alias('napp'),
    )
    s = s.join(g, on='key', how='left')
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
    )
    drop = [c for c in s.columns if c[:3] in ('f5_', 'ts_', 'u_n', 'u_p', 'u_l')]
    return s.drop(drop + ['key'])
