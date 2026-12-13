import sys, numpy as np, polars as pl

d = (
    pl.read_parquet(sys.argv[1])
    .with_columns(pl.col('feed_id').cast(pl.Int32))
    .join(pl.read_parquet(sys.argv[2]).with_columns(pl.col('feed_id').cast(pl.Int32)), on='feed_id', how='left')
)
print(
    'feeds',
    d.height,
    '| corr(rho_order, p) =',
    round(float(np.corrcoef(d['rho_order'].to_numpy(), d['p'].to_numpy())[0, 1]), 3),
)
for lo, hi in [(5, 10), (10, 20), (20, 40), (40, 80), (80, 160), (160, 301)]:
    x = d.filter((pl.col('M') >= lo) & (pl.col('M') < hi))
    r = x['rho_order'].to_numpy()
    se = 1 / np.sqrt(np.maximum(x['M'].to_numpy() - 1, 1))
    zz = r / se
    h, _ = np.histogram(r, bins=np.linspace(-0.6, 1.0, 17))
    q = np.quantile(r, [0.05, 0.25, 0.5, 0.75, 0.95])
    print(
        f'\nM {lo}-{hi}: feeds {x.height} | rho_order quantiles 5/25/50/75/95: '
        + ' '.join(f'{v:+.2f}' for v in q)
        + f' | share |z| < 2: {(np.abs(zz) < 2).mean():.3f} (a pure shuffle gives 0.954 of ITS feeds here) | mean p: {x["p"].mean():.3f}'
    )
    print('   histogram of rho_order, bins of 0.1 from -0.6 to 1.0: ' + ' '.join(str(v) for v in h))
    for nm, sel in [('z < 1', zz < 1), ('1 <= z < 3', (zz >= 1) & (zz < 3)), ('z >= 3', zz >= 3)]:
        y = x.filter(pl.Series(sel))
        c = y.filter(pl.col('clicks') > 0)
        if c.height == 0:
            continue
        print(
            f'   {nm:12s} share {sel.mean():.3f} | mean p {y["p"].mean():.3f} | feeds with click {c.height / max(y.height, 1):.3f} | mean relative position of the click {c["click_relpos"].mean():.3f} | rho(score, pos) {y["rho_score"].mean():+.3f}'
        )
