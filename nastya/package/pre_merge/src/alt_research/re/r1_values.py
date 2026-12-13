import numpy as np, polars as pl
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
pl.Config.set_tbl_rows(40)
pl.Config.set_tbl_cols(12)
pl.Config.set_tbl_width_chars(180)
cols = ['feed_id', 'timestamp', 'user_id', 'item_id', 'category_id', 'f1', 'f2', 'f3', 'f4', 'f5']
v = pl.concat(
    [
        pl.read_parquet(str(ROOT / f'data/{p}/impressions/*.parquet'), columns=cols).with_columns(
            pl.lit(p).alias('part')
        )
        for p in ['val', 'test']
    ]
)
e = v.explode(['item_id', 'category_id', 'f1', 'f2', 'f3', 'f4', 'f5'])
print('rows', e.height)
for c in ['f1', 'f2', 'f3', 'f4', 'f5']:
    x = e[c].to_numpy()
    u, cnt = np.unique(x, return_counts=True)
    o = np.argsort(-cnt)[:6]
    lo, hi = x.min(), x.max()
    nb = [n for n in range(8, 257) if abs(lo * n - round(lo * n)) < 1e-4 and abs(hi * n - round(hi * n)) < 1e-4][:4]
    print(
        f'{c}: min {lo:.7f} max {hi:.7f} distinct {len(u)} | bins-candidates {nb} | top values '
        + ' '.join(f'{u[i]:.6f}:{cnt[i] / len(x):.3f}' for i in o)
    )

    if nb:
        n = nb[0]
        fr = x * n - np.floor(x * n)
        print(
            f'    share exactly on k/{n} lattice: {(np.minimum(fr, 1 - fr) < 1e-5).mean():.4f}; frac-part quantiles {np.quantile(fr, [0.1, 0.25, 0.5, 0.75, 0.9]).round(3)}'
        )

g = e.group_by('feed_id').agg(
    pl.len().alias('M'), *[pl.col(c).n_unique().alias('n_' + c) for c in ['f1', 'f2', 'f3', 'f4', 'f5', 'category_id']]
)
print(
    'per-feed distinct counts (mean): ',
    {c: round(g['n_' + c].mean(), 2) for c in ['f1', 'f2', 'f3', 'f4', 'f5', 'category_id']},
    'M mean',
    round(g['M'].mean(), 1),
)
fc = e.group_by('feed_id', 'category_id').agg(
    pl.len().alias('m'),
    pl.col('f3').n_unique().alias('n3'),
    pl.col('f1').n_unique().alias('n1'),
    pl.col('f2').n_unique().alias('n2'),
)
print(
    '(feed,cat) groups:',
    fc.height,
    'f3 constant share',
    (fc['n3'] == 1).mean(),
    '| f1 distinct per group mean',
    fc['n1'].mean(),
    '| groups m>=5: f1 distinct/m',
    (fc.filter(pl.col('m') >= 5)['n1'] / fc.filter(pl.col('m') >= 5)['m']).mean(),
)

f1g = (
    e.filter(pl.col('f1') > e['f1'].min())
    .group_by('feed_id', 'f1')
    .agg(pl.len().alias('m'), pl.col('category_id').n_unique().alias('ncat'), pl.col('f3').n_unique().alias('n3'))
)
print(
    'f1-groups (non-floor): n',
    f1g.height,
    'size>=2 share',
    (f1g['m'] >= 2).mean(),
    'rows in size>=2',
    f1g.filter(pl.col('m') >= 2)['m'].sum() / e.height,
    '| single-category share among size>=2',
    (f1g.filter(pl.col('m') >= 2)['ncat'] == 1).mean(),
)
f2g = (
    e.filter(pl.col('f2') > 0)
    .group_by('feed_id', 'f2')
    .agg(pl.len().alias('m'), pl.col('category_id').n_unique().alias('ncat'))
)
print(
    'f2-groups (non-zero): per feed',
    f2g.group_by('feed_id').len()['len'].mean(),
    'largest-group share of feed',
    (
        f2g.group_by('feed_id').agg(pl.col('m').max())['m']
        / g.sort('feed_id').join(f2g.select('feed_id').unique(), on='feed_id')['M'].mean()
    ).mean()
    if False
    else '',
)
big = (
    f2g.group_by('feed_id')
    .agg(pl.col('m').max().alias('mx'), pl.col('m').sum().alias('nz'), pl.len().alias('k'))
    .join(g.select('feed_id', 'M'), on='feed_id')
)
print(
    '   f2: zero share',
    1 - (big['nz'] / big['M']).mean(),
    '| home(mode) share of feed',
    (big['mx'] / big['M']).mean(),
    '| distinct nonzero values per feed',
    big['k'].mean(),
)

it = (
    e.group_by('item_id')
    .agg(
        pl.len().alias('n'),
        *[pl.col(c).n_unique().alias('n_' + c) for c in ['f1', 'f2', 'f3', 'f4', 'f5', 'category_id']],
    )
    .filter(pl.col('n') >= 2)
)
print(
    'items in >=2 rows:',
    it.height,
    ' share with constant value across rows: ',
    {c: round((it['n_' + c] == 1).mean(), 3) for c in ['f1', 'f2', 'f3', 'f4', 'f5', 'category_id']},
)
