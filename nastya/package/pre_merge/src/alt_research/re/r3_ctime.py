import numpy as np, polars as pl, sys

sys.path.insert(0, 'analysis')
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
C = ROOT / 'analysis/cache'
pl.Config.set_tbl_rows(30)
pl.Config.set_tbl_cols(12)
pl.Config.set_tbl_width_chars(180)
a = np.load(C / 'f4_knots_age_s.npy')
NB = 64


def age(x):
    u = np.clip(x.astype(np.float64) * NB, 1, NB - 1 - 1e-9)
    k = np.floor(u).astype(int)
    return a[k - 1] + (u - k) * (a[k] - a[k - 1])


cols = ['feed_id', 'timestamp', 'user_id', 'item_id', 'category_id', 'f2', 'f4', 'history__item_id']
v = pl.concat(
    [
        pl.read_parquet(
            str(ROOT / f'data/{p}/impressions/*.parquet'), columns=cols + (['target'] if p == 'val' else [])
        ).with_columns(pl.lit(p).alias('part'))
        if p == 'val'
        else pl.read_parquet(str(ROOT / f'data/{p}/impressions/*.parquet'), columns=cols).with_columns(
            pl.lit(None, dtype=pl.List(pl.Int8)).alias('target'), pl.lit(p).alias('part')
        )
        for p in ['val', 'test']
    ],
    how='diagonal',
)
e = v.select('feed_id', 'timestamp', 'part', 'item_id', 'category_id', 'f2', 'f4').explode(
    ['item_id', 'category_id', 'f2', 'f4']
)
x = e['f4'].to_numpy()
inside = (x > 1 / NB) & (x < (NB - 1) / NB)
e = e.with_columns(pl.Series('age', age(x)), pl.Series('inside', inside)).with_columns(
    (pl.col('timestamp') - pl.col('age')).alias('c')
)
print(
    'rows',
    e.height,
    'inside-range share',
    inside.mean(),
    '| floor share',
    (x <= 1 / NB).mean(),
    'ceil share',
    (x >= (NB - 1) / NB).mean(),
)
it = (
    e.filter(pl.col('inside'))
    .group_by('item_id')
    .agg(
        pl.col('c').median().alias('c'),
        pl.col('c').std().alias('c_sd'),
        pl.len().alias('n'),
        pl.col('age').min().alias('age_min'),
    )
)
print(
    'items with creation time:',
    it.height,
    '| c spread across sightings (n>=2): median sd',
    it.filter(pl.col('n') >= 2)['c_sd'].median(),
    'q95',
    it.filter(pl.col('n') >= 2)['c_sd'].quantile(0.95),
)
it.select('item_id', 'c').write_parquet(C / 'item_ctime_valtest.parquet')
print('corr(item_id, creation time):', np.corrcoef(it['item_id'].to_numpy().astype(float), it['c'].to_numpy())[0, 1])

h = (
    v.select('feed_id', 'timestamp', 'part', pl.col('history__item_id').alias('item_id'))
    .with_columns(pl.int_ranges(0, pl.col('item_id').list.len()).alias('hp'))
    .explode(['item_id', 'hp'])
    .drop_nulls()
)
hj = h.join(it.select('item_id', 'c'), on='item_id')
print('history events with known creation time:', hj.height, 'of', h.height, f'({hj.height / h.height:.3f})')
late = hj.with_columns((pl.col('c') - pl.col('timestamp')).alias('d'))
for thr in [0, 600, 3600, 86400]:
    print(
        f'   history items created > feed_ts + {thr}s: {(late["d"] > thr).sum()} events in {late.filter(pl.col("d") > thr)["feed_id"].n_unique()} feeds'
    )
print(
    '   youngest history items: quantiles of (feed_ts - c) in hours:',
    np.quantile(-late['d'].to_numpy() / 3600, [0, 0.001, 0.01, 0.05, 0.5]).round(2),
    '| among hp=0 (latest event):',
    np.quantile(-late.filter(pl.col('hp') == 0)['d'].to_numpy() / 3600, [0, 0.01, 0.05, 0.5]).round(2),
)

ec = (
    e.filter(pl.col('inside'))
    .sort('feed_id', 'c')
    .with_columns(
        (pl.col('c') - pl.col('c').shift(1).over('feed_id')).alias('gap_prev'),
        (pl.col('c').shift(-1).over('feed_id') - pl.col('c')).alias('gap_next'),
        (pl.col('category_id') == pl.col('category_id').shift(1).over('feed_id')).alias('same_cat_prev'),
        (pl.col('f2') == pl.col('f2').shift(1).over('feed_id')).alias('same_f2_prev'),
    )
)
for W in [2, 10, 60, 600, 3600]:
    m = ec.filter(pl.col('gap_prev') < W)
    print(
        f'   within-feed neighbours created < {W}s apart: {m.height} rows ({m.height / ec.height:.4f}), same category {m["same_cat_prev"].mean():.3f}, same f2 {m["same_f2_prev"].mean():.3f}'
    )
print(
    '   baseline same-category for random within-feed neighbours:',
    ec['same_cat_prev'].mean(),
    'same f2:',
    ec['same_f2_prev'].mean(),
)
ec = ec.with_columns(
    pl.min_horizontal(pl.col('gap_prev').fill_null(1e12), pl.col('gap_next').fill_null(1e12)).alias('gap')
)

hc = hj.select('feed_id', pl.col('c').alias('ch')).sort('ch')
cc = ec.select('feed_id', 'item_id', 'c').sort('c')
j = cc.join_asof(hc, left_on='c', right_on='ch', by='feed_id', strategy='nearest').with_columns(
    (pl.col('c') - pl.col('ch')).abs().alias('hgap')
)
ec = ec.join(j.select('feed_id', 'item_id', 'hgap'), on=['feed_id', 'item_id'], how='left')

import p3_resid as R

ev = R.e.select('feed_id', 'item_id', 'target').join(
    ec.select('feed_id', 'item_id', 'gap', 'hgap', 'age', 'c'), on=['feed_id', 'item_id'], how='left'
)
t = ev['target'].to_numpy()
base_ctr = t.mean()
print('val base CTR', round(base_ctr, 5))
for nm, col, edges in [
    ('gap to nearest candidate', 'gap', [2, 10, 60, 600, 3600, 86400]),
    ('gap to nearest history item', 'hgap', [2, 10, 60, 600, 3600, 86400]),
]:
    g = ev[col].to_numpy()
    prev = 0
    print(nm)
    for ed in edges:
        m = (g >= prev) & (g < ed)
        print(
            f'   [{prev},{ed}) s: rows {m.sum():7d} ({m.mean():.4f}) CTR {t[m].mean() if m.sum() else float("nan"):.4f} lift {t[m].mean() / base_ctr if m.sum() else float("nan"):.2f}'
        )
        prev = ed


def honest(vv, grid=(0.02, 0.05, 0.1, 0.2, 0.3, 0.5)):
    g = {w: R.ndcg(R.zb + w * vv) - R.nb for w in grid}
    reads = []
    for s in range(3):
        uu = np.unique(R.ukey)
        side = dict(zip(uu, np.random.default_rng(100 + s).random(len(uu)) < 0.5))
        hh = np.array([side[u] for u in R.ukey])
        for sd in (hh, ~hh):
            w = max(grid, key=lambda w_: g[w_][R.keep & sd].mean())
            reads.append(g[w][R.keep & ~sd].mean())
    bw = max(grid, key=lambda w_: g[w_][R.keep].mean())
    return np.mean(reads), sum(r > 0 for r in reads), bw, g[bw][R.keep].mean()


gap = np.nan_to_num(ev['gap'].to_numpy(), nan=1e12)
hg = np.nan_to_num(ev['hgap'].to_numpy(), nan=1e12)
for nm, f in [
    ('batch<60s', (gap < 60).astype(float)),
    ('-batch<60s', -(gap < 60).astype(float)),
    ('batch<3600s', (gap < 3600).astype(float)),
    ('-batch<3600s', -(gap < 3600).astype(float)),
    ('hist<60s', (hg < 60).astype(float)),
    ('hist<3600s', (hg < 3600).astype(float)),
    ('hist<1d', (hg < 86400).astype(float)),
    ('-log hgap', -np.log1p(np.minimum(hg, 1e7))),
]:
    m, pos, bw, bg = honest(f)
    print(f'{nm:14s} cover {np.mean(f != 0):.4f} | in-sample w {bw} {bg:+.5f} | HONEST {m:+.5f} ({pos}/6)', flush=True)
