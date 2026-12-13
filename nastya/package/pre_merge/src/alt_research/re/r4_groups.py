import numpy as np, polars as pl, sys

sys.path.insert(0, 'analysis')
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
C = ROOT / 'analysis/cache'
cols = ['feed_id', 'timestamp', 'item_id', 'category_id', 'f1', 'f2', 'f3', 'f4', 'f5']
v = pl.concat([pl.read_parquet(str(ROOT / f'data/{p}/impressions/*.parquet'), columns=cols) for p in ['val', 'test']])
e = v.explode(cols[2:])
F1LO = e['f1'].min()

for c, cond in [('f1', pl.col('f1') > F1LO), ('f2', pl.col('f2') > 0)]:
    multi = e.group_by('item_id').len().filter(pl.col('len') >= 2).select('item_id')
    s = e.join(multi, on='item_id').select('feed_id', 'item_id', c, cond.alias('ok'))
    pr = s.join(s, on='feed_id', suffix='_b').filter(pl.col('item_id') < pl.col('item_id_b'))
    pr = pr.with_columns((pl.col(c) == pl.col(c + '_b')).alias('eq'), (pl.col('ok') & pl.col('ok_b')).alias('both'))
    k = (
        pr.filter(pl.col('both'))
        .group_by('item_id', 'item_id_b')
        .agg(pl.len().alias('n'), pl.col('eq').sum().alias('ne'))
        .filter(pl.col('n') >= 2)
    )
    print(
        f'{c}: item pairs seen together in >=2 feeds (both non-floor): {k.height}; always equal {(k["ne"] == k["n"]).mean():.4f}, never equal {(k["ne"] == 0).mean():.4f}, mixed {((k["ne"] > 0) & (k["ne"] < k["n"])).mean():.4f}'
    )

a = np.load(C / 'f4_knots_age_s.npy')
NB = 64
x = e['f4'].to_numpy().astype(np.float64)
u = np.clip(x * NB, 1, NB - 1 - 1e-9)
k_ = np.floor(u).astype(int)
age_h = (a[k_ - 1] + (u - k_) * (a[k_] - a[k_ - 1])) / 3600
f5 = e['f5'].to_numpy()
print("f5 by item age: (share ==0 'no data' | share at floor 1/62 | share at ceil | median of the rest)")
for lo, hi in [(0, 1), (1, 6), (6, 24), (24, 72), (72, 720), (720, 1e9)]:
    m = (age_h >= lo) & (age_h < hi)
    r = f5[m]
    mid = r[(r > 1 / 62 + 1e-6) & (r < 61 / 62 - 1e-6)]
    print(
        f'   age {lo}-{hi} h: n {m.sum():8d} | zero {np.mean(r == 0):.3f} | floor {np.mean(np.abs(r - 1 / 62) < 1e-6):.3f} | ceil {np.mean(r > 61 / 62 - 1e-6):.3f} | median mid {np.median(mid) if len(mid) else float("nan"):.3f}'
    )

uv = (
    e.filter((pl.col('f5') > 1 / 62 + 1e-6) & (pl.col('f5') < 61 / 62 - 1e-6))
    .group_by('f5')
    .agg(pl.col('item_id').n_unique().alias('ni'))
    .sort('ni', descending=True)
)
print(
    'f5 mid-range: distinct values',
    uv.height,
    '| values shared by >=5 items:',
    (uv['ni'] >= 5).sum(),
    'covering items',
    uv.filter(pl.col('ni') >= 5)['ni'].sum(),
    '| top:',
    uv.head(8).rows(),
)

import p3_resid as R

ev = R.e.select('feed_id', 'item_id', 'category_id', 'f1', 'f2', 'f3', 'f5')
ev = ev.with_columns(
    pl.len().over('feed_id').alias('M'),
    pl.len().over('feed_id', 'f1').alias('f1g'),
    pl.len().over('feed_id', 'f2').alias('f2g'),
    pl.len().over('feed_id', 'category_id').alias('cg'),
    pl.col('f1').rank('dense', descending=True).over('feed_id', 'category_id').alias('f1rk_cat'),
    pl.col('f1').n_unique().over('feed_id', 'category_id').alias('f1n_cat'),
)
md = ev.filter(pl.col('f2') > 0).group_by('feed_id').agg(pl.col('f2').mode().first().alias('f2mode'))
ev = ev.join(md, on='feed_id', how='left')
t = R.t
bc = t.mean()
f1 = ev['f1'].to_numpy()
f1g = ev['f1g'].to_numpy()
tie = (f1 > F1LO) & (f1g >= 2)
home = (ev['f2'].to_numpy() == ev['f2mode'].to_numpy()) & (ev['f2'].to_numpy() > 0)
z2 = ev['f2'].to_numpy() == 0
print(
    f'val: f1 tie rows {tie.mean():.4f} CTR lift {t[tie].mean() / bc:.2f} | f1 floor {np.mean(f1 <= F1LO):.4f} lift {t[f1 <= F1LO].mean() / bc:.2f} | f2 home {home.mean():.4f} lift {t[home].mean() / bc:.2f} | f2 zero {z2.mean():.4f} lift {t[z2].mean() / bc:.2f}'
)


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


M = ev['M'].to_numpy()
feats = {
    'f1_tie': tie.astype(float),
    'f1_tie_logsize': np.where(tie, np.log(f1g), 0.0),
    'f1_floor': (f1 <= F1LO).astype(float),
    'f2_home': home.astype(float),
    'f2_zero': z2.astype(float),
    'f2_group_share': ev['f2g'].to_numpy() / M,
    'cat_share': ev['cg'].to_numpy() / M,
    'f1_rank_in_cat': -np.log(ev['f1rk_cat'].to_numpy()),
    'f1_top_in_cat': (ev['f1rk_cat'].to_numpy() == 1).astype(float),
}
for nm, f in feats.items():
    for sg in (1, -1):
        m, pos, bw, bg = honest(sg * f)
        if sg == 1 or m > 0:
            print(
                f'{"+" if sg > 0 else "-"}{nm:16s} | in-sample w {bw} {bg:+.5f} | HONEST {m:+.5f} ({pos}/6)', flush=True
            )
