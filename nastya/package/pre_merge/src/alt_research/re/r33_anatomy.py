import sys

sys.path.insert(0, 're')
from stackjudge import *

rg = 'pub'
w = W[rg]
j10 = member(H + 'e10_results/x/e5j_e10_s80_{}.parquet')
e11j = member(H + 'e11_results/x/e5j_e11_s82_{}.parquet')
Mr = Mf[code]
LONG = (Mr > 120).astype(float)
S = A[rg] + 0.05 * j10[rg] + 0.2 * LONG * e11j[rg]
nd = ndcg(S)
e8 = member(H + 'e8_results_2026-11-24/x/e5_e8_s80_{}.parquet')[rg]
e9j = member(H + 'e9_results_2026-11-24/x/e5j_e9_s29_{}.parquet')[rg]
n8 = ndcg(e8)
n9j = ndcg(e9j)
nr = ndcg(np.random.default_rng(5).random(len(code)))
cat = v.select('feed_id', 'category_id' if 'category_id' in v.columns else 'item_id').columns
vv = pl.concat(
    [
        pl.read_parquet(x, columns=['feed_id', 'category_id', 'history__category_id', 'history__item_id'])
        for x in sorted(glob.glob('data/val/impressions/*.parquet'))
    ]
).sort('feed_id')
cats = vv.select('feed_id', 'category_id').explode('category_id')['category_id'].to_numpy()
hl = vv.select(pl.col('history__item_id').list.len().alias('L'))['L'].to_numpy()
hc = vv.select('feed_id', pl.col('history__category_id').alias('hc')).explode('hc').drop_nulls().unique()
inhist = (
    e.select('feed_id')
    .with_columns(pl.Series('c', cats))
    .with_row_index('_r')
    .join(hc.rename({'hc': 'c'}).with_columns(pl.lit(1).alias('h')), on=['feed_id', 'c'], how='left')
    .sort('_r')['h']
    .fill_null(0)
    .to_numpy()
)
c = pl.read_parquet(PER.format('val'), columns=['feed_id', 'item_id', 'cold_train']).select(
    pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), pl.col('cold_train').cast(pl.Float64)
)
cold = K.join(c, on=['feed_id', 'item_id'], how='left').sort('_r')['cold_train'].fill_null(0).to_numpy()
pos = t > 0
has = keep & (npos > 0)
o = np.lexsort((tie, -S, code))
rk = np.empty(len(code), int)
rk[o] = np.arange(len(code)) - start[code[o]]
best = np.full(n, 10**6)
np.minimum.at(best, code[pos], rk[pos])
bpos_row = np.full(n, -1)
for i in np.flatnonzero(pos):
    if rk[i] == best[code[i]]:
        bpos_row[code[i]] = i
loss = (1 - nd) * w
L = loss[has].sum()


def seg(name, m):
    m = m & has
    print(
        f'  {name:38s} feeds {m.sum() / has.sum():6.1%} | share of loss {loss[m].sum() / L:6.1%} | alt10 {wm(nd, rg, m):.4f} | e8 {wm(n8, rg, m):.4f} | e9j {wm(n9j, rg, m):.4f} | random {wm(nr, rg, m):.4f}'
    )


print(f'scored feeds with a click: {has.sum()}; alt10 pub-weighted NDCG {wm(nd, rg):.5f}')
print('== by feed length')
[seg(f'M {a}-{b}', (Mf > a) & (Mf <= b)) for a, b in ((0, 30), (30, 60), (60, 120), (120, 200), (200, 400))]
bp = bpos_row
pc = np.where(bp >= 0, cold[np.maximum(bp, 0)], 0) > 0
ph = np.where(bp >= 0, inhist[np.maximum(bp, 0)], 0) > 0
print('== by the best-ranked clicked item')
seg('clicked item train-cold', pc)
seg('clicked item warm', ~pc)
seg('its category in history', ph)
seg('its category NOT in history', ~ph)
print('== by history length')
[seg(f'history {a}-{b}', (hl > a) & (hl <= b)) for a, b in ((-1, 0), (0, 20), (20, 100), (100, 255), (255, 300))]
print('== by number of clicks')
seg('1 click', npos == 1)
seg('2+ clicks', npos >= 2)

above_same = np.zeros(n)
above_other = np.zeros(n)
above_cold = np.zeros(n)
above_hist = np.zeros(n)
neg = ~pos
fb = bp[code]
okr = (fb >= 0) & neg & (rk < best[code])
same = okr & (cats == cats[np.maximum(fb, 0)])
above_same = np.bincount(code, same, minlength=n)
above_all = np.bincount(code, okr, minlength=n)
above_cold = np.bincount(code, okr & (cold > 0), minlength=n)
m = has & (above_all > 0)
print(
    f'== negatives above the best click (feeds with any: {m.sum() / has.sum():.1%}): same category {above_same[m].sum() / above_all[m].sum():.1%}, train-cold {above_cold[m].sum() / above_all[m].sum():.1%}; mean count {above_all[has].mean():.1f}'
)
print(
    f'   best click at rank 1: {(best[has] == 0).mean():.1%}; in top 5: {(best[has] < 5).mean():.1%}; median rank {np.median(best[has]):.0f}; median M {np.median(Mf[has]):.0f}'
)
print(
    f'   share of candidates train-cold overall {cold.mean():.1%}; among clicked {cold[pos].mean():.1%}; same-category share of candidates around the click {np.mean([0]):.0f}'
)

orc = np.maximum(np.maximum(nd, n8), n9j)
print(
    f'== oracle max(alt10, e8, e9j) per feed {wm(orc, rg):.5f} (+{wm(orc - nd, rg):.5f}); feeds where e8 beats alt10 by > 0.1: {np.mean((n8 - nd)[has] > 0.1):.1%}, alt10 beats e8 by > 0.1: {np.mean((nd - n8)[has] > 0.1):.1%}'
)
