import sys

sys.path.insert(0, 're')
from stackjudge import *

tr = (
    pl.read_parquet('analysis/cache/train_feeds_valtest_users.parquet')
    .select('user_id', pl.col('timestamp').alias('ts_tr'), 'item_id', 'target', 'pos')
    .explode(['item_id', 'target', 'pos'])
)
past = tr.group_by('user_id', 'item_id').agg(
    pl.len().alias('n_shown'),
    pl.col('target').sum().alias('n_clk'),
    pl.col('ts_tr').max().alias('last_ts'),
    pl.col('pos').min().alias('best_pos'),
)
vu = f.select(pl.col('feed_id').cast(pl.Int64), pl.col('user_id').cast(pl.Int32), 'timestamp')
row = (
    e.with_row_index('_r')
    .select('_r', pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int32))
    .join(vu, on='feed_id')
    .join(past, on=['user_id', 'item_id'], how='left')
    .sort('_r')
)
row = row.with_columns(
    pl.when(pl.col('last_ts') < pl.col('timestamp')).then(pl.col('n_shown')).otherwise(0).fill_null(0).alias('shown'),
    pl.when(pl.col('last_ts') < pl.col('timestamp')).then(pl.col('n_clk')).otherwise(0).fill_null(0).alias('clk'),
)
sh = row['shown'].to_numpy()
ck = row['clk'].to_numpy()
kr = keep[code]
has_tr = np.isin(uid, tr['user_id'].unique().to_numpy()) & (uid != 0)
print(
    f"scored val feeds whose user has train feeds: {has_tr[keep].mean():.1%}; candidate rows re-shown (seen in user's train feeds): {(sh[kr] > 0).mean():.2%} of all scored rows, {(sh[kr & has_tr[code]] > 0).mean():.2%} of rows of covered feeds"
)
fm = np.bincount(code, t, minlength=n) / cnt
for nm, m in [
    ('re-shown, skipped before', (sh > 0) & (ck == 0)),
    ('re-shown, clicked before', ck > 0),
    ('not re-shown (covered feeds)', (sh == 0) & has_tr[code]),
]:
    m = m & kr
    print(
        f'  {nm:32s} rows {m.sum():8d} | CTR {t[m].mean():.4f} | feed-mean CTR of the same rows {fm[code][m].mean():.4f} | lift {t[m].mean() / fm[code][m].mean():.2f}'
    )
for k in (1, 2, 3):
    m = kr & (sh == k) & (ck == 0)
    print(f'  skipped exactly {k}x before: rows {m.sum()}, lift {t[m].mean() / max(fm[code][m].mean(), 1e-9):.2f}')
m = kr & (sh >= 4) & (ck == 0)
print(f'  skipped >=4x before: rows {m.sum()}, lift {t[m].mean() / max(fm[code][m].mean(), 1e-9):.2f}')

j10 = member(H + 'e10_results/x/e5j_e10_s80_{}.parquet')
e11j = member(H + 'e11_results/x/e5j_e11_s82_{}.parquet')
LONG = (Mf[code] > 120).astype(float)
S = {rg: A[rg] + 0.05 * j10[rg] + 0.2 * LONG * e11j[rg] for rg in RG}
N10 = {rg: ndcg(S[rg]) for rg in RG}
zS = zf(S['pub'])
m = kr & (sh > 0) & (ck == 0)
print(
    f'  alt10 within-feed z of re-shown-skipped rows: mean {zS[m].mean():+.3f} (clicked rows {zS[kr & (t > 0)].mean():+.3f})'
)

bins = np.digitize(zS, [-1, 0, 1, 2])
for b in range(5):
    mb = kr & (bins == b)
    a_ = mb & (sh > 0) & (ck == 0)
    o_ = mb & (sh == 0) & has_tr[code]
    if a_.sum() > 200:
        print(
            f'    alt10 z bin {b}: CTR re-shown-skipped {t[a_].mean():.4f} (n {a_.sum()}) vs not-re-shown {t[o_].mean():.4f} (n {o_.sum()})'
        )
var = {}
for nm, x in [
    ('skip', -((sh > 0) & (ck == 0)).astype(float)),
    ('logskip', -np.log1p(sh * (ck == 0))),
    ('clk', (ck > 0).astype(float)),
]:
    for w in (0.05, 0.1, 0.2, 0.3, 0.5):
        var[f'{nm}@{w}'] = {rg: ndcg(S[rg] + w * x) - N10[rg] for rg in RG}
best = sorted(var, key=lambda k: -min(wm(var[k]['pub'], 'pub'), wm(var[k]['priv'], 'priv')))[:6]
for k in best:
    print(f'  {k:12s} {fmt(summary(var[k]))}')
h, picks = honest(var)
print('  honest class:', {rg: (round(h[rg][0], 5), h[rg][1]) for rg in RG}, picks)
