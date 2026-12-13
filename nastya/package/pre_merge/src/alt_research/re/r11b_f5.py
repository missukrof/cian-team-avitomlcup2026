import glob, numpy as np, polars as pl

D = 'data'
FC = ['f1', 'f2', 'f3', 'f4', 'f5']
v = pl.concat(
    [
        pl.read_parquet(f, columns=['feed_id', 'user_id', 'timestamp', 'item_id', 'target'] + FC)
        for f in sorted(glob.glob(D + '/val/impressions/*.parquet'))
    ]
)
e = v.explode('item_id', 'target', *FC).with_columns(
    pl.col('timestamp').cast(pl.Int64).alias('ts'), pl.int_range(pl.len()).alias('r')
)
print(
    'val candidate rows',
    e.height,
    '| distinct items',
    e['item_id'].n_unique(),
    '| items seen in >= 2 feeds:',
    e.group_by('item_id').len().filter(pl.col('len') >= 2).height,
)

a = e.join(e, on=['item_id', 'ts'], suffix='_b').filter(pl.col('feed_id') < pl.col('feed_id_b'))
print(f'\n1. same item at the same timestamp in two feeds: pairs {a.height}')
for c in FC:
    print(
        f'   {c}: identical {float((a[c] == a[c + "_b"]).mean()):.3f} | mean abs diff {float((a[c] - a[c + "_b"]).abs().mean()):.4f}'
    )

s = e.sort('item_id', 'ts', 'feed_id').with_columns(
    [pl.col(c).shift(-1).over('item_id').alias(c + '_n') for c in FC]
    + [
        pl.col('ts').shift(-1).over('item_id').alias('ts_n'),
        pl.col('user_id').shift(-1).over('item_id').alias('u_n'),
        pl.col('target').shift(-1).over('item_id').alias('t_n'),
    ]
)
p = s.filter(pl.col('ts_n').is_not_null() & (pl.col('ts_n') > pl.col('ts'))).with_columns(
    (pl.col('ts_n') - pl.col('ts')).alias('dt')
)
print(
    f"\n2. item's next appearance in a later val feed: rows with one {p.height} ({p.height / e.height:.3f} of val candidates)"
)
for c in FC:
    d = (p[c + '_n'] - p[c]).to_numpy()
    t = p['target'].to_numpy() > 0
    print(
        f'   {c}: changed {np.mean(d != 0):.3f} (up {np.mean(d > 0):.3f}, down {np.mean(d < 0):.3f}) | after a click here: up {np.mean(d[t] > 0):.3f}, down {np.mean(d[t] < 0):.3f}, mean change {d[t].mean():+.4f} | after no click: up {np.mean(d[~t] > 0):.3f}, down {np.mean(d[~t] < 0):.3f}, mean change {d[~t].mean():+.4f}'
    )
d5 = (p['f5_n'] - p['f5']).to_numpy()
dt = p['dt'].to_numpy()
t = p['target'].to_numpy() > 0
print(
    '   f5 change by time gap to the next appearance (share changed | mean change after click | after no click | n clicks):'
)
for lo, hi in [(0, 600), (600, 3600), (3600, 6 * 3600), (6 * 3600, 24 * 3600), (24 * 3600, 10**9)]:
    m = (dt >= lo) & (dt < hi)
    print(
        f'     {lo // 60}-{hi // 60 if hi < 10**8 else "inf"} min: {np.mean(d5[m] != 0):.3f} | {d5[m & t].mean() if (m & t).any() else float("nan"):+.4f} | {d5[m & ~t].mean():+.4f} | {int((m & t).sum())}'
    )

day = (p['ts'].to_numpy() + 10800) // 86400
dayn = (p['ts_n'].to_numpy() + 10800) // 86400
same = day == dayn
print(
    f'   f5 changed: same MSK day {np.mean(d5[same] != 0):.3f} (n={same.sum()}) | different days {np.mean(d5[~same] != 0):.3f} (n={(~same).sum()})'
)
utc = p['ts'].to_numpy() // 86400 == p['ts_n'].to_numpy() // 86400
print(f'   f5 changed: same UTC day {np.mean(d5[utc] != 0):.3f} | different UTC days {np.mean(d5[~utc] != 0):.3f}')

q = p.select('r', (pl.col('f5_n') - pl.col('f5')).alias('d5'), (pl.col('f5_n') - pl.col('f5')).sign().alias('sg'), 'dt')
j = e.join(q, on='r', how='left')
has = j['d5'].is_not_null().to_numpy()
tt = j['target'].to_numpy()
sg = j['sg'].fill_null(0).to_numpy()
print(
    f"\n3. CTR of val candidates by the later change of the item's f5: no later appearance {tt[~has].mean():.4f} (share {np.mean(~has):.3f}) | later f5 up {tt[has & (sg > 0)].mean():.4f} (share {np.mean(has & (sg > 0)):.3f}) | unchanged {tt[has & (sg == 0)].mean():.4f} (share {np.mean(has & (sg == 0)):.3f}) | down {tt[has & (sg < 0)].mean():.4f} (share {np.mean(has & (sg < 0)):.3f})"
)
j.select(
    'feed_id',
    'item_id',
    pl.col('d5').fill_null(0.0),
    pl.col('d5').is_not_null().alias('has_next'),
    pl.col('dt').fill_null(-1),
).write_parquet('analysis/cache/r11b_f5next_val.parquet')
