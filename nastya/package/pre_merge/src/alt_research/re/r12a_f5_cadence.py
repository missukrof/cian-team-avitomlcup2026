import glob, sys, numpy as np, polars as pl

D = sys.argv[1]
tf = sorted(glob.glob(D + '/train/impressions/*.parquet'))[::2]
e = (
    pl.concat(
        [
            pl.read_parquet(f, columns=['user_id', 'timestamp', 'item_id', 'f1', 'f5', 'target']).explode(
                'item_id', 'f1', 'f5', 'target'
            )
            for f in tf
        ]
    )
    .with_columns(pl.col('timestamp').cast(pl.Int64).alias('ts'))
    .drop('timestamp')
)
print('rows', e.height, flush=True)
s = e.sort('item_id', 'ts').with_columns(
    pl.col('f5').shift(-1).over('item_id').alias('f5n'),
    pl.col('ts').shift(-1).over('item_id').alias('tsn'),
    pl.col('user_id').shift(-1).over('item_id').alias('un'),
    pl.col('f1').shift(-1).over('item_id').alias('f1n'),
    pl.col('f1').shift(1).over('item_id').alias('f1p'),
    pl.col('user_id').shift(1).over('item_id').alias('up'),
    pl.col('ts').shift(1).over('item_id').alias('tsp'),
)
p = s.filter(
    pl.col('tsn').is_not_null()
    & (pl.col('tsn') > pl.col('ts'))
    & ((pl.col('un') != pl.col('user_id')) | (pl.col('user_id') == 0))
).with_columns(
    (pl.col('tsn') - pl.col('ts')).alias('dt'),
    (pl.col('f5n') != pl.col('f5')).alias('ch'),
    (pl.col('f5n') - pl.col('f5')).alias('d'),
)
print('pairs', p.height, flush=True)
q = p.filter(pl.col('dt') == 128)
print(f'\n(1) pairs exactly 128 s apart: {q.height}; f5 changed in {float(q["ch"].mean()):.4f}')
for mod, nm, nb in [
    (600, '10 min', 5),
    (1800, '30 min', 15),
    (3600, '1 hour', 30),
    (10800, '3 hours', 30),
    (86400, '1 day (MSK)', 24),
]:
    ph = ((q['tsn'].to_numpy() + (10800 if mod == 86400 else 0)) % mod) * nb // mod
    ch = q['ch'].to_numpy()
    r = [float(ch[ph == k].mean()) if (ph == k).sum() > 200 else float('nan') for k in range(nb)]
    print(
        f'   share changed by phase of the later timestamp inside {nm}: '
        + ' '.join(f'{x:.3f}' for x in r)
        + f' | max/median {np.nanmax(r) / np.nanmedian(r):.2f}'
    )
print('\n(2) share of pairs with f5 changed, by gap (no click here / click here):')
for lo, hi in [
    (128, 129),
    (256, 257),
    (384, 513),
    (640, 900),
    (900, 1800),
    (1800, 3600),
    (3600, 7200),
    (7200, 14400),
    (14400, 43200),
    (43200, 86400),
]:
    x = p.filter((pl.col('dt') >= lo) & (pl.col('dt') < hi))
    a = x.filter(pl.col('target') == 0)
    b = x.filter(pl.col('target') > 0)
    print(
        f'   gap {lo}-{hi - 1} s: pairs {x.height:9d} | changed {float(a["ch"].mean()):.4f} / {float(b["ch"].mean()) if b.height else float("nan"):.4f} | median |change| when changed {float(a.filter(pl.col("ch"))["d"].abs().median() or 0):.5f} / {float(b.filter(pl.col("ch"))["d"].abs().median() or 0) if b.height else float("nan"):.5f}'
    )

print('\n(3) after a click: P(f5 up) minus P(f5 up | no click), by exact gap in 128-s steps:')
for k in range(1, 16):
    x = p.filter(pl.col('dt') == 128 * k)
    a = x.filter(pl.col('target') == 0)
    b = x.filter(pl.col('target') > 0)
    if b.height < 300:
        continue
    print(
        f'   {128 * k:5d} s ({128 * k / 60:4.1f} min): clicks {b.height:6d} | up after click {float((b["d"] > 0).mean()):.4f} vs {float((a["d"] > 0).mean()):.4f} | excess {float((b["d"] > 0).mean() - (a["d"] > 0).mean()):+.4f}'
    )

t = s.filter(
    pl.col('tsn').is_not_null()
    & pl.col('tsp').is_not_null()
    & (pl.col('tsn') > pl.col('ts'))
    & (pl.col('tsp') < pl.col('ts'))
    & (pl.col('un') != pl.col('user_id'))
    & (pl.col('up') != pl.col('user_id'))
    & (pl.col('un') != pl.col('up'))
    & (pl.col('tsn') - pl.col('ts') >= 1800)
    & (pl.col('tsn') - pl.col('ts') < 21600)
)
a = t.filter(pl.col('target') == 0)
b = t.filter(pl.col('target') > 0)
dd = lambda y: y['f1n'] - y['f1p']
print(
    f'\n(4) f1 of the next other user minus f1 of the previous other user (same item, 0.5-6 h after us): after our click mean {float(dd(b).mean()):+.5f} (n={b.height}), no click {float(dd(a).mean()):+.5f} (n={a.height}); SE of the difference ~{float(dd(b).std()) / np.sqrt(b.height):.5f}'
)
