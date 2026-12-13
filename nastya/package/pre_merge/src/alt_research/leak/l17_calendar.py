import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import polars as pl

files = sorted(glob.glob('/ephemeral/avito_v3/competition/train/impressions/*.parquet'))
parts = []
for f in files:
    d = pl.read_parquet(f, columns=['feed_id', 'timestamp', 'category_id', 'pos', 'target']).explode(
        ['category_id', 'pos', 'target']
    )
    d = d.filter(pl.col('pos') < 20).with_columns(
        ((pl.col('timestamp') + 3 * 3600) // 86400).alias('day'),
        (((pl.col('timestamp') + 3 * 3600) % 86400) // 3600).alias('hour'),
    )
    parts.append(d.group_by(['day', 'hour', 'category_id']).agg(pl.len().alias('n'), pl.col('target').sum().alias('c')))
A = pl.concat(parts).group_by(['day', 'hour', 'category_id']).agg(pl.col('n').sum(), pl.col('c').sum())
A.write_parquet(os.path.join(os.environ.get('LEAK_CACHE', 'cache'), 'l17_cal.parquet'))

A = A.with_columns(((pl.col('day') + 3) % 7).alias('wd'))
print(A.group_by('wd').agg(pl.col('n').sum(), (pl.col('c').sum() / pl.col('n').sum()).alias('ctr')).sort('wd'))
A = A.with_columns((pl.col('wd') >= 5).alias('we'), (pl.col('day') >= 20709).alias('wk2'))


def lifts(df, by):
    g = df.group_by(['category_id'] + by).agg(pl.col('n').sum(), pl.col('c').sum())
    tot = df.group_by(by).agg((pl.col('c').sum() / pl.col('n').sum()).alias('base'))
    cat = df.group_by('category_id').agg((pl.col('c').sum() / pl.col('n').sum()).alias('cctr'))
    g = g.join(tot, on=by).join(cat, on='category_id')

    g = g.with_columns(
        (
            np.log((pl.col('c') + 5 * pl.col('cctr')) / (pl.col('n') + 5))
            - np.log(pl.col('cctr'))
            - np.log(pl.col('base') / (df['c'].sum() / df['n'].sum()))
        ).alias('ll')
    )
    return g


for nm, by in (('weekend', ['we']), ('hour4', [])):
    if nm == 'hour4':
        B = A.with_columns((pl.col('hour') // 4).alias('h4'))
        by = ['h4']
    else:
        B = A
    g1 = lifts(B.filter(~pl.col('wk2')), by).rename({'ll': 'll1', 'n': 'n1'})
    g2 = lifts(B.filter(pl.col('wk2')), by).rename({'ll': 'll2', 'n': 'n2'})
    j = g1.join(g2.select(['category_id'] + by + ['ll2', 'n2']), on=['category_id'] + by).filter(
        (pl.col('n1') > 20000) & (pl.col('n2') > 20000)
    )
    x, z = j['ll1'].to_numpy(), j['ll2'].to_numpy()
    print(
        f'{nm}: cells {j.height}  sd(log lift) wk1 {x.std():.3f} wk2 {z.std():.3f}  corr wk1~wk2 {np.corrcoef(x, z)[0, 1]:+.3f}'
    )
    if nm == 'weekend':
        jj = j.filter(pl.col('we')).sort('ll1')
        print('  weekend lifts (wk1 / wk2), most negative and most positive categories:')
        print(jj.select('category_id', 'll1', 'll2', 'n1').head(6))
        print(jj.select('category_id', 'll1', 'll2', 'n1').tail(6))
