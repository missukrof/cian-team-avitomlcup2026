import glob, json, sys, time
import numpy as np, polars as pl

DATA, OUT = sys.argv[1], sys.argv[2]
T0 = time.time()
log = lambda *a: print(f'[{time.time() - T0:6.0f}s]', *a, flush=True)
DAY0, LAST = 20702, 20715
CUT = {1: DAY0 + 2, 2: DAY0 + 6, 3: DAY0 + 9, 4: LAST + 1}
res = {}


def feeds(part, extra=()):
    cols = ['feed_id', 'user_id', 'timestamp', *extra]
    return pl.concat(
        [pl.read_parquet(f, columns=cols) for f in sorted(glob.glob(f'{DATA}/{part}/impressions/*.parquet'))]
    )


def scored(d):
    last = d.filter(pl.col('user_id') != 0).sort('timestamp').group_by('user_id').last()['feed_id']
    return d.filter((pl.col('user_id') == 0) | pl.col('feed_id').is_in(last))


def feed_table(part):
    out = []
    for f in sorted(glob.glob(f'{DATA}/{part}/impressions/*.parquet')):
        d = pl.read_parquet(f, columns=['feed_id', 'user_id', 'timestamp', 'category_id', 'history__category_id'])
        d = d.with_columns(
            pl.col('category_id').list.len().alias('M'),
            pl.col('history__category_id').list.len().alias('H'),
            pl.col('history__category_id').list.first().alias('c0'),
        )
        same = (
            d.select('feed_id', 'c0', 'category_id')
            .explode('category_id')
            .group_by('feed_id')
            .agg((pl.col('category_id') == pl.col('c0')).sum().fill_null(0).alias('same0'))
        )
        d = d.drop('category_id', 'history__category_id').join(same, on='feed_id', how='left')
        out.append(d)
    return pl.concat(out).with_columns(((pl.col('timestamp').cast(pl.Int64) + 10800) // 86400).alias('day'))


ft = {p: feed_table(p) for p in ('train', 'val', 'test')}
log('feed tables', {p: ft[p].height for p in ft})


t = (
    ft['train']
    .filter(pl.col('user_id') != 0)
    .sort('user_id', 'timestamp')
    .with_columns(
        (pl.col('timestamp').cast(pl.Int64) - pl.col('timestamp').cast(pl.Int64).shift(1).over('user_id')).alias('gap'),
        pl.col('M').shift(1).over('user_id').alias('Mprev'),
    )
)
res['pairs'] = {}
for name, g in (('same 128-s bucket', 0), ('<= 5 min', 300), ('<= 30 min', 1800)):
    q = t.filter(pl.col('gap').is_not_null() & (pl.col('gap') <= g))
    res['pairs'][name] = dict(
        feeds=q.height,
        share=q.height / ft['train'].height,
        mean_glued_M=float((q['M'] + q['Mprev']).mean() or 0),
        share_glued_over_120=float(((q['M'] + q['Mprev']) > 120).mean() or 0),
    )
    log(f'a) pairs {name}: {res["pairs"][name]}')
res['len'] = {p: dict(mean_M=float(ft[p]['M'].mean()), share_over_120=float((ft[p]['M'] > 120).mean())) for p in ft}
log('   feed length', res['len'])


res['hot'] = {}
for p in ft:
    d = ft[p]
    h = d.filter(pl.col('H') > 0)
    res['hot'][p] = dict(
        share_no_history=float((d['H'] == 0).mean()),
        mean_H=float(d['H'].mean()),
        share_H256=float((d['H'] == 256).mean()),
        cand_share_in_newest_event_category=float((h['same0'] / h['M']).mean()),
        feeds_with_any_cand_in_newest_category=float((h['same0'] > 0).mean()),
    )
    log(f'd) history {p}: {res["hot"][p]}')


te = scored(ft['test'])
tr = ft['train']
cats = lambda d: {
    'M': np.digitize(d['M'].to_numpy(), (21, 41, 81, 121)),
    'H': np.digitize(d['H'].to_numpy(), (1, 21, 101)),
    'anon': (d['user_id'].to_numpy() == 0).astype(int),
}
cv, ct = cats(tr), cats(te)
w = np.ones(tr.height)
for _ in range(50):
    for k in cv:
        n = int(max(cv[k].max(), ct[k].max())) + 1
        pt = np.bincount(ct[k], minlength=n) / len(ct[k])
        pv = np.bincount(cv[k], weights=w, minlength=n) / w.sum()
        w = w * np.where(pv[cv[k]] > 0, pt[cv[k]] / np.maximum(pv[cv[k]], 1e-12), 1.0)
kish = lambda x: float(x.sum() ** 2 / (x**2).sum() / len(x))
wc = np.clip(w / w.mean(), 0.05, 20)
res['rake'] = dict(
    kish_raw=kish(w),
    kish_clipped=kish(wc),
    w_max=float((w / w.mean()).max()),
    M_test=(np.bincount(ct['M'], minlength=5) / len(ct['M'])).round(4).tolist(),
    M_train=(np.bincount(cv['M'], minlength=5) / len(cv['M'])).round(4).tolist(),
    H_test=(np.bincount(ct['H'], minlength=4) / len(ct['H'])).round(4).tolist(),
    H_train=(np.bincount(cv['H'], minlength=4) / len(cv['H'])).round(4).tolist(),
    anon_test=float(ct['anon'].mean()),
    anon_train=float(cv['anon'].mean()),
)
log(f'e) rake: {res["rake"]}')


first = last = None
for f in sorted(glob.glob(f'{DATA}/train/impressions/*.parquet')):
    d = (
        pl.read_parquet(f, columns=['timestamp', 'item_id'])
        .with_columns(((pl.col('timestamp').cast(pl.Int64) + 10800) // 86400).cast(pl.Int32).alias('day'))
        .drop('timestamp')
    )
    g = (
        d.explode('item_id')
        .group_by('item_id')
        .agg(pl.col('day').min().alias('first'), pl.col('day').max().alias('last'))
    )
    first = (
        g
        if first is None
        else pl.concat([first, g]).group_by('item_id').agg(pl.col('first').min(), pl.col('last').max())
    )
it = first
log('b) items shown in train:', it.height)


def rows(part):
    out = []
    for f in sorted(glob.glob(f'{DATA}/{part}/impressions/*.parquet')):
        d = (
            pl.read_parquet(f, columns=['timestamp', 'item_id'])
            .with_columns(((pl.col('timestamp').cast(pl.Int64) + 10800) // 86400).cast(pl.Int32).alias('day'))
            .drop('timestamp')
        )
        out.append(d.explode('item_id').join(it, on='item_id', how='left').group_by('day', 'first', 'last').len())
    return pl.concat(out).group_by('day', 'first', 'last').agg(pl.col('len').sum())


def cold_share(r, cut):
    n = r['len'].sum()
    c = r.filter(pl.col('first').is_null() | (pl.col('first') > cut))['len'].sum()
    return float(c / n)


rt = rows('train')
res['cold'] = {'train_by_day': {}}
tot = {'n': 0.0, 'cold': 0.0}
for day in sorted(rt['day'].unique().to_list()):
    r = rt.filter(pl.col('day') == day)
    n = float(r['len'].sum())
    c1 = 1 if day > CUT[1] else 0
    c2 = 2 if day > CUT[2] else c1
    c3 = 3 if day > CUT[3] else c2
    sh = [1.0 if c == 0 else cold_share(r, CUT[c]) for c in (c2, c3)]
    res['cold']['train_by_day'][int(day)] = dict(rows=n, corpus=(c2, c3), cold=(sh[0], sh[1]))
    if c2 > 0:
        tot['n'] += n
        tot['cold'] += n * 0.5 * (sh[0] + sh[1])
res['cold']['train_rows_with_statistics'] = tot['cold'] / tot['n']
log(
    f'b) train rows that read statistics: cold share {res["cold"]["train_rows_with_statistics"]:.4f}; by day '
    + ' '.join(f'{d - DAY0}:{v["cold"][0]:.2f}/{v["cold"][1]:.2f}' for d, v in res['cold']['train_by_day'].items())
)
for p in ('val', 'test'):
    r = rows(p)
    res['cold'][p] = {'fresh': cold_share(r, CUT[4]), 'k4': cold_share(r, CUT[3]), 'k7': cold_share(r, CUT[2])}
    n = float(r['len'].sum())
    res.setdefault('recency', {})[p] = {
        f'last shown {LAST - k} days before the end of train or later': float(
            r.filter(pl.col('last') >= LAST - k)['len'].sum() / n
        )
        for k in (0, 1, 3, 4, 6, 9, 13)
    }
    log(f'b) {p} cold share: {res["cold"][p]}')
    log(f'c) {p} recency: {res["recency"][p]}')
json.dump(res, open(OUT, 'w'), indent=1)
log('done')
