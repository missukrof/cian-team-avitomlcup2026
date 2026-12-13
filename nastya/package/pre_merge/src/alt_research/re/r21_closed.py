import glob, sys, numpy as np, polars as pl

D, I = sys.argv[1], sys.argv[2]
HC = ['history__item_id', 'history__item_id__embedding_idx', 'history__category_id', 'history__event_type']
v = pl.concat(
    [
        pl.read_parquet(f, columns=['feed_id', 'user_id', 'timestamp', 'item_id', 'category_id', 'target'] + HC)
        for f in sorted(glob.glob(f'{D}/val/impressions/*.parquet'))
    ]
).sort('feed_id')
h = (
    v.select('feed_id', *HC)
    .explode(HC)
    .drop_nulls(HC[0])
    .rename({HC[0]: 'i', HC[1]: 'e', HC[2]: 'c', HC[3]: 't'})
    .with_columns(pl.int_range(pl.len()).over('feed_id').alias('k'), pl.len().over('feed_id').alias('H'))
)
miss = h.filter(pl.col('e') < 0)
mi = miss['i'].unique()
print(
    f'val history events {h.height}, without a vector {miss.height} ({miss.height / h.height:.3f}), distinct items among them {len(mi)}',
    flush=True,
)

have = []
for j, f in enumerate(sorted(glob.glob(f'{D}/train/impressions/*.parquet'))):
    x = pl.read_parquet(f, columns=['item_id', 'item_id__embedding_idx'] + (HC[:2] if j % 4 == 0 else []))
    a = (
        x.select(pl.col('item_id').alias('i'), pl.col('item_id__embedding_idx').alias('e'))
        .explode('i', 'e')
        .filter((pl.col('e') >= 0) & pl.col('i').is_in(mi))
        .select('i')
        .unique()
    )
    have.append(a)
    if j % 4 == 0:
        have.append(
            x.select(pl.col(HC[0]).alias('i'), pl.col(HC[1]).alias('e'))
            .explode('i', 'e')
            .drop_nulls('i')
            .filter((pl.col('e') >= 0) & pl.col('i').is_in(mi))
            .select('i')
            .unique()
        )
tr_have = pl.concat(have)['i'].unique()
te = pl.concat(
    [
        pl.read_parquet(f, columns=['item_id', 'item_id__embedding_idx'] + HC[:2])
        for f in sorted(glob.glob(f'{D}/test/impressions/*.parquet'))
    ]
)
te_have = (
    pl.concat(
        [
            te.select(pl.col('item_id').alias('i'), pl.col('item_id__embedding_idx').alias('e')).explode('i', 'e'),
            te.select(pl.col(HC[0]).alias('i'), pl.col(HC[1]).alias('e')).explode('i', 'e').drop_nulls('i'),
        ]
    )
    .filter((pl.col('e') >= 0) & pl.col('i').is_in(mi))['i']
    .unique()
)
m = miss.with_columns(pl.col('i').is_in(tr_have).alias('tr'), pl.col('i').is_in(te_have).alias('te'))
print(
    f'(a) events without a vector that get one from the TRAIN table: {float(m["tr"].mean()):.3f} | from the TEST table: {float(m["te"].mean()):.3f} | from either: {float((m["tr"] | m["te"]).mean()):.3f}'
)
q = (
    m.with_columns((pl.col('k') / pl.col('H') * 5).floor().clip(0, 4).alias('q'))
    .group_by('q')
    .agg(pl.len().alias('n'), pl.col('tr').mean())
    .sort('q')
)
print(
    '    by fifth of the history (newest -> oldest): share revived from train',
    [round(x, 3) for x in q['tr']],
    '| events',
    q['n'].to_list(),
)
bt = m.group_by('t').agg(pl.len().alias('n'), pl.col('tr').mean()).sort('t')
print('    by event type:', {int(a): (int(b), round(c, 3)) for a, b, c in bt.iter_rows()})

g = (
    h.with_columns((pl.col('e') < 0).alias('closed'))
    .group_by('feed_id', 'c')
    .agg(
        (pl.col('t').is_in([2, 3]) & pl.col('closed')).sum().alias('con_closed'),
        (pl.col('t').is_in([2, 3]) & ~pl.col('closed')).sum().alias('con_open'),
        (pl.col('t').is_in([5, 6, 8])).sum().alias('orders'),
        ((pl.col('t') == 1) & pl.col('closed')).sum().alias('view_closed'),
        ((pl.col('t') == 1) & ~pl.col('closed')).sum().alias('view_open'),
        ((pl.col('t') == 4) & pl.col('closed')).sum().alias('fav_closed'),
    )
)
f = (
    v.select('feed_id', 'user_id', 'timestamp')
    .sort('timestamp', 'feed_id')
    .with_columns(
        ((pl.col('user_id') == 0) | (pl.col('feed_id') == pl.col('feed_id').last().over('user_id'))).alias('keep')
    )
    .sort('feed_id')
)
e = (
    v.select('feed_id', 'item_id', 'category_id', 'target')
    .explode('item_id', 'category_id', 'target')
    .with_row_index('_r')
    .join(g, left_on=['feed_id', 'category_id'], right_on=['feed_id', 'c'], how='left')
    .sort('_r')
)
fid = f['feed_id'].to_numpy()
code = np.searchsorted(fid, e['feed_id'].to_numpy())
n = len(fid)
t = e['target'].to_numpy().astype(float)
keep = f['keep'].to_numpy()
cnt = np.bincount(code, minlength=n)
start = np.r_[0, np.cumsum(cnt)[:-1]]
npos = np.bincount(code, t, minlength=n).astype(int)
cs = np.r_[0, np.cumsum(1 / np.log2(np.arange(400) + 2))]
uid = f['user_id'].to_numpy().astype(np.int64)
ukey = np.where(uid == 0, -fid.astype(np.int64), uid)


def ndcg(x):
    o = np.lexsort((np.random.default_rng(0).random(len(code)), -x, code))
    r = np.arange(len(code)) - start[code[o]]
    return np.bincount(code[o], t[o] / np.log2(r + 2), minlength=n) / cs[npos]


def zf(x):
    mu = np.bincount(code, x, minlength=n) / cnt
    sd = np.sqrt(np.maximum(np.bincount(code, (x - mu[code]) ** 2, minlength=n) / cnt, 0))
    return (x - mu[code]) / np.where(sd[code] > 0, sd[code], 1)


def col(path):
    b = pl.read_parquet(path).select(
        pl.col('feed_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32), pl.col('score').alias('x')
    )
    return (
        e.select('feed_id', 'item_id')
        .with_row_index('_q')
        .join(b, on=['feed_id', 'item_id'], how='left')
        .sort('_q')['x']
        .to_numpy()
        .astype(float)
    )


F = {
    k: e[k].fill_null(0).to_numpy().astype(float)
    for k in ('con_closed', 'con_open', 'orders', 'view_closed', 'view_open', 'fav_closed')
}
F['share of contacts closed'] = F['con_closed'] / np.maximum(F['con_closed'] + F['con_open'], 1)
cc, co = F['con_closed'], F['con_open']
print(
    f"(b) CTR of candidates by contacts of the user in the candidate's category: none {t[(cc + co) == 0].mean():.4f} | only open {t[(cc == 0) & (co > 0)].mean():.4f} (share {np.mean((cc == 0) & (co > 0)):.3f}) | some closed {t[cc > 0].mean():.4f} (share {np.mean(cc > 0):.3f}) | orders in the category {t[F['orders'] > 0].mean():.4f} (share {np.mean(F['orders'] > 0):.3f})",
    flush=True,
)
lay = np.maximum(col(f'{I}/f5t2_val.parquet'), 0)
halves = []
for s_ in range(3):
    uu = np.unique(ukey)
    side = dict(zip(uu, np.random.default_rng(100 + s_).random(len(uu)) < 0.5))
    halves.append(np.array([side[u] for u in ukey]))
G = (-0.1, -0.05, -0.02, 0.02, 0.05, 0.1)
for rg, suf in [('fresh', 'val'), ('pub', 'val_k4'), ('priv', 'val_k7')]:
    z0 = zf(col(f'{I}/base96_{suf}.parquet')) + 0.3 * lay
    n0 = ndcg(z0)
    out = []
    for k, x in F.items():
        zx = zf(np.log1p(x))
        g_ = {w: ndcg(z0 + w * zx) - n0 for w in G}
        reads = []
        for h_ in halves:
            for sd_ in (h_, ~h_):
                w = max(G + (0.0,), key=lambda w_: g_[w_][keep & sd_].mean() if w_ else 0.0)
                reads.append(g_[w][keep & ~sd_].mean() if w else 0.0)
        bw = max(G, key=lambda w_: g_[w_][keep].mean())
        out.append(
            f'{k}: {np.mean(reads):+.5f} ({sum(r_ > 0 for r_ in reads)}/6; best w {bw:+.2f} {g_[bw][keep].mean():+.5f})'
        )
    print(f'== {rg}: ' + ' | '.join(out), flush=True)
