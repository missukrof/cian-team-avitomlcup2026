import glob, sys, numpy as np, polars as pl

D = sys.argv[1]
hv = pl.concat(
    [
        pl.read_parquet(
            f,
            columns=[
                'feed_id',
                'history__item_id',
                'history__category_id',
                'history__event_type',
                'history__event_source',
                'history__item_id__embedding_idx',
            ],
        )
        for f in sorted(glob.glob(D + '/val/impressions/*.parquet'))
        + sorted(glob.glob(D + '/test/impressions/*.parquet'))
    ]
)
h = (
    hv.rename(
        {
            'history__item_id': 'i',
            'history__category_id': 'c',
            'history__event_type': 't',
            'history__event_source': 's',
            'history__item_id__embedding_idx': 'e',
        }
    )
    .with_columns(pl.col('i').list.len().alias('H'))
    .explode('i', 'c', 't', 's', 'e')
    .drop_nulls('i')
    .with_columns(pl.int_range(pl.len()).over('feed_id').alias('k'))
)
n = h.height
print('== G. events (val + test histories):', n)
ty = (
    h.group_by('t')
    .agg(
        pl.len().alias('n'),
        (pl.col('s') > 0).mean().alias('src'),
        (pl.col('e') < 0).mean().alias('noemb'),
        (pl.col('k') / pl.col('H')).mean().alias('relpos'),
        (pl.col('c') == 0).mean().alias('cat0'),
        pl.col('i').n_unique().alias('items'),
    )
    .sort('t')
)
print(
    '  type | share | has source | no embedding | mean relative position (0 = newest) | category 0 | events per distinct item'
)
for r in ty.iter_rows(named=True):
    print(
        f'   {r["t"]:2d} | {r["n"] / n:.4f} | {r["src"]:.3f} | {r["noemb"]:.3f} | {r["relpos"]:.3f} | {r["cat0"]:.4f} | {r["n"] / r["items"]:.2f}'
    )
print('  sources by type (top 6 per type that has sources):')
for t_ in ty.filter(pl.col('src') > 0.01)['t']:
    x = h.filter(pl.col('t') == t_).group_by('s').len().sort('len', descending=True)
    tot = x['len'].sum()
    print(f'   type {t_}: ' + ', '.join(f's{a}:{b / tot:.3f}' for a, b in zip(x['s'][:6], x['len'][:6])))

pr = h.group_by('feed_id', 'i').agg(pl.col('t'), pl.col('k')).filter(pl.col('t').list.len() >= 2).head(3_000_000)
T = 11
co = np.zeros((T, T))
older = np.zeros((T, T))
cnt_t = np.zeros(T)
tl = pr['t'].to_list()
kl = pr['k'].to_list()
for ts_, ks_ in zip(tl[:600000], kl[:600000]):
    first = {}
    last = {}
    for a, k in zip(ts_, ks_):
        last[a] = max(last.get(a, -1), k)
        first[a] = min(first.get(a, 10**9), k)
    for a in first:
        cnt_t[a] += 1
        for b in first:
            if a != b:
                co[a, b] += 1
                older[a, b] += last[a] > last[b]
print(
    '  inside one user-item pair with >= 2 events (600k pairs): P(type b also present | type a present) and, in brackets, P(a started earlier than b)'
)
for a in range(1, T):
    if cnt_t[a] < 500:
        continue
    print(
        f'   a={a} (pairs {int(cnt_t[a])}): '
        + ' '.join(
            f'b{b}:{co[a, b] / cnt_t[a]:.2f}({older[a, b] / max(co[a, b], 1):.2f})'
            for b in range(1, T)
            if b != a and co[a, b] / cnt_t[a] >= 0.03
        )
    )
sing = (
    h.group_by('feed_id', 'i')
    .agg(pl.len().alias('m'), pl.col('t').first())
    .filter(pl.col('m') == 1)
    .group_by('t')
    .len()
    .sort('t')
)
allp = h.group_by('feed_id', 'i').agg(pl.col('t').unique()).explode('t').group_by('t').len().sort('t')
print(
    '  share of user-item pairs where the type is the ONLY event of the pair:',
    {int(a): round(b / c, 3) for (a, b), c in zip(sing.iter_rows(), allp['len'])},
)
rep = (
    h.group_by('feed_id', 'i', 't')
    .len()
    .group_by('t')
    .agg((pl.col('len') > 1).mean().alias('rep'), pl.col('len').max().alias('mx'))
    .sort('t')
)
print(
    '  repeated same-type events on one item (share of pairs | max):',
    {int(a): (round(b, 3), int(c)) for a, b, c in rep.iter_rows()},
)
ne = (
    h.with_columns((pl.col('k') / pl.col('H') * 5).floor().clip(0, 4).alias('q'))
    .group_by('q')
    .agg((pl.col('e') < 0).mean())
    .sort('q')
)
print('  no-embedding share by fifth of the history (newest -> oldest):', [round(x, 3) for x in ne['e']])

tf = sorted(glob.glob(D + '/train/impressions/*.parquet'))
u0 = pl.read_parquet(tf[0], columns=['user_id']).filter(pl.col('user_id') > 0)['user_id'].unique()
tr = pl.concat(
    [
        pl.read_parquet(
            f,
            columns=[
                'feed_id',
                'user_id',
                'timestamp',
                'user_embedding',
                'history__item_id',
                'history__event_type',
                'history__event_source',
                'item_id',
                'target',
            ],
        ).filter(pl.col('user_id').is_in(u0))
        for f in tf
    ]
).sort('user_id', 'timestamp', 'feed_id')
print('\n== C/D. train feeds of the users of one file:', tr.height, 'users', tr['user_id'].n_unique())
rows = tr.to_dicts()
res = []
for a, b in zip(rows[:-1], rows[1:]):
    if a['user_id'] != b['user_id'] or b['timestamp'] <= a['timestamp']:
        continue
    ha, hb = a['history__item_id'], b['history__item_id']
    dt = b['timestamp'] - a['timestamp']
    sh = -1
    for s_ in range(0, min(len(hb), 257)):
        m_ = min(len(ha), len(hb) - s_)
        if m_ >= 1 and hb[s_ : s_ + min(m_, 20)] == ha[: min(m_, 20)]:
            sh = s_
            break
    clicked = [i for i, t_ in zip(a['item_id'], a['target']) if t_ > 0]
    new = hb[:sh] if sh >= 0 else hb
    nt = b['history__event_type'][: len(new)]
    ns = b['history__event_source'][: len(new)]
    hit = [any(i == c and t_ == 1 and s2 == 1 for i, t_, s2 in zip(new, nt, ns)) for c in clicked]
    hit_any = [c in new for c in clicked]
    res.append(
        (
            dt,
            sh,
            len(ha),
            len(hb),
            float(np.mean(hit)) if clicked else np.nan,
            float(np.mean(hit_any)) if clicked else np.nan,
            a['user_embedding'] == b['user_embedding'],
            (a['timestamp'] + 10800) // 86400 == (b['timestamp'] + 10800) // 86400,
            a['timestamp'] // 86400 == b['timestamp'] // 86400,
        )
    )
r = pl.DataFrame(
    res,
    schema=['dt', 'shift', 'Ha', 'Hb', 'click_as_t1s1', 'click_any', 'same_ue', 'same_day_msk', 'same_day_utc'],
    orient='row',
)
print(
    '  consecutive feed pairs:',
    r.height,
    '| history is an exact shift of the previous one:',
    round(float((r['shift'] >= 0).mean()), 3),
)
for lo, hi in [(0, 300), (300, 1800), (1800, 7200), (7200, 43200), (43200, 86400), (86400, 10**9)]:
    x = r.filter((pl.col('dt') >= lo) & (pl.col('dt') < hi))
    if x.height == 0:
        continue
    xs = x.filter(pl.col('shift') >= 0)
    print(
        f'   gap {lo // 60}-{hi // 60 if hi < 10**8 else "inf"} min: pairs {x.height} | exact shift {float((x["shift"] >= 0).mean()):.3f} | shift = 0 (no new events) {float((xs["shift"] == 0).mean()) if xs.height else float("nan"):.3f} | median new events {xs["shift"].median() if xs.height else None} | click of the earlier feed is among new events: as (type 1, source 1) {x["click_as_t1s1"].drop_nans().mean():.3f}, any type {x["click_any"].drop_nans().mean():.3f} | same user vector {float(x["same_ue"].mean()):.3f}'
    )
print(
    f'  user vector identical: same MSK day {float(r.filter(pl.col("same_day_msk"))["same_ue"].mean()):.3f}, different MSK days {float(r.filter(~pl.col("same_day_msk"))["same_ue"].mean()):.3f} | same UTC day {float(r.filter(pl.col("same_day_utc"))["same_ue"].mean()):.3f}, different UTC days {float(r.filter(~pl.col("same_day_utc"))["same_ue"].mean()):.3f}'
)

v = pl.concat(
    [
        pl.read_parquet(f, columns=['feed_id', 'item_id', 'category_id', 'target', 'item_id__embedding_idx'])
        for f in sorted(glob.glob(D + '/val/impressions/*.parquet'))
    ]
)
print('\n== H/M. val feeds:', v.height)
dup = v.with_columns((pl.col('item_id').list.len() - pl.col('item_id').list.n_unique()).alias('d'))['d']
print(
    '  feeds with a repeated item:',
    int((dup > 0).sum()),
    '| repeated embedding index inside a feed:',
    int((v['item_id__embedding_idx'].list.len() - v['item_id__embedding_idx'].list.n_unique() > 0).sum()),
)
e = v.explode('item_id', 'category_id', 'target')
pos = e.filter(pl.col('target') > 0)
pp = pos.group_by('feed_id').agg(pl.len().alias('np'), pl.col('category_id').n_unique().alias('nc'))
two = pp.filter(pl.col('np') >= 2)
sh = (
    e.group_by('feed_id', 'category_id')
    .len()
    .with_columns((pl.col('len') / pl.col('len').sum().over('feed_id')).alias('p'))
)
hh = sh.group_by('feed_id').agg((pl.col('p') ** 2).sum().alias('hhi'))
exp_same = float(hh.join(two.select('feed_id'), on='feed_id')['hhi'].mean())
print(
    f'  positives per feed: 1 -> {float((pp["np"] == 1).mean()):.3f}, 2 -> {float((pp["np"] == 2).mean()):.3f}, 3+ -> {float((pp["np"] >= 3).mean()):.3f}, max {pp["np"].max()} | feeds with >= 2 positives: all in one leaf category {float((two["nc"] == 1).mean()):.3f} (chance by feed composition {exp_same:.3f})'
)
nl = e.group_by('feed_id').agg(pl.col('category_id').n_unique().alias('nl'), pl.len().alias('M'))
print(
    '  leaf categories per feed: quantiles 10/50/90:',
    nl['nl'].quantile(0.1),
    nl['nl'].median(),
    nl['nl'].quantile(0.9),
    '| largest leaf share in a feed (median):',
    round(float(sh.group_by('feed_id').agg(pl.col('p').max())['p'].median()), 3),
)
