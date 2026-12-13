import numpy as np, polars as pl
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
C = ROOT / 'analysis/cache'
pl.Config.set_tbl_rows(40)
pl.Config.set_tbl_cols(14)
pl.Config.set_tbl_width_chars(200)
H = ['history__item_id', 'history__event_type', 'history__event_source', 'history__category_id']
v = pl.concat(
    [
        pl.read_parquet(
            str(ROOT / f'data/{p}/impressions/*.parquet'),
            columns=['feed_id', 'timestamp', 'user_id', 'category_id'] + H,
        ).with_columns(pl.lit(p).alias('part'))
        for p in ['val', 'test']
    ]
)
h = (
    v.select(
        'feed_id',
        'user_id',
        'timestamp',
        pl.col(H[0]).alias('it'),
        pl.col(H[1]).alias('ty'),
        pl.col(H[2]).alias('src'),
        pl.col(H[0]).list.len().alias('H'),
    )
    .with_columns(pl.int_ranges(0, pl.col('it').list.len()).alias('hp'))
    .explode(['it', 'ty', 'src', 'hp'])
    .drop_nulls()
)
n = h.height
ty = h.group_by('ty').len().sort('ty').with_columns((pl.col('len') / n).round(4).alias('share'))
print(
    'event types: share by code ->',
    dict(zip(ty['ty'].to_list(), ty['share'].to_list())),
    '| shares decrease with code:',
    bool((np.diff(ty.filter(pl.col('ty') > 0)['len'].to_numpy()) <= 0).all()),
)
sr = h.group_by('src').len().sort('src').with_columns((pl.col('len') / n).round(4).alias('share'))
s_ = sr.filter(pl.col('src') > 0)
print(
    'sources: codes present',
    sr.height,
    '| top:',
    dict(zip(sr['src'].to_list()[:9], sr['share'].to_list()[:9])),
    '| shares decrease with code (1..):',
    bool((np.diff(s_['len'].to_numpy()) <= 0).all()),
)
x = h.group_by('ty').agg((pl.col('src') > 0).mean().round(4).alias('src_filled')).sort('ty')
print('share of events with a filled source, by type:', dict(zip(x['ty'].to_list(), x['src_filled'].to_list())))

tr = (
    pl.read_parquet(C / 'train_feeds_valtest_users.parquet')
    .select('user_id', pl.col('timestamp').alias('ts_tr'), 'item_id', 'target')
    .explode(['item_id', 'target'])
)
later = h.join(tr.rename({'item_id': 'it'}), on=['user_id', 'it']).filter(pl.col('timestamp') > pl.col('ts_tr'))
ntr = tr.group_by('target').len().sort('target')['len'].to_list()
found = (
    later.group_by('user_id', 'it', 'target')
    .agg(pl.col('hp').max().alias('oldest_hp'))
    .join(later, on=['user_id', 'it', 'target'])
    .filter(pl.col('hp') == pl.col('oldest_hp'))
)
fc = found.filter(pl.col('target') == 1)
print(
    f"train-clicked candidates found in the user's later val/test history: {fc.select('user_id', 'it').unique().height} of {ntr[1]} clicks; unclicked found: {found.filter(pl.col('target') == 0).select('user_id', 'it').unique().height} of {ntr[0]}"
)
print(
    '   (type, source) of the OLDEST event on a clicked candidate:',
    fc.group_by('ty', 'src')
    .len()
    .sort('len', descending=True)
    .with_columns((pl.col('len') / fc.height).round(3).alias('share'))
    .head(6)
    .rows(),
)

cap = (
    h.filter(pl.col('H') == 256)
    .with_columns((pl.col('hp') // 32).alias('b'))
    .group_by('b')
    .agg((pl.col('ty') == 1).mean().round(3).alias('views'))
    .sort('b')
)
sh = (
    h.filter(pl.col('H').is_between(100, 200))
    .with_columns((pl.col('hp') // 32).alias('b'))
    .group_by('b')
    .agg((pl.col('ty') == 1).mean().round(3).alias('views'))
    .sort('b')
)
print(
    'share of views by position block of 32 (0 = newest): capped H=256:',
    cap['views'].to_list(),
    '| H 100-200:',
    sh['views'].to_list(),
)


def tab(p):
    w = pl.read_parquet(
        str(ROOT / f'data/{p}/impressions/*.parquet'),
        columns=['item_id', 'item_id__embedding_idx', 'history__item_id', 'history__item_id__embedding_idx'],
    )
    a = (
        pl.concat(
            [
                w.select(pl.col('item_id').alias('it'), pl.col('item_id__embedding_idx').alias('ei')).explode(
                    ['it', 'ei']
                ),
                w.select(
                    pl.col('history__item_id').alias('it'), pl.col('history__item_id__embedding_idx').alias('ei')
                ).explode(['it', 'ei']),
            ]
        )
        .drop_nulls()
        .filter(pl.col('ei') >= 0)
        .unique()
    )
    return a, np.fromfile(ROOT / f'data/{p}/item_embeddings/data.memmap', dtype=np.int8).reshape(-1, 128)


(av, Ev), (at, Et) = tab('val'), tab('test')
j = av.join(at, on='it', suffix='_t')
A = Ev[j['ei'].to_numpy()].astype(np.float32)
B = Et[j['ei_t'].to_numpy()].astype(np.float32)
same = (A == B).all(1)
cos = (A * B).sum(1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1))
l1 = np.abs(A - B).max(1)
print(
    f'items in both val and test tables: {j.height}; byte-identical {same.mean():.4f}; of the rest: max |diff| == 1 (rounding) {np.mean(l1[~same] == 1):.4f}, cos < 0.99 (real edit) {np.mean(cos[~same] < 0.99):.4f} -> real edits overall {np.mean(cos < 0.99):.4f}; cos quantiles of non-identical {np.quantile(cos[~same], [0.01, 0.1, 0.5]).round(4)}'
)

cc = pl.concat(
    [v.select(pl.col('category_id').explode()), v.select(pl.col('history__category_id').explode().alias('category_id'))]
)['category_id'].drop_nulls()
u = np.unique(cc.to_numpy())
print(
    'category codes present:',
    len(u),
    'min',
    u.min(),
    'max',
    u.max(),
    '| code 0 share',
    float((cc == 0).mean()),
    '| code 1 present:',
    1 in u,
)
