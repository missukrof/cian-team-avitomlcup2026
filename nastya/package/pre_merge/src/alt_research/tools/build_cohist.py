import os
import numpy as np, polars as pl
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'deliveries/cohist1'


def load():
    parts = [
        pl.read_parquet(
            str(ROOT / f'data/{p}/impressions/*.parquet'),
            columns=['feed_id', 'timestamp', 'user_id', 'item_id', 'history__item_id'],
        ).with_columns(pl.lit(p).alias('part'))
        for p in ['val', 'test']
    ]
    return pl.concat(parts)


def pair_rows(v, A_part):
    meta = v.select('feed_id', pl.col('timestamp').alias('ts'), pl.col('user_id').alias('u'))
    h = v.select('feed_id', pl.col('history__item_id').alias('it')).explode('it').drop_nulls().unique()
    df = h.group_by('it').agg(pl.len().alias('df'))
    h = h.join(df, on='it').with_columns((1 / (1 + pl.col('df')).log()).alias('idf'))
    c = v.filter(pl.col('part') == A_part).select('feed_id', pl.col('item_id').alias('it')).explode('it')
    x = c.join(h.select(pl.col('feed_id').alias('fb'), 'it'), on='it').filter(pl.col('feed_id') != pl.col('fb'))
    x = x.join(meta, on='feed_id').join(meta.rename({'feed_id': 'fb', 'ts': 'ts_b', 'u': 'u_b'}), on='fb')
    x = x.filter(((pl.col('u') != pl.col('u_b')) | (pl.col('u') == 0)) & (pl.col('ts_b') > pl.col('ts')))
    pairs = x.select('feed_id', 'fb').unique()
    sh = (
        h.join(pairs, on='feed_id')
        .join(h.select(pl.col('feed_id').alias('fb'), 'it'), on=['fb', 'it'])
        .group_by('feed_id', 'fb')
        .agg(pl.col('idf').sum().alias('w'))
    )
    return c, x.join(sh, on=['feed_id', 'fb']).with_columns(((pl.col('ts_b') - pl.col('ts')) / 3600).alias('dt_h'))


def scores(c, x, horizon=None):
    """horizon: None or DataFrame(feed_id, hz) in hours"""
    if horizon is not None:
        x = x.join(horizon, on='feed_id').filter(pl.col('dt_h') <= pl.col('hz'))
    g = x.group_by('feed_id', 'it').agg(pl.col('w').sum().log1p().alias('score'))
    out = c.join(g, on=['feed_id', 'it'], how='left').with_columns(pl.col('score').fill_null(0.0).cast(pl.Float32))
    return out.select(pl.col('feed_id').cast(pl.Int64), pl.col('it').cast(pl.Int64).alias('item_id'), 'score')


if __name__ == '__main__':
    v = load()
    c, x = pair_rows(v, 'val')
    fids = v.filter(pl.col('part') == 'val')['feed_id'].unique().sort()
    rng = np.random.default_rng(20261124)
    hz4 = pl.DataFrame({'feed_id': fids, 'hz': rng.uniform(60.5, 96.0, len(fids))})
    hz7 = pl.DataFrame({'feed_id': fids, 'hz': rng.uniform(0.0, 60.5, len(fids))})
    for suf, hz in [('val', None), ('val_k4', hz4), ('val_k7', hz7)]:
        s = scores(c, x, hz)
        s.write_parquet(OUT / f'cohist1_{suf}.parquet')
        print(suf, s.height, 'coverage %.4f' % (s['score'] > 0).mean())
    c, x = pair_rows(v, 'test')
    s = scores(c, x)
    s.write_parquet(OUT / 'cohist1_test.parquet')
    pub = pl.read_parquet(Path(os.environ.get('ARTIFACTS_DIR', 'artifacts')) / 'public_feed_ids_guess.parquet')
    print(pub.columns, pub.height)
    pid = pub[pub.columns[0]].cast(pl.Int64)
    print(
        'test',
        s.height,
        'coverage all %.4f | public %.4f | private %.4f'
        % (
            (s['score'] > 0).mean(),
            (s.filter(pl.col('feed_id').is_in(pid))['score'] > 0).mean(),
            (s.filter(~pl.col('feed_id').is_in(pid))['score'] > 0).mean(),
        ),
    )
