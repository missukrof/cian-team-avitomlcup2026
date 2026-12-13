"""Ко-визиты: товары, соседние в историях ДРУГИХ пользователей, против истории пользователя ленты.

python cup/covis.py pairs --split val --last 30 --win 3   # пары (пользователь, h, c) по историям train+val+test, c — кандидаты split → covis/pairs_<split>.parquet
python cup/covis.py feats --split val                    # признаки для кандидатов split → covis/<split>.parquet (feed_id, item_id, covis_*)
python cup/covis.py valcv                                # 5-fold по лентам внутри val: B против B + covis
Свой пользователь исключён (иначе его более поздняя история содержит кликнутый товар). Каждая пара считается один раз на пользователя.
"""

import glob
import json
import sys
from pathlib import Path

import click
import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from metric import bootstrap_ci, ndcg_per_feed  # noqa: E402
from newfeat import b_feats  # noqa: E402

DATA = Path('./data/competition')
ROOT = Path('.')
OUT = Path('./tmp/akr_cup/covis')  # /home полон; / на поде — 219 ГБ свободно (эфемерный диск контейнера)


def cand_items(split):
    fs = sorted((DATA / split / 'impressions').glob('*.parquet'))
    return (
        pl.concat([pl.read_parquet(f, columns=['item_id']) for f in fs])
        .explode('item_id')
        .unique()
        .rename({'item_id': 'c'})
    )


def file_pairs(f, last, win, cands):
    d = pl.read_parquet(f, columns=['user_id', 'history__item_id']).filter(pl.col('user_id') != 0)
    h = (
        d.select(pl.col('user_id').alias('u'), pl.col('history__item_id').list.head(last).alias('i'))
        .with_row_index('r')
        .with_columns(pl.int_ranges(0, pl.col('i').list.len()).alias('p'))
        .explode(['i', 'p'])
        .drop_nulls('i')
    )
    parts = []
    for k in range(1, win + 1):
        x = h.join(h.select('r', pl.col('p') - k, pl.col('i').alias('j')), on=['r', 'p'])
        parts += [
            x.select('u', pl.col('i').alias('h'), pl.col('j').alias('c')),
            x.select('u', pl.col('j').alias('h'), pl.col('i').alias('c')),
        ]
    p = pl.concat(parts).filter(pl.col('h') != pl.col('c'))
    return p.join(cands, on='c', how='semi').unique()


@click.group()
def main():
    pass


@main.command()
@click.option('--split', required=True)
@click.option('--last', type=int, default=30)
@click.option('--win', type=int, default=3)
@click.option(
    '--parts',
    default='train,val,test',
    help='11.11: из историй каких частей строить пары (train — проверка «без будущего»)',
)
@click.option('--tag', default='', help='11.11: суффикс имени выхода pairs_<split><tag>.parquet')
def pairs(split, last, win, parts, tag):
    OUT.mkdir(parents=True, exist_ok=True)
    cands = cand_items(split)
    files = [f for sp in parts.split(',') for f in sorted((DATA / sp / 'impressions').glob('*.parquet'))]
    acc, n = [], 0
    for i, f in enumerate(files):
        acc.append(file_pairs(f, last, win, cands))
        if len(acc) >= 32 or i == len(files) - 1:
            # схлопываем по ходу: (u, h, c) уникальны
            acc = [pl.concat(acc).unique()]
            n = acc[0].height
            print(i + 1, 'files', n, 'pairs', flush=True)
    acc[0].write_parquet(OUT / f'pairs_{split}{tag}.parquet')
    print('cands', cands.height, 'pairs', n, flush=True)


@main.command()
@click.option('--split', required=True)
@click.option('--last', type=int, default=30)
@click.option('--tag', default='')
def feats(split, last, tag):
    p = pl.read_parquet(OUT / f'pairs_{split}{tag}.parquet')
    cv = p.group_by('h', 'c').agg(pl.len().alias('n'))
    pop = p.group_by('c').agg(pl.col('u').n_unique().alias('cpop'))
    fs = sorted((DATA / split / 'impressions').glob('*.parquet'))
    raw = pl.concat([pl.read_parquet(f, columns=['feed_id', 'user_id', 'item_id', 'history__item_id']) for f in fs])
    cand = raw.select('feed_id', 'user_id', pl.col('item_id').alias('c')).explode('c')
    hist = (
        raw.select('feed_id', pl.col('history__item_id').list.head(last).alias('h'))
        .with_columns(pl.int_ranges(0, pl.col('h').list.len()).alias('hp'))
        .explode(['h', 'hp'])
        .drop_nulls('h')
        .unique(['feed_id', 'h'], keep='first')
    )
    x = cand.join(hist, on='feed_id').join(cv, on=['h', 'c'])
    own = p.select(pl.col('u').alias('user_id'), 'h', 'c').with_columns(pl.lit(1).alias('own'))
    x = (
        x.join(own, on=['user_id', 'h', 'c'], how='left')
        .with_columns((pl.col('n') - pl.col('own').fill_null(0)).alias('n'))
        .filter(pl.col('n') > 0)
    )
    g = x.group_by('feed_id', 'c').agg(
        pl.col('n').sum().alias('covis_sum'),
        pl.col('n').max().alias('covis_max'),
        pl.len().alias('covis_nh'),
        pl.col('hp').min().alias('covis_first_pos'),
        pl.col('n').filter(pl.col('hp') < 5).sum().alias('covis_sum5'),
    )
    res = (
        cand.join(g, on=['feed_id', 'c'], how='left')
        .join(pop, on='c', how='left')
        .with_columns(
            pl.col('covis_sum', 'covis_max', 'covis_nh', 'covis_sum5', 'cpop').fill_null(0),
            pl.col('covis_first_pos').fill_null(99),
        )
        .with_columns((pl.col('covis_sum') / (pl.col('cpop') + 5)).alias('covis_lift'))
    )
    res = res.rename({'c': 'item_id'}).drop('user_id').with_columns(pl.exclude('feed_id', 'item_id').cast(pl.Float32))
    res.write_parquet(OUT / f'{split}{tag}.parquet')
    print(
        split,
        res.height,
        res.select(
            (pl.col('covis_sum') > 0).mean().alias('cov'), (pl.col('cpop') > 0).mean().alias('pop_cov')
        ).to_dicts(),
        flush=True,
    )


@main.command()
@click.option('--threads', type=int, default=8)
def valcv(threads):
    import lightgbm as lgb

    parts = []
    for f in sorted((ROOT / 'feats_v1/val').glob('*.parquet')):
        d = pl.concat([pl.read_parquet(f), pl.read_parquet(ROOT / 'feats_v1s/val' / f.name)], how='horizontal')
        parts.append(pl.concat([d, b_feats(d)], how='horizontal'))
    va = pl.concat(parts, how='vertical_relaxed')
    cv = (
        pl.read_parquet(OUT / 'val.parquet')
        .with_columns(pl.col('feed_id').cast(va['feed_id'].dtype), pl.col('item_id').cast(va['item_id'].dtype))
        .unique(['feed_id', 'item_id'])
    )
    va = va.with_row_index('_r').join(cv, on=['feed_id', 'item_id'], how='left').sort('_r').drop('_r')
    new = [c for c in cv.columns if c not in ('feed_id', 'item_id')]
    non = {'feed_id', 'item_id', 'target', 'pos', 'timestamp', 'item_in_hist'}
    base = [c for c in va.columns if c not in non and c not in new]
    g, y = va['feed_id'].to_numpy(), va['target'].to_numpy()
    feeds = np.unique(g)
    fold = dict(zip(feeds, np.random.default_rng(0).integers(0, 5, len(feeds))))
    fo = np.array([fold[x] for x in g])
    params = dict(
        objective='lambdarank',
        metric='ndcg',
        eval_at=[30],
        learning_rate=0.05,
        num_leaves=31,
        min_data_in_leaf=200,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=1,
        lambda_l2=10,
        verbose=-1,
        num_threads=threads,
    )

    def runs(gr):
        st = np.r_[0, np.flatnonzero(gr[1:] != gr[:-1]) + 1]
        return np.diff(np.r_[st, len(gr)])

    res, per = {}, {}
    for name, cols in (('B', base), ('B+covis', base + new)):
        X = va.select(cols).cast(pl.Float32).to_numpy()
        oof = np.zeros(len(y))
        for k in range(5):
            tr, te = fo != k, fo == k
            m = lgb.train(
                params,
                lgb.Dataset(X[tr], y[tr], group=runs(g[tr]), feature_name=cols, categorical_feature=['category_id']),
                300,
            )
            oof[te] = m.predict(X[te])
        per[name] = ndcg_per_feed(g, y, oof + 1e-9 * np.random.default_rng(1).random(len(y)))[1]['ndcg']
        res[name] = float(per[name].mean())
        if name != 'B':
            res['minus_B'] = bootstrap_ci(per[name], per['B'])
            gain = m.feature_importance('gain')
            res['covis_gain'] = {c: round(float(x / gain.sum()), 4) for c, x in zip(cols, gain) if c in new}
        print(name, json.dumps(res), flush=True)
    (OUT / 'valcv.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
