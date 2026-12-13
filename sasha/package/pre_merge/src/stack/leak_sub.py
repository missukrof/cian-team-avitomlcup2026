"""Постобработка любого сабмита утечкой поздних лент: кандидат ленты A есть в истории более поздней ленты B того же пользователя
(user_id > 0, ленты val+test, товара нет в истории самой A) → наверх ленты (val: 184 строки / 110 лент, CTR 93.5%, +0.0047 к final_daym);
обратное правило: кандидат A снова кандидат более поздней ленты B → вниз (val: CTR 0, эффект ≈0). Порядок внутри поднятых — по исходному скору.
Проверка на val — cup/leak_val.py, cup/leak_val_neg.py (OOF смеси, A100).
python cup/leak_sub.py --sub submissions/final_daym.parquet --out submissions/final_daym_leak.parquet [--raw <data/competition>] [--md5 <md5 входа>]
"""

import hashlib, json, os
from pathlib import Path
import click
import numpy as np, polars as pl


@click.command()
@click.option('--sub', 'sub_path', required=True)
@click.option('--out', 'out_path', required=True)
@click.option('--raw', default=lambda: os.environ.get('AVITO_RAW', str(Path.home() / 'shared/sasha/avito_cup/data/competition')))
@click.option('--md5', 'md5_in', default='', help='сверить md5 входного сабмита')
def main(sub_path, out_path, raw, md5_in):
    RAW = Path(raw)

    def load(split):
        return pl.concat(
            [
                pl.read_parquet(p, columns=['feed_id', 'user_id', 'timestamp', 'item_id', 'history__item_id'])
                for p in sorted((RAW / split / 'impressions').glob('*.parquet'))
            ]
        )

    F = pl.concat([load('val'), load('test')])
    fe = F.select('feed_id', 'user_id', 'timestamp').filter(pl.col('user_id') > 0)
    pairs = (
        fe.join(fe, on='user_id', suffix='_b')
        .filter(pl.col('timestamp_b') > pl.col('timestamp'))
        .select('feed_id', 'feed_id_b')
    )
    cand = F.select('feed_id', pl.col('item_id').alias('x')).explode('x')
    hist = (
        F.select(pl.col('feed_id').alias('feed_id_b'), pl.col('history__item_id').alias('x'))
        .explode('x')
        .filter(pl.col('x') > 0)
        .unique()
    )
    own = (
        F.select('feed_id', pl.col('history__item_id').alias('x'))
        .explode('x')
        .filter(pl.col('x') > 0)
        .unique()
        .with_columns(pl.lit(1).alias('own'))
    )
    pos = (
        pairs.join(hist, on='feed_id_b')
        .join(cand, on=['feed_id', 'x'])
        .join(own, on=['feed_id', 'x'], how='left')
        .filter(pl.col('own').is_null())
        .select('feed_id', 'x')
        .unique()
        .with_columns(pl.lit(1, pl.Int8).alias('fp'))
    )
    neg = (
        pairs.join(cand.rename({'feed_id': 'feed_id_b'}), on='feed_id_b')
        .join(cand, on=['feed_id', 'x'])
        .select('feed_id', 'x')
        .unique()
        .with_columns(pl.lit(1, pl.Int8).alias('fn'))
    )
    s = pl.read_parquet(sub_path).with_row_index('r')
    if md5_in:
        assert hashlib.md5(Path(sub_path).read_bytes()).hexdigest() == md5_in, 'md5 входа не совпал'
    j = (
        s.join(pos.rename({'x': 'item_id'}), on=['feed_id', 'item_id'], how='left')
        .join(neg.rename({'x': 'item_id'}), on=['feed_id', 'item_id'], how='left')
        .sort('r')
        .with_columns(pl.col('fp').fill_null(0), pl.col('fn').fill_null(0))
    )
    assert j.height == s.height and (j['item_id'] == s['item_id']).all()
    j = j.with_columns(
        (
            pl.col('score').cast(pl.Float64) + 1e4 * pl.col('fp') - 1e4 * ((pl.col('fn') == 1) & (pl.col('fp') == 0))
        ).alias('new')
    )
    j = j.with_columns(pl.col('new').rank('ordinal').over('feed_id').cast(pl.Float32).alias('score2'))
    out = j.select('feed_id', 'item_id', pl.col('score2').alias('score'))
    # проверки
    ss = pl.read_parquet(RAW / 'sample_submission.parquet')
    assert out.height == 2904806 and out['score'].null_count() == 0
    assert (
        out.select('feed_id', 'item_id')
        .sort('feed_id', 'item_id')
        .equals(ss.select('feed_id', 'item_id').sort('feed_id', 'item_id'))
    )
    assert out.group_by('feed_id', 'score').len()['len'].max() == 1
    m = j.with_columns(pl.len().over('feed_id').alias('M'), pl.col('fp').sum().over('feed_id').alias('nfp'))
    top = m.filter(pl.col('fp') == 1).select((pl.col('score2') > pl.col('M') - pl.col('nfp')).all()).item()
    touched = j.filter((pl.col('fp') == 1) | (pl.col('fn') == 1))['feed_id'].unique()
    same = j.filter(~pl.col('feed_id').is_in(touched)).select((pl.col('score') == pl.col('score2')).all()).item()
    ts = F.filter(pl.col('feed_id').is_in(s['feed_id'].unique())).select('feed_id', 'timestamp').sort('timestamp')
    pub = set(ts['feed_id'][: int(round(0.3 * ts.height))].to_list())
    fpf = j.filter(pl.col('fp') == 1)['feed_id'].unique().to_list()
    p = Path(out_path)
    out.write_parquet(p, compression='zstd')
    r = {
        'rows': out.height,
        'pos_rows': int(j['fp'].sum()),
        'pos_feeds': len(fpf),
        'pos_feeds_public': sum(f in pub for f in fpf),
        'neg_only_rows': int(((j['fn'] == 1) & (j['fp'] == 0)).sum()),
        'flags_on_top': bool(top),
        'untouched_identical': bool(same),
        'md5': hashlib.md5(p.read_bytes()).hexdigest(),
    }
    print(json.dumps(r))


if __name__ == '__main__':
    main()
