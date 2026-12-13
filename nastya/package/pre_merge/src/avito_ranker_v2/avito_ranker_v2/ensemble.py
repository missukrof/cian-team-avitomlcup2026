from __future__ import annotations

import argparse
import itertools

import numpy as np
import polars as pl

from . import common as C
from .infer import write_submission
from .model import Store


def standardise(col: str, mode: str) -> pl.Expr:
    if mode == 'rank':
        return pl.col(col).rank().over('feed_id') / pl.len().over('feed_id')
    sd = pl.col(col).std().over('feed_id')
    return ((pl.col(col) - pl.col(col).mean().over('feed_id')) / pl.when(sd > 0).then(sd).otherwise(1.0)).fill_null(0.0)


def combine(tags: list[str], split: str, mode: str) -> pl.DataFrame:
    base = None
    for i, t in enumerate(tags):
        f = pl.read_parquet(C.ART / f'v2_{t}_{split}.parquet').select(
            'feed_id', 'item_id', pl.col('score').alias(f's{i}')
        )
        base = f if base is None else base.join(f, on=['feed_id', 'item_id'], how='inner')
        assert base.height == f.height, f'{t}: rows of {split} differ from the other members'
    base = base.with_columns([standardise(f's{i}', mode).alias(f'z{i}') for i in range(len(tags))])
    return base.with_columns(score=pl.mean_horizontal([f'z{i}' for i in range(len(tags))]).cast(pl.Float32))


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(
        prog='avito-ranker-v2 ensemble', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('out')
    ap.add_argument('tags', nargs='+')
    ap.add_argument('--mode', default='z', choices=['z', 'rank'])
    a = ap.parse_args(argv)
    va = Store(C.STORE / 'val')
    ref = pl.DataFrame(
        {
            'feed_id': np.repeat(va.feed_id, va.M).astype(np.int64),
            'item_id': va.item.astype(np.int64),
            't': va.tgt,
            'B': C.msk_day(np.repeat(va.ts, va.M)) >= C.VAL_B_DAY,
        }
    )
    v = ref.with_row_index('r').join(combine(a.tags, 'val', a.mode), on=['feed_id', 'item_id'], how='left').sort('r')
    assert v['score'].null_count() == 0, 'members do not cover the val store'
    fe, t, Bm = v['feed_id'].to_numpy(), v['t'].to_numpy(), v['B'].to_numpy()
    rep = {}
    for name, col in [(tg, f's{i}') for i, tg in enumerate(a.tags)] + [(a.out, 'score')]:
        s = v[col].to_numpy()
        rep[name] = {h: round(float(C.ndcg_per_feed(fe[m], s[m], t[m]).mean()), 5) for h, m in (('A', ~Bm), ('B', Bm))}
        rep[name]['mean'] = round((rep[name]['A'] + rep[name]['B']) / 2, 5)
        print(f'{name:24s} val-A {rep[name]["A"]:.5f}  val-B {rep[name]["B"]:.5f}  mean {rep[name]["mean"]:.5f}')
    if len(a.tags) > 1:
        rk = v.select(
            [
                (pl.col(f's{i}').rank().over('feed_id') / pl.len().over('feed_id')).alias(f'r{i}')
                for i in range(len(a.tags))
            ]
        )
        rho = [
            float(np.corrcoef(rk[f'r{i}'], rk[f'r{j}'])[0, 1]) for i, j in itertools.combinations(range(len(a.tags)), 2)
        ]
        print(f'mean within-feed rank correlation between members {np.mean(rho):.4f}')
        rep['member_rho'] = round(float(np.mean(rho)), 4)
    v.select('feed_id', 'item_id', 'score').write_parquet(C.art(f'v2_{a.out}_val.parquet'))
    te = combine(a.tags, 'test', a.mode).select('feed_id', 'item_id', 'score')
    te.write_parquet(C.art(f'v2_{a.out}_test.parquet'))
    write_submission(te, C.art(f'sub_v2_{a.out}.parquet'))
    print(f'written v2_{a.out}_val/test.parquet, sub_v2_{a.out}.parquet')
    return rep
