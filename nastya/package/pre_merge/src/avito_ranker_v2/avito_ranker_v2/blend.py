from __future__ import annotations

import argparse

import numpy as np
import polars as pl

from . import common as C
from .model import Store

W = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(
        prog='avito-ranker-v2 blend', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('tag')
    ap.add_argument('--write', type=float, default=None)
    a = ap.parse_args(argv)
    va = Store(C.STORE / 'val')
    base = pl.DataFrame(
        {
            'feed_id': np.repeat(va.feed_id, va.M).astype(np.int64),
            'item_id': va.item.astype(np.int64),
            'target': va.tgt,
            'B': C.msk_day(np.repeat(va.ts, va.M)) >= C.VAL_B_DAY,
        }
    )
    d = (
        base.with_row_index('r')
        .join(
            pl.read_parquet(C.ART / 'key8_val.parquet').select('feed_id', 'item_id', 'key8'),
            on=['feed_id', 'item_id'],
            how='left',
        )
        .join(pl.read_parquet(C.ART / f'v2_{a.tag}_val.parquet'), on=['feed_id', 'item_id'], how='left')
        .sort('r')
    )
    assert d['key8'].null_count() == 0 and d['score'].null_count() == 0
    d = d.with_columns(r0=pl.col('key8').rank().over('feed_id'), r1=pl.col('score').rank().over('feed_id'))
    fe, t, Bm = d['feed_id'].to_numpy(), d['target'].to_numpy(), d['B'].to_numpy()
    r0, r1 = d['r0'].to_numpy(), d['r1'].to_numpy()
    jit = 1e-6 * np.random.default_rng(0).random(len(d))
    gain = {}
    for w in W:
        mix = (1 - w) * r0 + w * r1 + jit
        for h, m in (('A', ~Bm), ('B', Bm)):
            gain[(w, h)] = float(C.ndcg_per_feed(fe[m], mix[m], t[m]).mean())
    for h, m in (('A', ~Bm), ('B', Bm)):
        alone = float(C.ndcg_per_feed(fe[m], r1[m] + jit[m], t[m]).mean())
        print(
            f'val-{h}: key {gain[(0.0, h)]:.5f}  v2 alone {alone:.5f}  | '
            + '  '.join(f'w{w}: {gain[(w, h)] - gain[(0.0, h)]:+.5f}' for w in W[1:])
        )
    out = {}
    for fit, judge in (('A', 'B'), ('B', 'A')):
        w = max(W, key=lambda x: gain[(x, fit)])
        out[f'{fit}->{judge}'] = (w, gain[(w, judge)] - gain[(0.0, judge)])
        print(f'A17 {fit}->{judge}: w picked on val-{fit} = {w}, gain on val-{judge} {out[f"{fit}->{judge}"][1]:+.5f}')
    ws = np.array(W[1:])
    y = np.array([(gain[(w, 'A')] + gain[(w, 'B')] - gain[(0.0, 'A')] - gain[(0.0, 'B')]) / 2 for w in W[1:]])
    g, fourB = np.linalg.lstsq(np.stack([ws, ws * (1 - ws)], 1), y, rcond=None)[0]
    best = (g + fourB) ** 2 / (4 * fourB) if fourB > 0 and g > -fourB else 0.0
    print(
        f'frontier fit: g {g:+.5f}, 4B {fourB:.4f} (B {fourB / 4:.4f}); break-even g = -4B; best gain (g+4B)^2/16B = {best:.5f}'
    )
    out['frontier'] = (float(g), float(fourB), float(best))
    if a.write is not None:
        te = (
            pl.read_parquet(C.ART / 'key8_test.parquet')
            .select('feed_id', 'item_id', 'key8')
            .join(pl.read_parquet(C.ART / f'v2_{a.tag}_test.parquet'), on=['feed_id', 'item_id'], how='left')
        )
        assert te['score'].null_count() == 0
        te = te.with_columns(
            score=(1 - a.write) * pl.col('key8').rank().over('feed_id')
            + a.write * pl.col('score').rank().over('feed_id')
        )
        path = C.art(f'mix_v2_{a.tag}_w{a.write:g}_test.parquet')
        te.select('feed_id', 'item_id', 'score').write_parquet(path)
        print('written', path)
    return out
