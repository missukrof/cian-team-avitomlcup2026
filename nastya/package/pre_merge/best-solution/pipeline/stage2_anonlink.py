import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths as P

(P.WORK / 'home').mkdir(parents=True, exist_ok=True)
os.environ['HOME'] = str(P.WORK / 'home')
sys.path.insert(0, str(P.SRC / 'anonlink'))

import numpy as np
import polars as pl

import anonlink_layer as layer_mod
import raw_cache
from cache_utils import load


def build_cache():
    raw_cache.DATA = P.RAW
    if (raw_cache.OUT / 'test.npz').exists():
        print('cache exists:', (raw_cache.OUT / 'test.npz').relative_to(P.BEST))
        return
    sys.argv = ['raw_cache.py', 'test']
    raw_cache.main()


def main():
    build_cache()
    CACHE = layer_mod.CACHE
    l15 = layer_mod

    T = load('test')
    st = l15.scored_mask(T)
    lb, le = l15.bigram_links(T), l15.emb_links(T)
    up, down, used = l15.layer(T, lb + le, st)
    ub, _, usedb = l15.layer(T, lb, st)
    print(
        f'TEST: scored feeds touched {len(used)} (bigram {len(usedb)}); uid0 among them {(T["user_id"][used] == 0).sum()}; up rows {up.sum()}, down rows {down.sum()}'
    )
    pub = T['ts'] <= 1790497920
    print(f'   Public touched {pub[used].sum()}, Private {(~pub[used]).sum()}')
    keys = pl.DataFrame(
        {'feed_id': np.repeat(T['feed_id'], T['M']).astype(np.int64), 'item_id': T['item'].astype(np.int64)}
    ).with_row_index('r')
    for path in [str(P.FINAL6)]:
        sub = pl.read_parquet(path)
        j = keys.join(
            sub.with_columns(pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64)),
            on=['feed_id', 'item_id'],
            how='left',
        ).sort('r')
        assert j['score'].null_count() == 0
        s2 = l15.apply(T['code'], j['score'].to_numpy(), up, down)

        o = np.lexsort((s2, T['code']))
        rk = np.empty(len(s2))
        rk[o] = np.arange(len(s2)) - np.repeat(T['coff'][:-1], T['M'])
        out = keys.drop('r').with_columns(pl.Series('score', (rk / 4096.0).astype(np.float32)))
        res = (
            sub.select('feed_id', 'item_id')
            .with_row_index('_i')
            .join(
                out.with_columns(
                    pl.col('feed_id').cast(sub['feed_id'].dtype), pl.col('item_id').cast(sub['item_id'].dtype)
                ),
                on=['feed_id', 'item_id'],
                how='left',
            )
            .sort('_i')
            .drop('_i')
        )
        assert res.height == sub.height and res['score'].null_count() == 0

        same = np.isin(T['code'], np.array(used, dtype=np.int64), invert=True)
        a0 = j['score'].to_numpy()[same]
        a1 = s2[same]
        oc = T['code'][same]
        r0 = np.lexsort((a0, oc))
        r1 = np.lexsort((a1, oc))
        assert np.array_equal(r0, r1), 'order changed outside touched feeds'
        outp = os.path.join(CACHE, os.path.basename(path).replace('.parquet', '_anonlink.parquet'))
        res.write_parquet(outp)
        print('saved', os.path.relpath(outp, P.BEST), res.height)

    P.OUTPUTS.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(outp, P.FINAL)
    np.savez(P.ANON_MASK, up=up, down=down)
    print('final file:', P.FINAL.relative_to(P.BEST))


if __name__ == '__main__':
    main()
