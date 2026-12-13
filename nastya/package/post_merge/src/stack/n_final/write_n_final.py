import os
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
_ART = Path(
    os.environ.get('NASTYA_ART') or Path(os.environ.get('ARTIFACTS_ROOT') or HERE.parents[6]) / 'nastya/package'
)
BEST = _ART / 'pre_merge/best-solution'
WORK = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2]).resolve()
OUT.mkdir(parents=True, exist_ok=True)

KV = pl.read_parquet(_ART / 'post_merge/src/stack/n_final/inputs/val_keys_1125.parquet')
KT = pl.read_parquet(BEST / 'inputs/sample_submission.parquet').select('feed_id', 'item_id')


def store_keys(split):
    with np.load(BEST / f'inputs/store/{split}/feeds.npz') as f:
        fid, uid, ts, coff = f['feed_id'], f['user_id'], f['ts'], f['c_off']
    with np.load(BEST / f'inputs/store/{split}/cand.npz') as c:
        item = c['item']
        tgt = c['tgt'] if 'tgt' in c.files else None
    return (
        fid,
        uid,
        ts,
        coff,
        pl.DataFrame({'feed_id': np.repeat(fid, np.diff(coff)).astype(np.int32), 'item_id': item.astype(np.int32)}),
        tgt,
    )


def to_keys(keys, frame):
    j = keys.join(
        frame.with_columns(
            pl.col('feed_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32), pl.col('score').cast(pl.Float32)
        ),
        on=['feed_id', 'item_id'],
        how='left',
    )
    assert j.height == keys.height and j['score'].null_count() == 0 and j['score'].is_finite().all()
    return j


def put(name, val, test):
    for suf, keys, fr in (('val', KV, val), ('test', KT, test)):
        if fr is None:
            continue
        to_keys(keys, fr).write_parquet(OUT / f'{name}_{suf}.parquet')


vfid, vuid, vts, vcoff, vkey, vtgt = store_keys('val')
tfid, tuid, tts, tcoff, tkey, _ = store_keys('test')
W = np.load(WORK / '_work_final.npz')


put('final', vkey.with_columns(pl.Series('score', W['final_v'])), tkey.with_columns(pl.Series('score', W['final_t'])))
put(
    'final4', vkey.with_columns(pl.Series('score', W['final4_v'])), tkey.with_columns(pl.Series('score', W['final4_t']))
)
put('delta', vkey.with_columns(pl.Series('score', W['delta_v'])), tkey.with_columns(pl.Series('score', W['delta_t'])))
print('written:', sorted(p.name for p in OUT.glob('*.parquet')))
