"""Raw parquet -> compact numpy arrays (per part), feeds sorted by (timestamp, feed_id).

Output dir ./tmp/cup2/data/{part}/:
  feed_id.npy int32[N], ts.npy int32[N], user_id.npy int32[N], user_emb.npy int8[N,128]
  c_off.npy int64[N+1], h_off.npy int64[N+1]
  c_item int32[C], c_emb int32[C] (GLOBAL row in emb_all.i8; -1 = missing), c_cat int8[C], c_f float16[C,5],
  c_target int8[C] (train/val), c_pos int16[C] (train)
  h_item int32[E], h_emb int32[E] (GLOBAL; -1 missing), h_cat int8[E], h_type int8[E], h_src int8[E]
Global emb table = concat(train, val, test) tables: offsets 0, 81557944, 81557944+2516711.
"""

import os, sys, glob, time
import numpy as np
import polars as pl
from concurrent.futures import ProcessPoolExecutor

RAW = os.path.expanduser(os.environ.get('AVITO_RAW', '.'))
OUT = './tmp/cup2/data'
CH = './tmp/cup2/chunks'
EMB_OFF = {'train': 0, 'val': 81557944, 'test': 81557944 + 2516711}
CAND = ['item_id', 'item_id__embedding_idx', 'category_id', 'f1', 'f2', 'f3', 'f4', 'f5', 'target', 'pos']
HIST = [
    'history__item_id',
    'history__item_id__embedding_idx',
    'history__category_id',
    'history__event_type',
    'history__event_source',
]


def flat(s):
    a = s.rechunk().to_arrow()
    v = a.flatten()
    assert v.null_count == 0
    return v.to_numpy(zero_copy_only=False)


def proc(args):
    part, i, path = args
    out = f'{CH}/{part}_{i:04d}.npz'
    if os.path.exists(out):
        return out
    df = pl.read_parquet(path)
    d = {}
    d['feed_id'] = df['feed_id'].to_numpy()
    d['ts'] = df['timestamp'].to_numpy()
    d['user_id'] = df['user_id'].to_numpy()
    ue = flat(df['user_embedding'])
    assert len(ue) == len(df) * 128
    d['user_emb'] = ue.reshape(len(df), 128).astype(np.int8)
    d['M'] = df['item_id'].list.len().to_numpy().astype(np.int32)
    d['H'] = df['history__item_id'].list.len().to_numpy().astype(np.int32)
    for c in CAND + HIST:
        if c in df.columns:
            d[c] = flat(df[c])
    for c in CAND:
        if c in d:
            assert len(d[c]) == d['M'].sum(), c
    for c in HIST:
        assert len(d[c]) == d['H'].sum(), c
    np.savez(out + '.tmp.npz', **d)
    os.replace(out + '.tmp.npz', out)
    return out


def gather_ragged(off_old, order):
    """element index for reordering ragged data so that feeds follow `order`."""
    lens = (off_old[1:] - off_old[:-1])[order]
    starts = off_old[:-1][order]
    new_off = np.zeros(len(order) + 1, np.int64)
    np.cumsum(lens, out=new_off[1:])
    idx = np.arange(new_off[-1], dtype=np.int64) + np.repeat(starts - new_off[:-1], lens)
    return new_off, idx


def merge(part):
    t0 = time.time()
    fs = sorted(glob.glob(f'{CH}/{part}_*.npz'))
    ch = [np.load(f) for f in fs]
    cat = lambda k: np.concatenate([c[k] for c in ch])
    feed_id, ts, user_id = cat('feed_id'), cat('ts'), cat('user_id')
    M, H = cat('M').astype(np.int64), cat('H').astype(np.int64)
    order = np.lexsort((feed_id, ts))
    c_off0 = np.zeros(len(M) + 1, np.int64)
    np.cumsum(M, out=c_off0[1:])
    h_off0 = np.zeros(len(H) + 1, np.int64)
    np.cumsum(H, out=h_off0[1:])
    c_off, cidx = gather_ragged(c_off0, order)
    h_off, hidx = gather_ragged(h_off0, order)
    o = f'{OUT}/{part}'
    os.makedirs(o, exist_ok=True)
    sv = lambda n, a: np.save(f'{o}/{n}.npy', a)
    sv('feed_id', feed_id[order])
    sv('ts', ts[order])
    sv('user_id', user_id[order])
    sv('user_emb', cat('user_emb')[order])
    sv('c_off', c_off)
    sv('h_off', h_off)
    print(part, 'feeds', len(order), 'cands', c_off[-1], 'hist', h_off[-1], time.time() - t0, flush=True)
    off = EMB_OFF[part]

    def emb(a):
        a = a.astype(np.int64)
        return np.where(a >= 0, a + off, -1).astype(np.int32)

    sv('c_item', cat('item_id')[cidx])
    sv('c_emb', emb(cat('item_id__embedding_idx')[cidx]))
    sv('c_cat', cat('category_id')[cidx].astype(np.int8))
    f = np.stack([cat(f'f{j}')[cidx] for j in range(1, 6)], 1)
    sv('c_f', f.astype(np.float16))
    del f
    if part != 'test':
        sv('c_target', cat('target')[cidx].astype(np.int8))
    if part == 'train':
        sv('c_pos', cat('pos')[cidx].astype(np.int16))
    print(part, 'cands done', time.time() - t0, flush=True)
    sv('h_item', cat('history__item_id')[hidx])
    sv('h_emb', emb(cat('history__item_id__embedding_idx')[hidx]))
    sv('h_cat', cat('history__category_id')[hidx].astype(np.int8))
    sv('h_type', cat('history__event_type')[hidx].astype(np.int8))
    sv('h_src', cat('history__event_source')[hidx].astype(np.int8))
    print(part, 'done', time.time() - t0, flush=True)


if __name__ == '__main__':
    parts = sys.argv[1:] or ['val', 'test', 'train']
    os.makedirs(CH, exist_ok=True)
    for part in parts:
        fs = sorted(glob.glob(f'{RAW}/{part}/impressions/*.parquet'))
        t0 = time.time()
        with ProcessPoolExecutor(20) as ex:
            list(ex.map(proc, [(part, i, f) for i, f in enumerate(fs)], chunksize=1))
        print(part, 'chunks', len(fs), time.time() - t0, flush=True)
        merge(part)
