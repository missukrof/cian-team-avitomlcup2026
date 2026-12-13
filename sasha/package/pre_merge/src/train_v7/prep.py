# v7 data prep: parquet -> flat numpy arrays (CSR by feed), feeds sorted by (timestamp, feed_id).
# Usage: python prep.py <part> <out_dir> [workers]
# Output (out_dir/<part>/):
#   feed: feed_id i32, ts i32, user_id i32, c_off i64[F+1], h_off i64[F+1], uemb i8[F,128]
#   cand: c_item i32, c_eidx i32, c_cat i8, c_f f32[N,5], c_tgt i8 (train/val), c_pos i16 (train)
#   hist: h_item i32, h_eidx i32, h_cat i8, h_et i8, h_es i8
import sys, os, glob, time
import numpy as np
import pyarrow.parquet as pq
import pyarrow.compute as pc
import pyarrow as pa
from multiprocessing import Pool

D = os.environ.get('RAW_DIR', './data/competition')


def flat(col):
    a = col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col
    lens = pc.fill_null(pc.list_value_length(a), 0).to_numpy(zero_copy_only=False).astype(np.int64)
    vals = pc.list_flatten(a).to_numpy(zero_copy_only=False)
    assert vals.shape[0] == lens.sum(), (vals.shape, lens.sum())
    return vals, lens


def read_one(path):
    t = pq.read_table(path)
    names = t.column_names
    out = {}
    out['feed_id'] = t.column('feed_id').to_numpy().astype(np.int32)
    out['ts'] = t.column('timestamp').to_numpy().astype(np.int32)
    out['user_id'] = t.column('user_id').to_numpy().astype(np.int32)
    ue, ul = flat(t.column('user_embedding'))
    assert (ul == 128).all()
    out['uemb'] = ue.astype(np.int8).reshape(-1, 128)
    c_item, cl = flat(t.column('item_id'))
    out['c_item'] = c_item.astype(np.int32)
    out['c_len'] = cl
    for src, dst, dt in [('item_id__embedding_idx', 'c_eidx', np.int32), ('category_id', 'c_cat', np.int8)]:
        v, l = flat(t.column(src))
        assert (l == cl).all()
        out[dst] = v.astype(dt)
    fs = []
    for k in ['f1', 'f2', 'f3', 'f4', 'f5']:
        v, l = flat(t.column(k))
        assert (l == cl).all()
        fs.append(v.astype(np.float32))
    out['c_f'] = np.stack(fs, 1)
    if 'target' in names:
        v, l = flat(t.column('target'))
        assert (l == cl).all()
        out['c_tgt'] = v.astype(np.int8)
    if 'pos' in names:
        v, l = flat(t.column('pos'))
        assert (l == cl).all()
        out['c_pos'] = v.astype(np.int16)
    h_item, hl = flat(t.column('history__item_id'))
    out['h_item'] = h_item.astype(np.int32)
    out['h_len'] = hl
    for src, dst, dt in [
        ('history__item_id__embedding_idx', 'h_eidx', np.int32),
        ('history__category_id', 'h_cat', np.int8),
        ('history__event_type', 'h_et', np.int8),
        ('history__event_source', 'h_es', np.int8),
    ]:
        v, l = flat(t.column(src))
        assert (l == hl).all(), src
        out[dst] = v.astype(dt)
    return out


def csr_gather(off, perm):
    # rows of segments in order perm
    lens = (off[1:] - off[:-1])[perm]
    starts = off[:-1][perm]
    new_off = np.zeros(len(perm) + 1, np.int64)
    np.cumsum(lens, out=new_off[1:])
    idx = np.repeat(starts - new_off[:-1], lens) + np.arange(new_off[-1], dtype=np.int64)
    return idx, new_off


def main():
    part, out_dir = sys.argv[1], sys.argv[2]
    nw = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    files = sorted(glob.glob(f'{D}/{part}/impressions/*.parquet'))
    t0 = time.time()
    with Pool(nw) as p:
        chunks = p.map(read_one, files, chunksize=1)
    print(part, 'read', len(files), 'files', round(time.time() - t0, 1), 's', flush=True)
    keys = chunks[0].keys()
    cat = {k: np.concatenate([c[k] for c in chunks]) for k in keys}
    del chunks
    F = len(cat['feed_id'])
    c_off0 = np.zeros(F + 1, np.int64)
    np.cumsum(cat['c_len'], out=c_off0[1:])
    h_off0 = np.zeros(F + 1, np.int64)
    np.cumsum(cat['h_len'], out=h_off0[1:])
    perm = np.lexsort((cat['feed_id'], cat['ts']))
    od = os.path.join(out_dir, part)
    os.makedirs(od, exist_ok=True)
    for k in ['feed_id', 'ts', 'user_id', 'uemb']:
        np.save(f'{od}/{k}.npy', cat[k][perm])
    ci, c_off = csr_gather(c_off0, perm)
    np.save(f'{od}/c_off.npy', c_off)
    for k in ['c_item', 'c_eidx', 'c_cat', 'c_f', 'c_tgt', 'c_pos']:
        if k in cat:
            np.save(f'{od}/{k}.npy', cat[k][ci])
            del cat[k]
    del ci
    hi, h_off = csr_gather(h_off0, perm)
    np.save(f'{od}/h_off.npy', h_off)
    for k in ['h_item', 'h_eidx', 'h_cat', 'h_et', 'h_es']:
        np.save(f'{od}/{k}.npy', cat[k][hi])
        del cat[k]
    print(
        part,
        'feeds',
        F,
        'cands',
        int(c_off[-1]),
        'hist',
        int(h_off[-1]),
        'time',
        round(time.time() - t0, 1),
        's',
        flush=True,
    )


if __name__ == '__main__':
    main()
