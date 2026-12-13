"""Сырые parquet -> плоские npy. Запуск: python build_data.py val test train
Выход: ./data/cup3/<part>/<name>.npy ; ленты в порядке файлов (part-00000..), порядок кандидатов исходный.
"""

import os, sys, glob, time, resource

os.environ.setdefault('POLARS_MAX_THREADS', '4')
import numpy as np, polars as pl
from multiprocessing import Pool

RAW = os.environ.get('RAW_DIR', './data/competition')
OUT = os.environ.get('CUP3_DATA', './data/cup3')
TMP = os.environ.get('CUP3_TMP', './data/_cup3_chunks')
EOFF = {'train': 0, 'val': 81557944, 'test': 81557944 + 2516711}
GROUP = 16


def flat(df, c, dtype):
    s = df[c]
    n = int(s.list.len().sum())
    x = s.explode().drop_nulls().to_numpy()
    assert len(x) == n, (c, len(x), n)
    return np.ascontiguousarray(x.astype(dtype, copy=False))


def work(a):
    part, g, files = a
    resource.setrlimit(resource.RLIMIT_AS, (24 << 30, 24 << 30))
    df = pl.concat([pl.read_parquet(f) for f in files])
    o = {}
    o['feed_id'] = df['feed_id'].to_numpy().astype(np.int32)
    o['ts'] = df['timestamp'].to_numpy().astype(np.int32)
    o['user_id'] = df['user_id'].to_numpy().astype(np.int32)
    o['c_len'] = df['item_id'].list.len().to_numpy().astype(np.int32)
    o['h_len'] = df['history__item_id'].list.len().to_numpy().astype(np.int32)
    ue = flat(df, 'user_embedding', np.int8)
    o['uemb'] = ue.reshape(len(df), 128)
    o['c_item'] = flat(df, 'item_id', np.int32)
    e = flat(df, 'item_id__embedding_idx', np.int32)
    o['c_eidx'] = np.where(e >= 0, e + EOFF[part], -1).astype(np.int32)
    o['c_cat'] = flat(df, 'category_id', np.int8)
    o['c_f'] = np.stack([flat(df, f'f{i}', np.float32) for i in range(1, 6)], 1)
    if 'target' in df.columns:
        o['c_y'] = flat(df, 'target', np.int8)
    if 'pos' in df.columns:
        o['c_pos'] = flat(df, 'pos', np.int16)
    o['h_item'] = flat(df, 'history__item_id', np.int32)
    e = flat(df, 'history__item_id__embedding_idx', np.int32)
    o['h_eidx'] = np.where(e >= 0, e + EOFF[part], -1).astype(np.int32)
    o['h_cat'] = flat(df, 'history__category_id', np.int8)
    o['h_et'] = flat(df, 'history__event_type', np.int8)
    o['h_es'] = flat(df, 'history__event_source', np.int8)
    nc, nh = int(o['c_len'].sum()), int(o['h_len'].sum())
    for k, v in o.items():
        if k.startswith('c_') and k != 'c_len':
            assert len(v) == nc, k
        if k.startswith('h_') and k != 'h_len':
            assert len(v) == nh, k
        np.save(f'{TMP}/{part}_{g:03d}_{k}.npy', v)
    return part, g, len(df), nc, nh, sorted(o)


if __name__ == '__main__':
    os.makedirs(TMP, exist_ok=True)
    for part in sys.argv[1:] or ['val', 'test', 'train']:
        t0 = time.time()
        fs = sorted(glob.glob(f'{RAW}/{part}/impressions/part-*.parquet'))
        assert len(fs) == (512 if part == 'train' else 64), len(fs)
        jobs = [(part, g, fs[i : i + GROUP]) for g, i in enumerate(range(0, len(fs), GROUP))]
        with Pool(6) as p:
            res = []
            for r in p.imap(work, jobs):
                res.append(r)
                print(part, r[1], r[2:5], f'{time.time() - t0:.0f}s', flush=True)
        keys = res[0][5]
        os.makedirs(f'{OUT}/{part}', exist_ok=True)
        for k in keys:
            arrs = [np.load(f'{TMP}/{part}_{g:03d}_{k}.npy', mmap_mode='r') for g in range(len(jobs))]
            n = sum(len(a) for a in arrs)
            out = np.lib.format.open_memmap(f'{OUT}/{part}/{k}.npy', 'w+', arrs[0].dtype, (n,) + arrs[0].shape[1:])
            i = 0
            for a in arrs:
                out[i : i + len(a)] = a
                i += len(a)
            out.flush()
            del out
            for g in range(len(jobs)):
                os.remove(f'{TMP}/{part}_{g:03d}_{k}.npy')
        print(
            part,
            'DONE feeds',
            sum(r[2] for r in res),
            'cands',
            sum(r[3] for r in res),
            'hist',
            sum(r[4] for r in res),
            f'{time.time() - t0:.0f}s',
            flush=True,
        )
