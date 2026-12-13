from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import polars as pl

from . import common as C


def store_tag(split: str, files: str | None) -> str:
    if not files:
        return split
    a, b = map(int, files.split(':'))
    return f'{split}_{a}_{b}'


def build_store(split: str, files: str | None = None, global_emb: bool = False, force: bool = False, log=print) -> Path:
    """split: train | val | test; files 'A:B' = a range of the split's sorted parquet files (train chunks)"""
    tag = store_tag(split, files)
    out = C.STORE / tag
    if (out / '.done').exists() and not force:
        log(f'{tag}: ready, skipped (force=True rebuilds)')
        return out
    paths = C.impression_files(split)
    if not paths:
        raise FileNotFoundError(f'no parquet files in {C.DATA / split / "impressions"}')
    if files:
        a, b = map(int, files.split(':'))
        paths = paths[a:b]
    out.mkdir(parents=True, exist_ok=True)
    (out / '.done').unlink(missing_ok=True)
    t0 = time.time()
    has_t, has_p = split != 'test', split == 'train'
    F, Cs, H = [], [], []
    for p in paths:
        d = pl.read_parquet(p)
        M = d['item_id'].list.len().to_numpy()
        L = d['history__item_id'].list.len().to_numpy()
        F.append(
            dict(
                feed_id=d['feed_id'].to_numpy(),
                ts=d['timestamp'].to_numpy(),
                user_id=d['user_id'].to_numpy(),
                M=M,
                L=L,
                uemb=np.stack(d['user_embedding'].to_list()).astype(np.int8),
            )
        )
        cc = d.select(
            pl.col('item_id').explode(),
            pl.col('item_id__embedding_idx').explode(),
            pl.col('category_id').explode(),
            *[pl.col(f'f{i}').explode() for i in range(1, 6)],
            *([pl.col('target').explode()] if has_t else []),
            *([pl.col('pos').explode()] if has_p else []),
        )
        Cs.append(
            dict(
                item=cc['item_id'].to_numpy(),
                eidx=cc['item_id__embedding_idx'].to_numpy(),
                cat=cc['category_id'].to_numpy(),
                f=np.stack([cc[f'f{i}'].to_numpy() for i in range(1, 6)], 1).astype(np.float32),
                tgt=cc['target'].to_numpy() if has_t else np.zeros(len(cc), np.int8),
                pos=cc['pos'].to_numpy() if has_p else np.full(len(cc), -1, np.int16),
            )
        )
        hh = d.select(
            pl.col('history__item_id').explode(),
            pl.col('history__item_id__embedding_idx').explode(),
            pl.col('history__category_id').explode(),
            pl.col('history__event_type').explode(),
            pl.col('history__event_source').explode(),
        ).drop_nulls('history__item_id')
        H.append(
            dict(
                eidx=hh['history__item_id__embedding_idx'].to_numpy(),
                cat=hh['history__category_id'].to_numpy(),
                typ=hh['history__event_type'].to_numpy(),
                src=hh['history__event_source'].to_numpy(),
            )
        )
        assert len(H[-1]['eidx']) == L.sum() and len(Cs[-1]['item']) == M.sum()
    cat = lambda lst, k: np.concatenate([x[k] for x in lst])
    M, L = cat(F, 'M'), cat(F, 'L')
    np.savez(
        out / 'feeds.npz',
        feed_id=cat(F, 'feed_id'),
        ts=cat(F, 'ts'),
        user_id=cat(F, 'user_id'),
        uemb=cat(F, 'uemb'),
        c_off=np.r_[0, np.cumsum(M)].astype(np.int64),
        h_off=np.r_[0, np.cumsum(L)].astype(np.int64),
    )
    cand = {k: cat(Cs, k) for k in Cs[0]}
    hist = {k: cat(H, k) for k in H[0]}
    del F, Cs, H
    log(f'{tag}: feeds {len(M)}, candidates {M.sum()}, history events {L.sum()} ({time.time() - t0:.0f}s)')
    if global_emb:
        (out / 'emb_split.txt').write_text(split)
        (out / 'emb.npy').unlink(missing_ok=True)
    else:
        E = C.emb_table(split)
        ref = np.unique(np.concatenate([cand['eidx'], hist['eidx']]))
        ref = ref[ref >= 0]
        sub = np.empty((len(ref), E.shape[1]), E.dtype)
        for k in range(0, len(ref), 1 << 20):
            sub[k : k + (1 << 20)] = E[ref[k : k + (1 << 20)]]
        np.save(out / 'emb.npy', sub)
        remap = lambda e: np.where(e >= 0, np.searchsorted(ref, np.maximum(e, 0)), -1).astype(np.int32)
        cand['eidx'], hist['eidx'] = remap(cand['eidx']), remap(hist['eidx'])
        (out / 'emb_split.txt').unlink(missing_ok=True)
        log(f'{tag}: embedding sub-table {len(ref)} rows ({time.time() - t0:.0f}s)')
    np.savez(out / 'cand.npz', **cand)
    np.savez(out / 'hist.npz', **hist)
    (out / 'xc.npy').unlink(missing_ok=True)
    (out / 'xc16.npy').unlink(missing_ok=True)
    (out / '.done').write_text(time.strftime('%F %T'))
    return out
