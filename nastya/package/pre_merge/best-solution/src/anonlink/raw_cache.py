import glob
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl

DATA = Path(__file__).resolve().parents[2] / 'inputs/raw'
OUT = Path(os.environ.get('HOME', '.')) / 'anonlink_cache'
OUT.mkdir(parents=True, exist_ok=True)


def main():
    arg = sys.argv[1]
    if arg.startswith('train'):
        _, a, b = arg.split(':')
        split, sel, tag = 'train', slice(int(a), int(b)), f'train_{a}_{b}'
    else:
        split, sel, tag = arg, slice(None), arg
    files = sorted(glob.glob(str(DATA / split / 'impressions/*.parquet')))[sel]
    fe, ca, hi, ue = [], [], [], []
    for pi, f in enumerate(files):
        part = int(Path(f).name.split('-')[1])
        df = pl.read_parquet(f).with_row_index('row')
        M = df['item_id'].list.len().to_numpy()
        H = df['history__item_id'].list.len().to_numpy()
        fe.append(
            pl.DataFrame(
                {
                    'feed_id': df['feed_id'],
                    'ts': df['timestamp'],
                    'user_id': df['user_id'],
                    'part': np.full(len(df), part, np.int16),
                    'row': df['row'].cast(pl.Int32),
                    'M': M.astype(np.int32),
                    'H': H.astype(np.int32),
                }
            )
        )
        cc = ['item_id', 'item_id__embedding_idx', 'category_id', 'f1', 'f2', 'f3', 'f4', 'f5'] + [
            c for c in ('target', 'pos') if c in df.columns
        ]
        ca.append(df.select(cc).explode(cc))
        hc = [
            'history__item_id',
            'history__category_id',
            'history__event_type',
            'history__event_source',
            'history__item_id__embedding_idx',
        ]
        hi.append(df.filter(pl.col('history__item_id').list.len() > 0).select(hc).explode(hc))
        ue.append(np.stack(df['user_embedding'].to_numpy()).astype(np.int8) if len(df) else np.zeros((0, 128), np.int8))
        print(pi, part, len(df), flush=True)
    F = pl.concat(fe)
    C = pl.concat(ca)
    Hh = pl.concat(hi)
    U = np.concatenate(ue)
    M = F['M'].to_numpy()
    H = F['H'].to_numpy()
    d = dict(
        feed_id=F['feed_id'].to_numpy(),
        ts=F['ts'].to_numpy(),
        user_id=F['user_id'].to_numpy(),
        part=F['part'].to_numpy(),
        row=F['row'].to_numpy(),
        M=M,
        H=H,
        coff=np.r_[0, np.cumsum(M)].astype(np.int64),
        hoff=np.r_[0, np.cumsum(H)].astype(np.int64),
        item=C['item_id'].to_numpy(),
        eidx=C['item_id__embedding_idx'].to_numpy(),
        cat=C['category_id'].to_numpy(),
        f=np.column_stack([C[c].to_numpy() for c in ('f1', 'f2', 'f3', 'f4', 'f5')]).astype(np.float32),
        h_item=Hh['history__item_id'].to_numpy(),
        h_cat=Hh['history__category_id'].to_numpy(),
        h_type=Hh['history__event_type'].to_numpy(),
        h_src=Hh['history__event_source'].to_numpy(),
        h_eidx=Hh['history__item_id__embedding_idx'].to_numpy(),
        uemb=U,
    )
    if 'target' in C.columns:
        d['tgt'] = C['target'].to_numpy()
    if 'pos' in C.columns:
        d['pos'] = C['pos'].to_numpy()
    assert len(d['item']) == d['coff'][-1] and len(d['h_item']) == d['hoff'][-1]
    np.savez(OUT / f'{tag}.npz', **d)
    print('saved', tag, len(M), len(d['item']), len(d['h_item']), flush=True)


if __name__ == '__main__':
    main()
