import polars as pl, numpy as np, glob, os, json

D = os.path.expanduser(os.environ.get('AVITO_RAW', '.'))
pl.Config.set_tbl_cols(40)
pl.Config.set_tbl_width_chars(250)
for part in ['train', 'val', 'test']:
    fs = sorted(glob.glob(f'{D}/{part}/impressions/*.parquet'))
    df = pl.read_parquet(fs[0])
    print('=====', part, len(fs), df.shape)
    print(df.schema)
    M = df['item_id'].list.len()
    H = df['history__item_id'].list.len()
    print('M stats', M.min(), M.mean(), M.median(), M.max())
    print('H stats', H.min(), H.mean(), H.median(), H.max(), (H == 0).mean(), (H == 256).mean())
    ts = df['timestamp']
    print('ts', ts.min(), ts.max(), pl.from_epoch(ts, 's').min(), pl.from_epoch(ts, 's').max())
    if 'target' in df.columns:
        s = df['target'].list.sum()
        print('pos per feed', s.min(), s.mean(), s.median(), s.max(), 'frac0', (s == 0).mean())
        print(s.value_counts().sort('target').head(15))
    ex = df.explode(
        [
            c
            for c in df.columns
            if c in ('category_id', 'f1', 'f2', 'f3', 'f4', 'f5', 'pos', 'target', 'item_id__embedding_idx', 'item_id')
        ]
    ).select(pl.exclude('^history.*$', 'user_embedding'))
    print(ex.describe())
    print('emb idx -1 frac', (ex['item_id__embedding_idx'] == -1).mean())
    print(
        'n unique items', ex['item_id'].n_unique(), 'unique emb idx', ex['item_id__embedding_idx'].n_unique(), len(ex)
    )
    print('users', df['user_id'].n_unique(), len(df))
    print(df.head(2))
    r = df.row(0, named=True)
    for k, v in r.items():
        if isinstance(v, list):
            print(k, len(v), v[:12])
        else:
            print(k, v)
    hx = df.select(pl.col('^history.*$')).explode(pl.col('^history.*$'))
    print(hx['history__event_type'].value_counts().sort('count', descending=True))
    print(hx['history__event_source'].value_counts().sort('count', descending=True).head(12))
    print('hist emb -1', (hx['history__item_id__embedding_idx'] == -1).mean())
