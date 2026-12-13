import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import polars as pl

from lib import load

V = load('val')
T = load('test')


def set_hash(D):
    df = pl.DataFrame({'g': D['code'], 'it': D['item'].astype(np.int64)}).sort(['g', 'it'])
    return df.group_by('g', maintain_order=True).agg(pl.col('it').hash().sum().alias('h'), pl.len().alias('M'))


hv, ht = set_hash(V), set_hash(T)
print('val-test exact candidate-set duplicates:', hv.join(ht, on=['h', 'M']).height)
print(
    'within val duplicates:',
    hv.height - hv.unique(['h', 'M']).height,
    ' within test:',
    ht.height - ht.unique(['h', 'M']).height,
)
files = sorted(glob.glob('/ephemeral/avito_v3/competition/train/impressions/*.parquet'))
th = []
for f in files:
    d = pl.read_parquet(f, columns=['feed_id', 'user_id', 'item_id'])
    th.append(
        d.select(
            'feed_id',
            'user_id',
            pl.col('item_id').list.sort().list.eval(pl.element().cast(pl.Int64).hash()).list.sum().alias('h'),
            pl.col('item_id').list.len().alias('M'),
        )
    )
TH = pl.concat(th)
print(
    'train feeds',
    TH.height,
    ' val dup in train:',
    hv.join(TH.select('h', 'M'), on=['h', 'M']).height,
    ' test dup in train:',
    ht.join(TH.select('h', 'M'), on=['h', 'M']).height,
)

print('train internal exact duplicates:', TH.height - TH.unique(['h', 'M']).height)


vu = pl.DataFrame({'g': V['code'], 'it': V['item'].astype(np.int64), 'u': np.repeat(V['user_id'], V['M'])}).filter(
    pl.col('u') > 0
)
users = vu['u'].unique()
ov = []
for f in files:
    d = pl.read_parquet(f, columns=['feed_id', 'user_id', 'item_id', 'target']).filter(pl.col('user_id').is_in(users))
    if d.height == 0:
        continue
    e = d.explode(['item_id', 'target']).with_columns(pl.col('item_id').cast(pl.Int64))
    ov.append(e.join(vu, left_on=['user_id', 'item_id'], right_on=['u', 'it']))
OV = pl.concat(ov)
print(
    "val rows whose (user, item) was shown in the user's train feeds:",
    OV.select('g', 'item_id').unique().height,
    'of',
    vu.height,
    '; train target on those:',
    OV['target'].mean(),
)
gy = pl.DataFrame({'g': V['code'], 'it': V['item'].astype(np.int64), 'y': V['tgt']})
J = (
    OV.select('g', 'item_id', 'target')
    .unique(['g', 'item_id'])
    .join(gy, left_on=['g', 'item_id'], right_on=['g', 'it'])
)
print(
    '   val CTR on them',
    J['y'].mean(),
    ' | given train clicked:',
    J.filter(pl.col('target') == 1)['y'].mean() if J.filter(pl.col('target') == 1).height else None,
    J.filter(pl.col('target') == 1).height,
)


C = pl.DataFrame(
    {
        'g': V['code'],
        'it': V['item'].astype(np.int64),
        'ts': np.repeat(V['ts'], V['M']).astype(np.int64),
        'y': V['tgt'],
        'f1': V['f'][:, 0],
        'f5': V['f'][:, 4],
    }
)
P = C.join(C, on=['it', 'ts'], suffix='_b').filter(
    (pl.col('g') != pl.col('g_b')) & (pl.col('y') == 1) & (pl.col('y_b') == 0)
)
print(
    'same-ts pairs clicked vs not:',
    P.height,
    ' f5 clicked>other',
    (P['f5'] > P['f5_b']).mean(),
    ' < ',
    (P['f5'] < P['f5_b']).mean(),
    ' f1 > ',
    (P['f1'] > P['f1_b']).mean(),
    ' < ',
    (P['f1'] < P['f1_b']).mean(),
)
for dtmax in (128 * 3, 1800):
    C2 = C.with_columns((pl.col('ts') // dtmax).alias('tb'))
    P = C2.join(C2, on=['it', 'tb'], suffix='_b').filter(
        (pl.col('g') != pl.col('g_b')) & (pl.col('y') == 1) & (pl.col('y_b') == 0)
    )
    print(
        f'  bucket {dtmax}s pairs {P.height}: f5 clicked>other {(P["f5"] > P["f5_b"]).mean():.3f} < {(P["f5"] < P["f5_b"]).mean():.3f}'
    )


E_v = np.memmap('/ephemeral/avito_v3/competition/val/item_embeddings/data.memmap', dtype=np.int8, mode='r').reshape(
    -1, 128
)
tu = {u: i for i, u in enumerate(T['user_id']) if u > 0}
rows = []
for i, u in enumerate(V['user_id']):
    if u > 0 and u in tu:
        j = tu[u]
        a, b = V['coff'][i], V['coff'][i + 1]
        y = V['tgt'][a:b]
        ce = E_v[np.maximum(V['eidx'][a:b], 0)].astype(np.float32)
        ua = V['uemb'][i].astype(np.float32)
        ub = T['uemb'][j].astype(np.float32)
        ca = ce @ ua / (np.linalg.norm(ce, axis=1) * np.linalg.norm(ua) + 1e-9)
        cb = ce @ ub / (np.linalg.norm(ce, axis=1) * np.linalg.norm(ub) + 1e-9)
        if y.any() and (~y.astype(bool)).any():
            rows.append(
                (
                    ca[y > 0].mean() - ca[y == 0].mean(),
                    cb[y > 0].mean() - cb[y == 0].mean(),
                    float(ua @ ub / (np.linalg.norm(ua) * np.linalg.norm(ub) + 1e-9)),
                )
            )
r = np.array(rows)
print(
    f'val->test same-user pairs {len(r)}: pos-neg cos gap with own uemb {r[:, 0].mean():+.4f}, with LATER uemb {r[:, 1].mean():+.4f}; cos(uemb_A,uemb_B) {r[:, 2].mean():.3f}'
)
