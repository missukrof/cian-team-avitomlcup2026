# Blend any other solution with v7 scores.  Both are z-scored inside every feed, summed with a weight, optionally the v7 link rule goes on top.
# Runs on kek (needs ./tmp/cup7/data and ./tmp/cup7/feat/*_link.npy).  The other file: parquet with feed_id, item_id, score (any row order).
#   val  (choose the weight):  python blend_ext.py val  <other_val.parquet>  [--mine <v7 val parquet>] [--link 1]
#   test (write a submission): python blend_ext.py test <other_test.parquet> --w 0.4 --out <sub.parquet> [--mine <v7 test parquet>] [--link 1]
# --w is the weight of v7; the other solution has weight 1 - w.
import numpy as np, sys, os, argparse, hashlib
import pyarrow as pa, pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

S = os.environ.get('CUP7_CF16_SCORES', './data/cup7/cf16')
ap = argparse.ArgumentParser()
ap.add_argument('part')
ap.add_argument('other')
ap.add_argument('--mine', default='')
ap.add_argument('--w', type=float, default=-1.0)
ap.add_argument('--out', default='')
ap.add_argument('--link', type=int, default=1)
a = ap.parse_args()
part = a.part
mine = a.mine or f'{S}/{part}_cf16.parquet'
d = load(part, ['c_off', 'c_item', 'feed_id'] + (['c_tgt'] if part == 'val' else []), mmap=False)
off = d['c_off']
L = np.diff(off)
F = len(L)
fi = np.repeat(np.arange(F), L)
key = np.repeat(d['feed_id'].astype(np.int64), L) * (1 << 32) + d['c_item'].astype(np.int64)
order = np.argsort(key, kind='stable')
ks = key[order]
assert np.all(ks[1:] != ks[:-1]), 'feed_id, item_id pairs are not unique'


def read(path):
    t = pq.read_table(path, columns=['feed_id', 'item_id', 'score'])
    k = t.column('feed_id').to_numpy().astype(np.int64) * (1 << 32) + t.column('item_id').to_numpy().astype(np.int64)
    assert len(k) == len(key), f'{path}: {len(k)} rows, expected {len(key)}'
    p = np.searchsorted(ks, k)
    assert np.all(ks[np.minimum(p, len(ks) - 1)] == k), f'{path}: unknown feed_id / item_id pairs'
    s = np.empty(len(key), np.float64)
    s[order[p]] = t.column('score').to_numpy().astype(np.float64)
    return s


def zf(s):
    mu = np.bincount(fi, weights=s, minlength=F) / L
    sd = np.sqrt(np.maximum(np.bincount(fi, weights=s * s, minlength=F) / L - mu**2, 1e-12))
    return (s - mu[fi]) / sd[fi]


zo = zf(read(a.other))
zm = zf(read(mine))
lk = (np.load(f'./tmp/cup7/feat/{part}_link.npy')[:, 0] > 0) if a.link else np.zeros(len(key), bool)
print(
    f'{part}: rows {len(key)}, feeds {F}; correlation of in-feed z-scores {np.corrcoef(zo, zm)[0, 1]:.4f}; link rows {int(lk.sum())}'
)
if part == 'val':
    y = d['c_tgt']
    print(
        f'other alone {ndcg_feeds(zo, y, off):.5f} (+link {ndcg_feeds(zo + 10.0 * lk, y, off):.5f}) | v7 alone {ndcg_feeds(zm, y, off):.5f} (+link {ndcg_feeds(zm + 10.0 * lk, y, off):.5f})'
    )
    for w in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        b = (1 - w) * zo + w * zm
        print(
            f'   weight of v7 {w:.1f}: {ndcg_feeds(b, y, off):.5f} | with the v7 link rule {ndcg_feeds(b + 10.0 * lk, y, off):.5f}'
        )
else:
    assert 0 <= a.w <= 1 and a.out, 'test needs --w and --out'
    b = (1 - a.w) * zo + a.w * zm + 10.0 * lk
    ss = pq.read_table(os.path.join(os.environ.get('RAW_DIR', './data/competition'), 'sample_submission.parquet'))
    k = ss.column('feed_id').to_numpy().astype(np.int64) * (1 << 32) + ss.column('item_id').to_numpy().astype(np.int64)
    p = np.searchsorted(ks, k)
    assert np.all(ks[p] == k)
    tb = pa.table(
        {
            'feed_id': ss.column('feed_id'),
            'item_id': ss.column('item_id'),
            'score': pa.array(b[order[p]].astype(np.float32)),
        }
    )
    pq.write_table(tb, a.out, compression='zstd')
    print('written', a.out, 'rows', tb.num_rows, 'md5', hashlib.md5(open(a.out, 'rb').read()).hexdigest())
