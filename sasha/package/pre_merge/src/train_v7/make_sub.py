# Build a submission parquet from test scores aligned with ./tmp/cup7/data/test row order.
# Usage: python make_sub.py <test_scores.npy> <out.parquet> [--link 1] [--neglink 0]
# LINK rule: rows whose item is in the history of a later same-person feed go to the top (score + 1e3), ordered by model score.
import numpy as np, sys, json, argparse, hashlib
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

ap = argparse.ArgumentParser()
ap.add_argument('scores')
ap.add_argument('out')
ap.add_argument('--link', type=int, default=1)
ap.add_argument('--neglink', type=int, default=0)
a = ap.parse_args()
t = load('test', ['c_off', 'feed_id', 'c_item'], mmap=False)
off = t['c_off']
fi = feed_index(off)
s = np.load(a.scores).astype(np.float64)
assert len(s) == int(off[-1]) and np.isfinite(s).all()
# rank-normalise within feed to (0,1) so bonuses dominate
order = np.lexsort((s, fi))
L = np.diff(off)
r = np.empty(len(s))
r[order] = np.arange(len(s)) - np.repeat(off[:-1], L)
sc = (r + 1) / (L[fi] + 1)
if a.link:
    lk = np.load('./tmp/cup7/feat/test_link.npy')
    nl = json.load(open('./tmp/cup7/feat/link_names.json'))
    m = lk[:, nl.index('lk')] > 0
    sc = sc + 10.0 * m
    print('link rows boosted', int(m.sum()), 'feeds', len(np.unique(fi[m])))
if a.neglink:
    v4 = np.load('./tmp/cup7/feat/test_v4.npy')
    n4 = json.load(open('./tmp/cup7/feat/v4_names.json'))
    m = v4[:, n4.index('neglink')] > 0
    sc = sc - 10.0 * m
    print('neglink rows demoted', int(m.sum()))
df = pl.DataFrame(
    {
        'feed_id': t['feed_id'][fi].astype(np.int32),
        'item_id': t['c_item'].astype(np.int32),
        'score': sc.astype(np.float32),
    }
)
ss = pl.read_parquet(os.path.join(os.environ.get('RAW_DIR', './data/competition'), 'sample_submission.parquet'))
assert ss.height == df.height, (ss.height, df.height)
out = (
    ss.select(['feed_id', 'item_id'])
    .with_row_index('_r')
    .join(df, on=['feed_id', 'item_id'], how='left')
    .sort('_r')
    .drop('_r')
)
assert (out['feed_id'] == ss['feed_id']).all() and (out['item_id'] == ss['item_id']).all()
assert out['score'].null_count() == 0 and out.height == ss.height
out = out.with_columns(pl.col('score').cast(pl.Float32))
out.write_parquet(a.out, compression='zstd')
md5 = hashlib.md5(open(a.out, 'rb').read()).hexdigest()
print('written', a.out, out.height, 'rows, md5', md5)
