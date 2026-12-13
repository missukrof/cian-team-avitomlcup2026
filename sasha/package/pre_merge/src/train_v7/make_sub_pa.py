# make_sub (pyarrow): test scores aligned with ./tmp/cup7/data/test row order -> parquet in sample_submission order, LINK rule
import numpy as np, sys, json, argparse, hashlib
import pyarrow as pa, pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

ap = argparse.ArgumentParser()
ap.add_argument('scores')
ap.add_argument('out')
ap.add_argument('--link', type=int, default=1)
a = ap.parse_args()
t = load('test', ['c_off', 'feed_id', 'c_item'], mmap=False)
off = t['c_off']
fi = feed_index(off)
L = np.diff(off)
s = np.load(a.scores).astype(np.float64)
assert len(s) == int(off[-1]) and np.isfinite(s).all()
order = np.lexsort((s, fi))
r = np.empty(len(s))
r[order] = np.arange(len(s)) - np.repeat(off[:-1], L)
sc = (r + 1) / (L[fi] + 1)
if a.link:
    lk = np.load('./tmp/cup7/feat/test_link.npy')
    nl = json.load(open('./tmp/cup7/feat/link_names.json'))
    m = lk[:, nl.index('lk')] > 0
    sc = sc + 10.0 * m
    print('link rows boosted', int(m.sum()), 'feeds', len(np.unique(fi[m])))
key = t['feed_id'][fi].astype(np.int64) * (1 << 32) + t['c_item'].astype(np.int64)
ss = pq.read_table(os.path.join(os.environ.get('RAW_DIR', './data/competition'), 'sample_submission.parquet'))
sf = ss.column('feed_id').to_numpy().astype(np.int64)
si = ss.column('item_id').to_numpy().astype(np.int64)
skey = sf * (1 << 32) + si
o = np.argsort(key)
pos = np.searchsorted(key[o], skey)
assert (key[o][pos] == skey).all() and len(skey) == len(key)
out = pa.table(
    {
        'feed_id': pa.array(sf.astype(np.int32)),
        'item_id': pa.array(si.astype(np.int32)),
        'score': pa.array(sc[o][pos].astype(np.float32)),
    }
)
pq.write_table(out, a.out, compression='zstd')
print('written', a.out, out.num_rows, 'rows, md5', hashlib.md5(open(a.out, 'rb').read()).hexdigest())
