# Per-item statistics from TRAIN (labels allowed: train period ends 19.09, before val/test).
# Output: ./tmp/cup7/feat/itr_*.npy indexed by item_id.
import numpy as np, sys, time, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

t0 = time.time()
tr = load('train', ['c_item', 'c_tgt', 'c_pos', 'c_off', 'ts', 'h_item', 'h_off', 'h_et', 'user_id'])
it = np.asarray(tr['c_item']).astype(np.int64)
NI = int(max(it.max(), np.asarray(tr['h_item']).max())) + 1
for p in ['val', 'test']:
    d = load(p, ['c_item', 'h_item'])
    NI = max(NI, int(np.asarray(d['c_item']).max()) + 1, int(np.asarray(d['h_item']).max()) + 1)
print('NI', NI, flush=True)
tg = np.asarray(tr['c_tgt']).astype(np.float64)
pos = np.asarray(tr['c_pos']).astype(np.float64)
off = tr['c_off']
ts_c = np.repeat(np.asarray(tr['ts']), np.diff(off))
od = './tmp/cup7/feat'
os.makedirs(od, exist_ok=True)
imp = np.bincount(it, minlength=NI).astype(np.float32)
clk = np.bincount(it, weights=tg, minlength=NI).astype(np.float32)
psum = np.bincount(it, weights=pos, minlength=NI)
np.save(f'{od}/itr_imp.npy', imp)
np.save(f'{od}/itr_clk.npy', clk)
np.save(f'{od}/itr_pos.npy', (psum / np.maximum(imp, 1)).astype(np.float32))
last = np.full(NI, -1, np.int64)
np.maximum.at(last, it, ts_c.astype(np.int64))
np.save(f'{od}/itr_last.npy', last.astype(np.int32))
first = np.full(NI, 2**31 - 1, np.int64)
np.minimum.at(first, it, ts_c.astype(np.int64))
np.save(f'{od}/itr_first.npy', first.astype(np.int32))
# clicks excluding "last click in feed" (truncation artefact) — clicks not at the max-pos click of the feed
print('cand stats done', round(time.time() - t0, 1), flush=True)
# history popularity in train: count occurrences per event type group (views=1 vs other)
hi = np.asarray(tr['h_item']).astype(np.int64)
het = np.asarray(tr['h_et'])
hcnt = np.bincount(hi, minlength=NI).astype(np.float32)
np.save(f'{od}/itr_hcnt.npy', hcnt)
m = het != 1
hcnt2 = np.bincount(hi[m], minlength=NI).astype(np.float32)
np.save(f'{od}/itr_hcnt_nv.npy', hcnt2)
print(
    'done',
    round(time.time() - t0, 1),
    'items w/ imp',
    int((imp > 0).sum()),
    'w/ hist',
    int((hcnt > 0).sum()),
    flush=True,
)
