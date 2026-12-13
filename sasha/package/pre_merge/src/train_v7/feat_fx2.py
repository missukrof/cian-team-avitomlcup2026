# Other-showings block v2: multi-horizon traces of the live item score f5 (12 new columns, float16), density-matched like feat_fx_nn.py.
# Why: f5 is recomputed every 0.5-3 h and rises after clicks (x85).  The old block keeps only the change to the NEXT showing; when the next showing comes a few minutes later
# the score has not been recomputed yet and the trace is lost.  Here the change is taken at several horizons after the feed (and two before it, as a trend baseline).
#   after-windows (0, 0.5h], (0.5h, 2h], (2h, 6h], (6h, 24h], (24h, 120h]: mean f5 of the item's other visible showings in the window minus its f5 now (0 if none), log1p(#showings)  -> 10 cols
#   before-windows [-2h, 0), [-24h, -2h): f5 now minus the mean f5 in the window (0 if none)                                                                                      ->  2 cols
# Showings with f5 == 0 (no score) are not counted; rows with own f5 == 0 get zero deltas.  Showings in the same 128-second bucket are excluded (order unknown).
# Visible set: train -> the same random 2.83% of feeds as feat_xf.py (rng 2028); val/test -> all feeds of val ∪ test.
# Output: ./tmp/cup7/fx2/{train,val,test}_fx.npy = [13 old columns of ./tmp/cup7/fx | 12 new]  (the nets read the width from the file).
# Usage: python feat_fx2.py [valtest|train|all]
import numpy as np, sys, os, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

OLD = './tmp/cup7/fx'
OUT = './tmp/cup7/fx2'
os.makedirs(OUT, exist_ok=True)
H = 3600
AFTER = [(0, H // 2), (H // 2, 2 * H), (2 * H, 6 * H), (6 * H, 24 * H), (24 * H, 120 * H)]
BEFORE = [(0, 2 * H), (2 * H, 24 * H)]
NAMES = [f'{k}_a{i}' for i in range(len(AFTER)) for k in ('d5', 'n')] + [f'd5_b{i}' for i in range(len(BEFORE))]


def compute(items, t, f5, vis):
    """items, t, f5: per row; vis: row belongs to the visible set.  Returns (N, 12) float16."""
    N = len(items)
    vi = np.flatnonzero(vis & (f5 > 0))
    key_v = items[vi] * (1 << 32) + t[vi]
    o = np.argsort(key_v, kind='stable')
    kv = key_v[o]
    cs = np.concatenate([[0.0], np.cumsum(f5[vi][o].astype(np.float64))])
    X = np.zeros((N, len(NAMES)), np.float16)
    CH = 20_000_000
    for s in range(0, N, CH):
        e = min(s + CH, N)
        base = items[s:e] * (1 << 32)
        tt = t[s:e]
        own = f5[s:e].astype(np.float64)
        ok = own > 0
        for i, (a, b) in enumerate(AFTER):
            lo = np.searchsorted(kv, base + tt + a, 'right')
            hi = np.searchsorted(kv, base + tt + b, 'right')
            n = (hi - lo).astype(np.float64)
            X[s:e, 2 * i] = np.where((n > 0) & ok, (cs[hi] - cs[lo]) / np.maximum(n, 1) - own, 0.0)
            X[s:e, 2 * i + 1] = np.log1p(n)
        for i, (a, b) in enumerate(BEFORE):
            lo = np.searchsorted(kv, base + np.maximum(tt - b, 0), 'left')
            hi = np.searchsorted(kv, base + np.maximum(tt - a, 0), 'left')
            n = (hi - lo).astype(np.float64)
            X[s:e, 2 * len(AFTER) + i] = np.where((n > 0) & ok, own - (cs[hi] - cs[lo]) / np.maximum(n, 1), 0.0)
    return X


mode = sys.argv[1] if len(sys.argv) > 1 else 'all'
t0 = time.time()
if mode in ('valtest', 'all'):
    P = {p: load(p, ['c_off', 'c_item', 'c_f', 'ts'], mmap=False) for p in ['val', 'test']}
    items = np.concatenate([P[p]['c_item'] for p in ['val', 'test']]).astype(np.int64)
    f5 = np.concatenate([P[p]['c_f'][:, 4] for p in ['val', 'test']]).astype(np.float32)
    t = np.concatenate([np.repeat(P[p]['ts'].astype(np.int64), np.diff(P[p]['c_off'])) for p in ['val', 'test']])
    Nv = len(P['val']['c_item'])
    X = compute(items, t, f5, np.ones(len(items), bool))
    for p, sl in (('val', slice(0, Nv)), ('test', slice(Nv, None))):
        old = np.load(f'{OLD}/{p}_fx.npy')
        np.save(f'{OUT}/{p}_fx.npy', np.concatenate([old, X[sl]], 1).astype(np.float16))
    cov = lambda Z: [round(float((Z[:, 2 * i + 1] > 0).mean()), 3) for i in range(len(AFTER))]
    print(
        'val/test done',
        round(time.time() - t0, 1),
        '| share of rows with showings in the after-windows: val',
        cov(X[:Nv]),
        'test',
        cov(X[Nv:]),
        flush=True,
    )
if mode in ('train', 'all'):
    tr = load('train', ['c_off', 'c_item', 'c_f', 'ts'])
    off = np.asarray(tr['c_off'])
    L = np.diff(off)
    F = len(L)
    vis_feed = np.random.default_rng(2028).random(F) < 0.0283
    items = np.asarray(tr['c_item']).astype(np.int64)
    f5 = np.asarray(tr['c_f'][:, 4]).astype(np.float32)
    t = np.repeat(np.asarray(tr['ts']).astype(np.int64), L)
    X = compute(items, t, f5, np.repeat(vis_feed, L))
    del items, t, f5
    old = np.load(f'{OLD}/train_fx.npy', mmap_mode='r')
    out = np.lib.format.open_memmap(
        f'{OUT}/train_fx.npy', mode='w+', dtype=np.float16, shape=(len(X), old.shape[1] + X.shape[1])
    )
    for s in range(0, len(X), 20_000_000):
        out[s : s + 20_000_000, : old.shape[1]] = old[s : s + 20_000_000]
        out[s : s + 20_000_000, old.shape[1] :] = X[s : s + 20_000_000]
    out.flush()
    print(
        'train done',
        round(time.time() - t0, 1),
        'visible feeds',
        int(vis_feed.sum()),
        '| share of rows with showings in the after-windows:',
        [round(float((X[::50, 2 * i + 1] > 0).mean()), 3) for i in range(len(AFTER))],
        flush=True,
    )
import json

json.dump(
    json.load(open('./tmp/cup7/feat/fx_names.json')) + ['fx2_' + n for n in NAMES], open(f'{OUT}/fx_names.json', 'w')
)
os.system(f'cd {OUT} && md5sum *_fx.npy > MD5.txt && cat MD5.txt')
