# f5 trajectory features over val ∪ test (labels not used). For row (item X, time t), other appearances of X:
#  forward windows 6h / 24h / 72h: count, (max f5 - own), (min f5 - own), (last f5 in window - own), slope to last (per hour)
#  backward windows same. Output ./tmp/cup7/feat/{val,test}_f5t.npy + f5t_names.json; also single NDCGs on val.
import numpy as np, sys, json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

P = {p: load(p, ['c_off', 'c_item', 'c_f', 'ts'], mmap=False) for p in ['val', 'test']}
items = np.concatenate([P[p]['c_item'] for p in ['val', 'test']]).astype(np.int64)
f5 = np.concatenate([P[p]['c_f'][:, 4] for p in ['val', 'test']]).astype(np.float64)
t = np.concatenate([np.repeat(P[p]['ts'].astype(np.int64), np.diff(P[p]['c_off'])) for p in ['val', 'test']])
Nv = len(P['val']['c_item'])
N = len(items)
o = np.lexsort((t, items))
its = items[o]
tss = t[o]
ff = f5[o]
key = its * (1 << 32) + tss
start = np.r_[0, np.flatnonzero(its[1:] != its[:-1]) + 1]
seg_id = np.repeat(np.arange(len(start)), np.diff(np.r_[start, N]))
cols, names = [], []
LOG = int(np.ceil(np.log2(N))) + 1
stmax = [ff.copy()]
stmin = [ff.copy()]
for k in range(1, LOG):
    sh = 1 << (k - 1)
    pm = stmax[-1]
    pn = stmin[-1]
    nm = pm.copy()
    nn_ = pn.copy()
    nm[:-sh] = np.maximum(pm[:-sh], pm[sh:])
    nn_[:-sh] = np.minimum(pn[:-sh], pn[sh:])
    stmax.append(nm)
    stmin.append(nn_)
    if (1 << k) > N:
        break
for w, wn in [(6, '6'), (24, '24'), (72, '72')]:
    W = w * 3600
    hi_s = np.searchsorted(key, its * (1 << 32) + tss, 'right')
    hi_w = np.searchsorted(key, its * (1 << 32) + tss + W, 'right')
    lo_w = np.searchsorted(key, its * (1 << 32) + np.maximum(tss - W, 0), 'left')
    lo_s = np.searchsorted(key, its * (1 << 32) + tss, 'left')
    for side, a_, b_ in [('n', hi_s, hi_w), ('p', lo_w, lo_s)]:
        cnt = (b_ - a_).astype(np.float64)
        # max/min over ranges via loop over unique lengths would be slow; use sparse-table on ff (segments never cross items: ranges are within item by key)
        mx = np.full(N, np.nan)
        mn = np.full(N, np.nan)
        last = np.full(N, np.nan)
        slope = np.full(N, np.nan)
        has = cnt > 0
        idx = np.flatnonzero(has)
        lo_i = a_[idx]
        hi_i = b_[idx]
        ln = hi_i - lo_i
        k = np.floor(np.log2(ln)).astype(int)
        for kk in np.unique(k):
            sel = k == kk
            l0 = lo_i[sel]
            r0 = hi_i[sel] - (1 << kk)
            mx[idx[sel]] = np.maximum(stmax[kk][l0], stmax[kk][r0])
            mn[idx[sel]] = np.minimum(stmin[kk][l0], stmin[kk][r0])
        endpt = np.where(side == 'n', b_ - 1, a_)
        last[idx] = ff[endpt[idx]]
        dt = np.abs(tss[endpt[idx]] - tss[idx]) / 3600.0
        slope[idx] = (ff[endpt[idx]] - ff[idx]) / np.maximum(dt, 0.25) * (1 if side == 'n' else -1)
        out = {
            f'{side}{wn}_cnt': cnt,
            f'{side}{wn}_max': mx - ff,
            f'{side}{wn}_min': mn - ff,
            f'{side}{wn}_last': last - ff,
            f'{side}{wn}_slope': slope,
        }
        for nm_, arr in out.items():
            col = np.empty(N, np.float32)
            col[o] = arr
            cols.append(col)
            names.append('f5t_' + nm_)
M = np.stack(cols, 1)
np.save('./tmp/cup7/feat/val_f5t.npy', M[:Nv])
np.save('./tmp/cup7/feat/test_f5t.npy', M[Nv:])
json.dump(names, open('./tmp/cup7/feat/f5t_names.json', 'w'))
v = load('val', ['c_off', 'c_tgt', 'c_f'], mmap=False)
y = v['c_tgt']
off = v['c_off']
tie = 1e-7 * v['c_f'][:, 0]
for i, n in enumerate(names):
    x = M[:Nv, i].astype(np.float64)
    x = np.nan_to_num(x, nan=0.0)
    print(
        f'{n:16s} +{ndcg_feeds(x + tie, y, off):.4f} -{ndcg_feeds(-x + tie, y, off):.4f} cov {np.mean(~np.isnan(M[:Nv, i])):.3f}'
    )
