# Other-showings block (13 columns of feat_fx_nn.py) for VAL under a test-like future horizon, plus two ablation variants.
# On val the block is normally computed over val ∪ test, so every val feed sees up to 5 days of future showings; a test feed only sees the future up to the end of the data
# (public = first 30% of the test feeds by time, private = the rest).  To see how much of the val score rests on that longer horizon, the future side is cut per feed at a horizon
# sampled from the test feeds' "time to the end of the data" (the past side is untouched).
# Variants written to ./tmp/cup7/fxv_<name>/val_fx.npy:
#   pub   - horizons sampled from the public part of test;      priv - from the private part;      all - from the whole test;
#   blank - every row = "no other showings" (all future AND past information hidden);
#   nonext - only the next-showing columns hidden (d5_next = 0, hours to next = -1), counts and means untouched.
# Usage: python feat_fx_cens.py
import numpy as np, sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

W = 5 * 86400
FI = [0, 1, 2, 4]
P = {p: load(p, ['c_off', 'c_item', 'c_f', 'ts'], mmap=False) for p in ['val', 'test']}
items = np.concatenate([P[p]['c_item'] for p in ['val', 'test']]).astype(np.int64)
f = np.concatenate([P[p]['c_f'] for p in ['val', 'test']])
t = np.concatenate([np.repeat(P[p]['ts'].astype(np.int64), np.diff(P[p]['c_off'])) for p in ['val', 'test']])
Nv = len(P['val']['c_item'])
Lv = np.diff(P['val']['c_off'])
Fv = len(Lv)
tt_test = P['test']['ts'].astype(np.int64)
t_end = int(tt_test.max())
hz = np.sort(t_end - tt_test)[::-1]  # horizons of the test feeds, earliest feed first
o = np.argsort(tt_test, kind='stable')
n_pub = int(round(0.3 * len(tt_test)))
hz_by_time = (t_end - tt_test)[o]
SETS = {'pub': hz_by_time[:n_pub], 'priv': hz_by_time[n_pub:], 'all': hz_by_time}
print(
    'test horizon, hours (10/50/90%): '
    + '; '.join(f'{k} {np.quantile(v, [0.1, 0.5, 0.9]).round(-2) / 3600}' for k, v in SETS.items()),
    flush=True,
)
key = items * (1 << 32) + t
oo = np.argsort(key, kind='stable')
kv = key[oo]
vrow = oo
fv = f[vrow][:, FI].astype(np.float64)
cs = np.vstack([np.zeros((1, 4)), np.cumsum(fv, 0)])
old = np.load('./tmp/cup7/fx/val_fx.npy')


def compute_val(hfeed):
    """the 13 columns for the val rows; hfeed: future horizon in seconds per val feed"""
    it = items[:Nv]
    tt = t[:Nv]
    base = it * (1 << 32)
    H = np.minimum(np.repeat(hfeed, Lv), W)
    lo = np.searchsorted(kv, base + np.maximum(tt - W, 0), 'left')
    hi = np.searchsorted(kv, base + tt + H, 'right')
    n = (hi - lo).astype(np.float64)
    sm = cs[hi] - cs[lo]
    ff = f[:Nv][:, FI].astype(np.float64)
    n_o = n - 1
    sm_o = sm - ff
    has = n_o > 0
    mean = np.where(has[:, None], sm_o / np.maximum(n_o, 1)[:, None], 0.0)
    res = np.where(has[:, None], ff - mean, 0.0)
    X = np.zeros((Nv, 13), np.float16)
    X[:, 0] = np.log1p(n_o)
    X[:, 1:5] = mean
    X[:, 5:9] = res
    lo_t = np.searchsorted(kv, base + tt, 'left')
    hi_t = np.searchsorted(kv, base + tt, 'right')
    nk = np.minimum(hi_t, len(kv) - 1)
    pk = np.maximum(lo_t - 1, 0)
    hn = (hi_t < len(kv)) & ((kv[nk] >> 32) == it) & (((kv[nk] & 0xFFFFFFFF) - tt) <= H)
    hp = (lo_t > 0) & ((kv[pk] >> 32) == it) & ((tt - (kv[pk] & 0xFFFFFFFF)) <= W)
    f5 = f[:Nv, 4].astype(np.float64)
    X[:, 9] = np.where(hn, f[vrow[nk], 4] - f5, 0.0)
    X[:, 10] = np.where(hp, f5 - f[vrow[pk], 4], 0.0)
    X[:, 11] = np.where(hn, np.log1p(np.clip((kv[nk] & 0xFFFFFFFF) - tt, 0, None) / 3600.0), -1.0)
    X[:, 12] = np.where(hp, np.log1p(np.clip(tt - (kv[pk] & 0xFFFFFFFF), 0, None) / 3600.0), -1.0)
    return X


chk = compute_val(np.full(Fv, W))
print(
    'check against the stored block (full horizon): max abs diff',
    float(np.abs(chk.astype(np.float32) - old.astype(np.float32)).max()),
    flush=True,
)
rng = np.random.default_rng(777)
for name, hs in SETS.items():
    X = compute_val(rng.choice(hs, Fv))
    os.makedirs(f'./tmp/cup7/fxv_{name}', exist_ok=True)
    np.save(f'./tmp/cup7/fxv_{name}/val_fx.npy', X)
    print(
        f'{name}: share of val rows with a next showing {float((X[:, 11] >= 0).mean()):.3f} (stored block {float((old[:, 11] >= 0).mean()):.3f}); with any other showing {float((X[:, 0] > 0).mean()):.3f}',
        flush=True,
    )
B = np.zeros((Nv, 13), np.float16)
B[:, 11:] = -1
os.makedirs('./tmp/cup7/fxv_blank', exist_ok=True)
np.save('./tmp/cup7/fxv_blank/val_fx.npy', B)
N2 = old.copy()
N2[:, 9] = 0
N2[:, 11] = -1
os.makedirs('./tmp/cup7/fxv_nonext', exist_ok=True)
np.save('./tmp/cup7/fxv_nonext/val_fx.npy', N2)
tfx = np.load('./tmp/cup7/fx/test_fx.npy')
print('test: share of rows with a next showing: public feeds', end=' ')
Lt = np.diff(P['test']['c_off'])
pubf = np.zeros(len(Lt), bool)
pubf[o[:n_pub]] = True
pr = np.repeat(pubf, Lt)
print(f'{float((tfx[pr, 11] >= 0).mean()):.3f}, private feeds {float((tfx[~pr, 11] >= 0).mean()):.3f}')
