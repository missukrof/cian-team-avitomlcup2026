# Other-showings block (the 13 columns of feat_fx_nn.py) for TRAIN with the visibility geometry of val ∪ test, plus a per-feed description of that geometry for all parts.
#
# Why.  For val / test rows the block is computed over the feeds of val ∪ test, and those exist only on separate days: val day A, val day B, then the four test days up to the end of the data.
# So a val / test feed never sees the full ±5-day window: the future is cut by the end of the data (private feeds see 5-55 hours of it), the past by the start, and there are holes between the days.
# The stored train block uses the test DENSITY (2.83% of the train feeds are visible) but a full ±5-day window, i.e. a geometry that never occurs at inference; the net is not told how much it can see
# and reads "no later showing" as "unpopular item" even when there was simply nothing to see.  Measured on val (27.11): with the future cut to test-like horizons the net that leans on this block
# loses 0.002-0.003 while its twin that leans less loses 0.0003-0.001.
#
# What.  Every train feed gets a random ANCHOR - a feed of val ∪ test.  Other showings of an item are visible to the train feed only at time offsets at which the anchor would see data
# (offsets o with anchor_time + o inside a day-block of val ∪ test, |o| <= 5 days); the visible rows are the same 2.83% of the train feeds as before.
# Per feed, 8 numbers describe the geometry: the visible share of the offset buckets (0, 6h], (6h, 24h], (24h, 72h], (72h, 120h] in the future and the same four in the past
# (for train: anchor geometry ∩ the periods in which train itself has data).  For val / test the 13 columns stay as stored (their geometry is the real one); only the 8 numbers are added.
# Extra val variants for evaluation: val rows computed with anchors drawn from the public / private part of test (geometry ∩ the real availability of val ∪ test).
#
# Output (FXA_OUT, default ./tmp/cup7/fxa): train_fx.npy, train_fxg.npy, val_fxg.npy, test_fxg.npy, links val_fx.npy / test_fx.npy -> ../fx;  <OUT>_vpub, <OUT>_vpriv: val_fx.npy, val_fxg.npy (+ links)
# Usage: python feat_fx_anch.py [check]        env FXA_SEED (anchor seed, default 1)
import numpy as np, sys, os, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

OUT = os.environ.get('FXA_OUT', './tmp/cup7/fxa')
SEED = int(os.environ.get('FXA_SEED', '1'))
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
W = 5 * 86400
FI = [0, 1, 2, 4]
GAP = 6 * 3600
CH = 10_000_000
BK = np.array([0, 6, 24, 72, 120], np.int64) * 3600


def spans(ts, min_feeds=50):
    """day-blocks of data: maximal runs of feed times without a hole longer than GAP; blocks with fewer than min_feeds feeds are dropped"""
    ts = np.sort(ts)
    cut = np.flatnonzero(np.diff(ts) > GAP)
    st = np.r_[0, cut + 1]
    en = np.r_[cut, len(ts) - 1]
    keep = (en - st + 1) >= min_feeds
    return np.stack([ts[st[keep]], ts[en[keep]]], 1).astype(np.int64)


def offsets(anchor, V):
    """(F, K) offset intervals at which an anchor sees data, clipped to ±W; an empty interval has start > end"""
    OS = np.clip(V[None, :, 0] - anchor[:, None], -W, W)
    OE = np.clip(V[None, :, 1] - anchor[:, None], -W, W)
    bad = (V[None, :, 1] - anchor[:, None] < -W) | (V[None, :, 0] - anchor[:, None] > W)
    OS = np.where(bad, 1, OS)
    OE = np.where(bad, 0, OE)
    return OS, OE


def geom(t_feed, OS, OE, AV):
    """per feed: visible share of 4 future + 4 past offset buckets; AV = availability blocks (absolute time) to intersect with, or None"""
    F = len(t_feed)
    G = np.zeros((F, 8), np.float32)
    ok = OE >= OS
    for b in range(4):
        for col, lo, hi in ((b, BK[b], BK[b + 1]), (4 + b, -BK[b + 1], -BK[b])):
            tot = np.zeros(F)
            for k in range(OS.shape[1]):
                s = np.maximum(OS[:, k], lo)
                e = np.minimum(OE[:, k], hi)
                if AV is None:
                    tot += np.where(ok[:, k], np.maximum(e - s, 0), 0)
                else:
                    for j in range(len(AV)):
                        tot += np.where(
                            ok[:, k],
                            np.maximum(np.minimum(e, AV[j, 1] - t_feed) - np.maximum(s, AV[j, 0] - t_feed), 0),
                            0,
                        )
            G[:, col] = tot / float(hi - lo)
    return G


def compute(items, t, f, vis, rowfeed, OS, OE):
    """items, t, vis, rowfeed: per row; f: (N, 5); OS, OE: (F, K) visible offset intervals per feed.  Returns (N, 13) float16."""
    N = len(items)
    vi = np.flatnonzero(vis)
    key_v = items[vi] * (1 << 32) + t[vi]
    o = np.argsort(key_v, kind='stable')
    kv = key_v[o]
    vrow = vi[o]
    nkv = len(kv)
    fv = np.asarray(f[vrow])
    cs = np.vstack([np.zeros((1, 4)), np.cumsum(fv[:, FI].astype(np.float64), 0)])
    f5v = fv[:, 4].astype(np.float64)
    kt = kv & 0xFFFFFFFF
    X = np.zeros((N, 13), np.float16)
    K = OS.shape[1]
    okf = OE >= OS
    for s in range(0, N, CH):
        e = min(s + CH, N)
        it = items[s:e]
        tt = t[s:e]
        base = it * (1 << 32)
        rf = rowfeed[s:e]
        m = e - s
        n = np.zeros(m)
        sm = np.zeros((m, 4))
        nxt = np.full(m, nkv, np.int64)
        prv = np.full(m, -1, np.int64)
        after = np.searchsorted(kv, base + tt, 'right')
        before = np.searchsorted(kv, base + tt, 'left') - 1
        for k in range(K):
            ok = okf[rf, k]
            a = OS[rf, k]
            b = OE[rf, k]
            lo = np.searchsorted(kv, base + tt + a, 'left')
            hi = np.searchsorted(kv, base + tt + b, 'right')
            hi = np.where(ok, np.maximum(hi, lo), lo)
            n += hi - lo
            sm += cs[hi] - cs[lo]
            c = np.maximum(after, lo)
            v = c < hi
            nxt = np.where(v, np.minimum(nxt, c), nxt)
            c = np.minimum(before, hi - 1)
            v = c >= lo
            prv = np.where(v, np.maximum(prv, c), prv)
        own = vis[s:e].astype(np.float64)
        ff = np.asarray(f[s:e])[:, FI].astype(np.float64)
        n_o = n - own
        sm_o = sm - ff * own[:, None]
        has = n_o > 0
        mean = np.where(has[:, None], sm_o / np.maximum(n_o, 1)[:, None], 0.0)
        res = np.where(has[:, None], ff - mean, 0.0)
        X[s:e, 0] = np.log1p(np.maximum(n_o, 0))
        X[s:e, 1:5] = mean
        X[s:e, 5:9] = res
        hn = nxt < nkv
        hp = prv >= 0
        nk = np.minimum(nxt, nkv - 1)
        pk = np.maximum(prv, 0)
        f5 = np.asarray(f[s:e])[:, 4].astype(np.float64)
        X[s:e, 9] = np.where(hn, f5v[nk] - f5, 0.0)
        X[s:e, 10] = np.where(hp, f5 - f5v[pk], 0.0)
        X[s:e, 11] = np.where(hn, np.log1p(np.clip(kt[nk] - tt, 0, None) / 3600.0), -1.0)
        X[s:e, 12] = np.where(hp, np.log1p(np.clip(tt - kt[pk], 0, None) / 3600.0), -1.0)
        if s == 0 or e == N or (s // CH) % 5 == 0:
            print(f'   rows {e}/{N}', round(time.time() - t0, 1), flush=True)
    return X


def link(dst, src):
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(src, dst)


rng = np.random.default_rng(SEED)
P = {p: load(p, ['c_off', 'c_item', 'c_f', 'ts'], mmap=False) for p in ['val', 'test']}
tv = P['val']['ts'].astype(np.int64)
tt_ = P['test']['ts'].astype(np.int64)
t_vt = np.concatenate([tv, tt_])
V = spans(t_vt)
print(
    'day-blocks of val ∪ test (hours from the first val feed): '
    + '; '.join(f'{(a - tv.min()) / 3600:.1f}..{(b - tv.min()) / 3600:.1f}' for a, b in V),
    flush=True,
)
inV = lambda x: ((x[:, None] >= V[None, :, 0]) & (x[:, None] <= V[None, :, 1])).any(1)
Lv = np.diff(P['val']['c_off'])
Lt = np.diff(P['test']['c_off'])
Nv = int(Lv.sum())
items = np.concatenate([P[p]['c_item'] for p in ['val', 'test']]).astype(np.int64)
f = np.concatenate([P[p]['c_f'] for p in ['val', 'test']])
t = np.concatenate([np.repeat(tv, Lv), np.repeat(tt_, Lt)])
rowfeed = np.repeat(np.arange(len(t_vt)), np.concatenate([Lv, Lt]))
# real geometry of val / test feeds
OSr, OEr = offsets(t_vt, V)
Gvt = geom(t_vt, OSr, OEr, None)
np.save(f'{OUT}/val_fxg.npy', Gvt[: len(tv)].astype(np.float16))
np.save(f'{OUT}/test_fxg.npy', Gvt[len(tv) :].astype(np.float16))
o_t = np.argsort(tt_, kind='stable')
n_pub = int(round(0.3 * len(tt_)))
pubm = np.zeros(len(tt_), bool)
pubm[o_t[:n_pub]] = True
nm8 = ['f0-6h', 'f6-24h', 'f1-3d', 'f3-5d', 'p0-6h', 'p6-24h', 'p1-3d', 'p3-5d']
for lab, G in (('val', Gvt[: len(tv)]), ('public', Gvt[len(tv) :][pubm]), ('private', Gvt[len(tv) :][~pubm])):
    print(
        f'visible share of the buckets, {lab}: ' + ' '.join(f'{n_}={x:.2f}' for n_, x in zip(nm8, G.mean(0))),
        flush=True,
    )
old_v = np.load('./tmp/cup7/fx/val_fx.npy')
old_t = np.load('./tmp/cup7/fx/test_fx.npy')
if len(sys.argv) > 1 and sys.argv[1] == 'check':
    # with the real geometry of every feed the new routine must give the stored block (the stored one uses a plain ±5-day window over val ∪ test; the day-blocks hold all feeds except a few stray ones)
    Xc = compute(items, t, f, np.ones(len(items), bool), rowfeed, OSr, OEr)
    d = np.abs(Xc.astype(np.float32) - np.concatenate([old_v, old_t]).astype(np.float32))
    print(
        'check against the stored val/test block: max abs diff',
        float(d.max()),
        'share of rows that differ',
        float((d.max(1) > 1e-3).mean()),
        flush=True,
    )
    sys.exit(0)
# val variants with public / private anchors (for evaluation under test-like geometry)
for name, pool in (('vpub', tt_[pubm]), ('vpriv', tt_[~pubm])):
    pool = pool[inV(pool)]
    anc = rng.choice(pool, len(tv))
    OS, OE = offsets(anc, V)
    OSf = np.concatenate([OS, OSr[len(tv) :]])
    OEf = np.concatenate([OE, OEr[len(tv) :]])
    # the visible set is all of val ∪ test, the query rows are the val rows only
    Xq = compute(items, t, f, np.ones(len(items), bool), rowfeed, OSf, OEf)[:Nv]
    d_ = f'{OUT}_{name}'
    os.makedirs(d_, exist_ok=True)
    np.save(f'{d_}/val_fx.npy', Xq)
    np.save(f'{d_}/val_fxg.npy', geom(tv, OS, OE, V).astype(np.float16))
    link(f'{d_}/test_fx.npy', './tmp/cup7/fx/test_fx.npy')
    link(f'{d_}/test_fxg.npy', f'{OUT}/test_fxg.npy')
    print(
        f'{name}: val rows with a later showing {float((Xq[:, 11] >= 0).mean()):.3f} (stored {float((old_v[:, 11] >= 0).mean()):.3f}), with an earlier one {float((Xq[:, 12] >= 0).mean()):.3f} (stored {float((old_v[:, 12] >= 0).mean()):.3f}), with any other {float((Xq[:, 0] > 0).mean()):.3f}',
        round(time.time() - t0, 1),
        flush=True,
    )
print(
    f'real coverage: later showing val {float((old_v[:, 11] >= 0).mean()):.3f}, public {float((old_t[np.repeat(pubm, Lt), 11] >= 0).mean()):.3f}, private {float((old_t[np.repeat(~pubm, Lt), 11] >= 0).mean()):.3f}; '
    f'earlier showing val {float((old_v[:, 12] >= 0).mean()):.3f}, public {float((old_t[np.repeat(pubm, Lt), 12] >= 0).mean()):.3f}, private {float((old_t[np.repeat(~pubm, Lt), 12] >= 0).mean()):.3f}',
    flush=True,
)
del items, f, t, rowfeed
# train: anchored geometry over the thinned visible set
tr = load('train', ['c_off', 'c_item', 'c_f', 'ts'])
off = np.asarray(tr['c_off'])
L = np.diff(off)
F = len(L)
ts = np.asarray(tr['ts']).astype(np.int64)
vis_feed = np.random.default_rng(2028).random(F) < 0.0283
T = spans(ts[vis_feed])  # the same visible 2.83% of the train feeds as in feat_xf.py / feat_fx_nn.py
print(
    'day-blocks of the visible train feeds (days from the first feed): '
    + '; '.join(f'{(a - ts.min()) / 86400:.2f}..{(b - ts.min()) / 86400:.2f}' for a, b in T),
    flush=True,
)
pool = t_vt[inV(t_vt)]
kind = np.concatenate([np.zeros(len(tv), np.int8), np.where(pubm, 1, 2).astype(np.int8)])[inV(t_vt)]
pick = rng.integers(0, len(pool), F)
anc = pool[pick]
akind = kind[pick]
OS, OE = offsets(anc, V)
np.save(f'{OUT}/train_anchor_kind.npy', akind)
G = geom(ts, OS, OE, T)
np.save(f'{OUT}/train_fxg.npy', G.astype(np.float16))
for k_, lab in ((0, 'val'), (1, 'public'), (2, 'private')):
    print(
        f'train feeds with a {lab} anchor: {float((akind == k_).mean()):.3f}; visible share of the buckets: '
        + ' '.join(f'{n_}={x:.2f}' for n_, x in zip(nm8, G[akind == k_].mean(0))),
        flush=True,
    )
items = np.asarray(tr['c_item']).astype(np.int64)
t = np.repeat(ts, L)
rowfeed = np.repeat(np.arange(F, dtype=np.int32), L)
vis = np.repeat(vis_feed, L)
X = compute(items, t, tr['c_f'], vis, rowfeed, OS, OE)
np.save(f'{OUT}/train_fx.npy', X)
old = np.load('./tmp/cup7/fx/train_fx.npy', mmap_mode='r')
rk = np.repeat(akind, L)[::37]
xs = X[::37]
olds = np.asarray(old[::37])
print(
    f'train, stored block (full ±5 days): later showing {float((olds[:, 11] >= 0).mean()):.3f}, earlier {float((olds[:, 12] >= 0).mean()):.3f}, any other {float((olds[:, 0] > 0).mean()):.3f}'
)
for k_, lab in ((0, 'val'), (1, 'public'), (2, 'private')):
    m = rk == k_
    print(
        f'train, {lab} anchors: later showing {float((xs[m, 11] >= 0).mean()):.3f}, earlier {float((xs[m, 12] >= 0).mean()):.3f}, any other {float((xs[m, 0] > 0).mean()):.3f}',
        flush=True,
    )
link(f'{OUT}/val_fx.npy', './tmp/cup7/fx/val_fx.npy')
link(f'{OUT}/test_fx.npy', './tmp/cup7/fx/test_fx.npy')
for name in ('vpub', 'vpriv'):
    link(f'{OUT}_{name}/train_fx.npy', f'{OUT}/train_fx.npy')
    link(f'{OUT}_{name}/train_fxg.npy', f'{OUT}/train_fxg.npy')
os.system(f'cd {OUT} && md5sum train_fx.npy train_fxg.npy val_fxg.npy test_fxg.npy > MD5.txt && cat MD5.txt')
print('done', round(time.time() - t0, 1))
