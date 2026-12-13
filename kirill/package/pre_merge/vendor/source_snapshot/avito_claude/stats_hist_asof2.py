"""Faster stats_hist_asof.py, same output (same rng draws): columns 6-16 (other users with the item in history) as of the feed time.
A (user, item, event type) pair counts for a row at time t if it first appears in a history of a feed with time <= t + D,
D ~ U(0, 4 days) per row for train and val; test keeps D = infinity. Own user excluded.
Speedups: argsort + minimum.reduceat instead of lexsort; (user, item) firsts come from the already sorted keys; the own-user lookup is one
search per row for all event types, with queries sorted by (user, item); rows are processed in chunks by a pool of forked workers;
each chunk is written to its own file, then one sequential pass writes PACK/{train,val}/c_stats_h.npy.
Checks the result against the first and last 3M rows of an existing c_stats_h.npy (cols 16 and 6) before overwriting it.
python stats_hist_asof2.py [--procs 8]
"""

import argparse
import json
import multiprocessing as mp
import os
import time

import numpy as np

from stats import PACK, SPLITS, load

ap = argparse.ArgumentParser()
ap.add_argument("--procs", type=int, default=8)
ap.add_argument("--chunk", type=int, default=8_000_000)
args = ap.parse_args()
T_START = time.time()


def say(**kw):
    print(json.dumps({**kw, "sec": round(time.time() - T_START)}), flush=True)


DMAX = 4 * 86400
rng = np.random.default_rng(0)
A = {s: load(s) for s in SPLITS}
T0 = min(int(np.asarray(A[s]["timestamp"]).min()) for s in SPLITS) - 1

keys, tss = [], []
for s in SPLITS:
    nh = np.asarray(A[s]["n_hist"])
    hu = np.repeat(np.asarray(A[s]["user_id"]).astype(np.int64), nh)
    ht = np.repeat(np.asarray(A[s]["timestamp"]).astype(np.int64) - T0, nh)
    hi = np.asarray(A[s]["h_item"]).astype(np.int64)
    he = np.asarray(A[s]["h_et"]).astype(np.int64)
    m = (hu > 0) & (hi > 0)
    keys.append((hu[m] << 36) | (hi[m] << 4) | he[m])
    tss.append(ht[m])
k, t = np.concatenate(keys), np.concatenate(tss)
del keys, tss
o = np.argsort(k)
k, t = k[o], t[o]
del o
st = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
t = np.minimum.reduceat(t, st)  # (user, item, et) -> first feed time with it in history
k = k[st]
del st
say(distinct_user_item_et=int(len(k)))
assert int(t.max()) < 2**31
assert int(((k & ((1 << 36) - 1)) >> 4).max()) < 2**28, (
    "item id too large for (item << 4 | et) << 31"
)
q_et = np.sort(((k & ((1 << 36) - 1)) << 31) | t)  # per (item, et): sorted first times
ui = k >> 4  # user << 32 | item, sorted because k is sorted
st = np.flatnonzero(np.r_[True, ui[1:] != ui[:-1]])
t1 = np.minimum.reduceat(t, st)  # (user, item) -> first time any type
q_any = np.sort(((ui[st] & ((1 << 32) - 1)) << 31) | t1)
del ui, st, t1
t_k = t.astype(np.int32)
del t
say(index="done")


def count(q, item_key, upto):
    return np.searchsorted(q, (item_key << 31) | upto, side="right") - np.searchsorted(
        q, item_key << 31, side="left"
    )


G = {}


def work(a):
    cu, ci, upto = (
        G["cu"][a : a + args.chunk],
        G["ci"][a : a + args.chunk],
        G["upto"][a : a + args.chunk],
    )
    n = len(ci)
    res = np.zeros((n, 11), np.float32)  # cols 6..16
    # own user: first time per event type and any type, one search per row, queries sorted by (user, item)
    big = np.int64(2**40)
    own = np.full((n, 16), big, np.int64)
    qo = (cu << 36) | (ci << 4)
    oo = np.argsort(qo)
    qs = qo[oo]
    pos = np.searchsorted(k, qs)
    rows = np.arange(n)
    for j in range(16):
        p = np.minimum(pos + j, len(k) - 1)
        kk = k[p]
        hit = (kk >> 4) == (qs >> 4)
        if not hit.any():
            break
        own[oo[rows[hit]], kk[hit] & 15] = t_k[p[hit]]
    own_any = own.min(1)
    has_u = cu > 0
    # other users: queries sorted by item
    oi = np.argsort(ci, kind="stable")
    ci_s, up_s = ci[oi], upto[oi]
    v = np.empty(n, np.int64)
    v[oi] = count(q_any, ci_s, up_s)
    res[:, 10] = np.maximum(v - ((own_any <= upto) & has_u), 0)
    for et in range(1, 11):
        v[oi] = count(q_et, (ci_s << 4) | et, up_s)
        res[:, et - 1] = np.maximum(v - ((own[:, et] <= upto) & has_u), 0)
    f = f"{G['dir']}/_h_part{a}.npy"
    np.save(f, res)
    return a, f


for s in ["train", "val"]:
    n = np.asarray(A[s]["n_cand"])
    G["cu"] = np.repeat(np.asarray(A[s]["user_id"]).astype(np.int64), n)
    ct = np.repeat(np.asarray(A[s]["timestamp"]).astype(np.int64) - T0, n)
    G["ci"] = np.asarray(A[s]["c_item"]).astype(np.int64)
    G["upto"] = np.minimum(ct + rng.integers(0, DMAX + 1, len(ct)), 2**31 - 1)
    del ct
    G["dir"] = f"{PACK}/{s}"
    N = len(G["ci"])
    with mp.get_context("fork").Pool(args.procs) as pool:
        parts = dict(pool.imap_unordered(work, range(0, N, args.chunk)))
    say(split=s, parts=len(parts))
    src = np.load(f"{PACK}/{s}/c_stats.npy", mmap_mode="r")
    fout = f"{PACK}/{s}/c_stats_h.npy"
    if os.path.exists(
        fout
    ):  # check against the earlier (slow) script's columns 16 and 6
        prev = np.load(fout, mmap_mode="r")
        if prev.shape == src.shape:
            for a in sorted({0, max(0, ((N - 3_000_000) // args.chunk) * args.chunk)}):
                new = np.load(parts[a], mmap_mode="r")[:3_000_000]
                pv = np.asarray(prev[a : a + len(new)])
                say(
                    split=s,
                    check_rows_from=int(a),
                    col16_equal=round(float((pv[:, 16] == new[:, 10]).mean()), 6),
                    col6_equal=round(float((pv[:, 6] == new[:, 0]).mean()), 6),
                )
        del prev
    out = np.lib.format.open_memmap(fout, mode="w+", dtype=np.float32, shape=src.shape)
    z_new = z_old = 0
    for a in sorted(parts):
        blk = np.array(src[a : a + args.chunk])
        z_old += int((blk[:, 16] == 0).sum())
        blk[:, 6:17] = np.load(parts[a])
        z_new += int((blk[:, 16] == 0).sum())
        out[a : a + len(blk)] = blk
    out.flush()
    del out
    for f in parts.values():
        os.remove(f)
    say(
        split=s,
        zero_hist_users_new=round(z_new / N, 4),
        zero_hist_users_old=round(z_old / N, 4),
    )
te = np.load(f"{PACK}/test/c_stats.npy", mmap_mode="r")
say(split="test", zero_hist_users=round(float((np.asarray(te[:, 16]) == 0).mean()), 4))
