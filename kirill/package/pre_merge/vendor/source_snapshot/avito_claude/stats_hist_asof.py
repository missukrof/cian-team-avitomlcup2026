"""Columns 6-16 (other users with the item in history) counted as of the feed time, the way test sees them.
Old columns count histories of all splits, so a train row sees weeks of future histories and a test row 0-4 days.
Here a (user, item, event type) pair counts for a row at time t if it first appears in a history of a feed with time <= t + D,
D ~ U(0, 4 days) per row for train and val; test keeps D = infinity (all histories, as before). Own user excluded.
Writes PACK/train/c_stats_h.npy (from c_stats.npy) and PACK/val/c_stats_h.npy; prints the share of rows with no history users.
python stats_hist_asof.py
"""

import json
import os

import numpy as np

from stats import PACK, SPLITS, load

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
    print(
        json.dumps({"hist": s, "events": int(m.sum()), "max_item": int(hi.max())}),
        flush=True,
    )
k, t = np.concatenate(keys), np.concatenate(tss)
del keys, tss
o = np.lexsort((t, k))
k, t = k[o], t[o]
del o
first = np.r_[True, k[1:] != k[:-1]]
k, t = k[first], t[first]  # (user, item, et) -> first feed time with it in history
print(json.dumps({"distinct_user_item_et": int(len(k))}), flush=True)
assert int(t.max()) < 2**31
assert int(((k & ((1 << 36) - 1)) >> 4).max()) < 2**28, (
    "item id too large for (item << 4 | et) << 31"
)
ie = k & ((1 << 36) - 1)  # item << 4 | et
q_et = np.sort((ie << 31) | t)  # per (item, et): sorted first times
ui = k >> 4  # user << 32 | item
o = np.lexsort((t, ui))
ui_s, t_s = ui[o], t[o]
f2 = np.r_[True, ui_s[1:] != ui_s[:-1]]
ui1, t1 = ui_s[f2], t_s[f2]  # (user, item) -> first time any type
q_any = np.sort(((ui1 & ((1 << 32) - 1)) << 31) | t1)
del o, ui_s, t_s, ui
k_sorted, t_k = k, t  # k is sorted


def count(q, item_key, upto):
    return np.searchsorted(q, (item_key << 31) | upto, side="right") - np.searchsorted(
        q, item_key << 31, side="left"
    )


def own_first(sorted_keys, times, query):
    idx = np.minimum(np.searchsorted(sorted_keys, query), len(sorted_keys) - 1)
    return np.where(sorted_keys[idx] == query, times[idx], np.int64(2**40))


for s in ["train", "val"]:
    n = np.asarray(A[s]["n_cand"])
    cu = np.repeat(np.asarray(A[s]["user_id"]).astype(np.int64), n)
    ct = np.repeat(np.asarray(A[s]["timestamp"]).astype(np.int64) - T0, n)
    ci = np.asarray(A[s]["c_item"]).astype(np.int64)
    upto = np.minimum(ct + rng.integers(0, DMAX + 1, len(ct)), 2**31 - 1)
    order = np.argsort(
        ci, kind="stable"
    )  # sorted queries: sequential memory access in searchsorted
    cu, ct, ci, upto = cu[order], ct[order], ci[order], upto[order]
    src = np.load(f"{PACK}/{s}/c_stats.npy", mmap_mode="r")
    cols = {}  # col -> contiguous file in row order; one sequential merge at the end
    tmp = np.empty(len(ci), np.float32)

    def put(col, v):
        tmp[order] = v
        f = f"{PACK}/{s}/_h_col{col}.npy"
        np.save(f, tmp)
        cols[col] = f
        print(json.dumps({"split": s, "col": col}), flush=True)

    own_any = own_first(ui1, t1, (cu << 32) | ci)
    put(16, np.maximum(count(q_any, ci, upto) - ((own_any <= upto) & (cu > 0)), 0))
    del own_any
    for et in range(1, 11):
        key = (ci << 4) | et
        own = own_first(k_sorted, t_k, (cu << 36) | key)
        put(5 + et, np.maximum(count(q_et, key, upto) - ((own <= upto) & (cu > 0)), 0))
    out = np.lib.format.open_memmap(
        f"{PACK}/{s}/c_stats_h.npy", mode="w+", dtype=np.float32, shape=src.shape
    )
    cm = {c: np.load(f, mmap_mode="r") for c, f in cols.items()}
    for a in range(0, len(src), 10_000_000):
        blk = np.array(src[a : a + 10_000_000])
        for c, v in cm.items():
            blk[:, c] = v[a : a + 10_000_000]
        out[a : a + 10_000_000] = blk
    out.flush()
    del cm
    for f in cols.values():
        os.remove(f)
    old = np.load(f"{PACK}/{s}/c_stats.npy", mmap_mode="r")
    print(
        json.dumps(
            {
                "split": s,
                "zero_hist_users_new": round(float((out[:, 16] == 0).mean()), 4),
                "zero_hist_users_old": round(
                    float((np.asarray(old[:, 16]) == 0).mean()), 4
                ),
                "mean_log_new": round(float(np.log1p(out[:, 16]).mean()), 3),
                "mean_log_old": round(
                    float(np.log1p(np.asarray(old[:, 16])).mean()), 3
                ),
            }
        ),
        flush=True,
    )
te = np.load(f"{PACK}/test/c_stats.npy", mmap_mode="r")
print(
    json.dumps(
        {
            "split": "test",
            "zero_hist_users": round(float((np.asarray(te[:, 16]) == 0).mean()), 4),
            "mean_log": round(float(np.log1p(np.asarray(te[:, 16])).mean()), 3),
        }
    )
)
