"""Item statistics aligned with candidate rows of every split -> PACK/<split>/c_stats.npy (float32, rows x K).

Columns (all counts are log1p-transformed in the model):
  0-2   feeds where the item is a candidate in train / val / test
  3     train positives of the item, own row excluded
  4     train expected positives under position examination, own row excluded
  5     position-debiased train contact rate with a prior, own row excluded
  6-15  distinct other users with the item in history, per event type 1..10
  16    distinct other users with the item in history, any event type
"""

import json

import numpy as np

PACK = "work/tmp/avito_claude/packed"
SPLITS = ["train", "val", "test"]
K = 17


def load(split):
    d = f"{PACK}/{split}"
    a = {
        k: np.load(f"{d}/{k}.npy", mmap_mode="r")
        for k in json.load(open(f"{d}/meta.json"))
        if k != "feeds"
    }
    return a


def _sorted_search(keys_sorted, query):
    """searchsorted on sorted queries (sequential memory access), results returned in query order."""
    order = np.argsort(query, kind="stable")
    idx = np.empty(len(query), np.int64)
    idx[order] = np.searchsorted(keys_sorted, query[order])
    return np.minimum(idx, len(keys_sorted) - 1)


def member(keys_sorted, query):
    return keys_sorted[_sorted_search(keys_sorted, query)] == query


def count_lookup(keys_sorted, counts, query):
    idx = _sorted_search(keys_sorted, query)
    hit = keys_sorted[idx] == query
    return np.where(hit, counts[idx], 0)


def main():
    A = {s: load(s) for s in SPLITS}
    rows = {s: len(A[s]["c_item"]) for s in SPLITS}
    cand_user = {
        s: np.repeat(np.asarray(A[s]["user_id"]), np.asarray(A[s]["n_cand"]))
        for s in SPLITS
    }
    cand_item = {s: np.asarray(A[s]["c_item"]).astype(np.int64) for s in SPLITS}
    out = {s: np.zeros((rows[s], K), np.float32) for s in SPLITS}

    # 0-2: candidate appearance counts per split (feeds; an item appears at most once per feed)
    for j, s in enumerate(SPLITS):
        u, c = np.unique(cand_item[s], return_counts=True)
        for t in SPLITS:
            out[t][:, j] = count_lookup(u, c, cand_item[t])
        print("cand counts", s, len(u), flush=True)

    # 3-5: train labels with position examination, leave own row out
    y = np.asarray(A["train"]["c_y"]).astype(np.float64)
    pos = np.asarray(A["train"]["c_pos"]).astype(np.int64)
    pmax = 1024
    pc = np.minimum(pos, pmax - 1)
    rate = np.bincount(pc, weights=y, minlength=pmax) / np.maximum(
        np.bincount(pc, minlength=pmax), 1
    )
    # smooth tail: monotone non-increasing envelope after position 50
    exam = rate / rate[0]
    for p in range(51, pmax):
        exam[p] = min(exam[p], exam[p - 1]) if exam[p] > 0 else exam[p - 1]
    e = exam[pc]
    it = cand_item["train"]
    u, inv = np.unique(it, return_inverse=True)
    P = np.bincount(inv, weights=y)
    E = np.bincount(inv, weights=e)
    prior_rate = y.sum() / e.sum()
    alpha = 2.0
    for s in SPLITS:
        idx = np.searchsorted(u, cand_item[s])
        idx = np.minimum(idx, len(u) - 1)
        hit = u[idx] == cand_item[s]
        p_ = np.where(hit, P[idx], 0.0)
        e_ = np.where(hit, E[idx], 0.0)
        if s == "train":
            p_ = p_ - y
            e_ = e_ - e
        out[s][:, 3] = p_
        out[s][:, 4] = e_
        out[s][:, 5] = (p_ + alpha * prior_rate) / (e_ + alpha) / prior_rate
    print(
        "train label stats done; prior rate",
        prior_rate,
        "exam[0,5,20,50,100,300]",
        exam[[0, 5, 20, 50, 100, 300]].round(3),
        flush=True,
    )
    del y, pos, pc, e, it, inv

    # 6-16: distinct other users with the item in history, per event type
    keys = []
    for s in SPLITS:
        hu = np.repeat(
            np.asarray(A[s]["user_id"]).astype(np.int64), np.asarray(A[s]["n_hist"])
        )
        hi = np.asarray(A[s]["h_item"]).astype(np.int64)
        he = np.asarray(A[s]["h_et"]).astype(np.int64)
        m = (hu > 0) & (hi > 0)
        keys.append((hu[m] << 36) | (hi[m] << 4) | he[m])
        print(
            "hist keys",
            s,
            int(m.sum()),
            "max user",
            int(hu.max()),
            "max item",
            int(hi.max()),
            flush=True,
        )
    keys = np.unique(np.concatenate(keys))
    print("distinct (user,item,etype)", len(keys), flush=True)
    item_et = keys & ((1 << 36) - 1)
    user_item = keys >> 4
    ie_u, ie_c = np.unique(item_et, return_counts=True)
    ui = np.unique(user_item)
    i_u, i_c = np.unique(ui & ((1 << 32) - 1), return_counts=True)
    for s in SPLITS:
        cu = cand_user[s].astype(np.int64)
        ci = cand_item[s]
        own_any = member(ui, (cu << 32) | ci) & (cu > 0)
        tot = count_lookup(i_u, i_c, ci) - own_any
        out[s][:, 16] = np.maximum(tot, 0)
        for t in range(1, 11):
            q = (ci << 4) | t
            own = member(keys, (cu << 36) | q) & (cu > 0)
            out[s][:, 5 + t] = np.maximum(count_lookup(ie_u, ie_c, q) - own, 0)
        print("hist counts", s, flush=True)

    for s in SPLITS:
        np.save(f"{PACK}/{s}/c_stats.npy", out[s])
        nz = (out[s] > 0).mean(0).round(3).tolist()
        print("saved", s, out[s].shape, "nonzero frac", nz, flush=True)


if __name__ == "__main__":
    main()
