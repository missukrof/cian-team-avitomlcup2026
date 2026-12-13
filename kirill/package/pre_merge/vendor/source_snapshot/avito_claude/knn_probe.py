"""Probe: popularity of the nearest embedding neighbours as a signal for val candidates (especially items without own stats).

Reference set: items that appear in user histories (all splits) at least MIN_USERS times, with the number of distinct users.
Neighbours by cosine on item embeddings; within-feed AUC on randomized val.
"""

import json
import time

import numpy as np
import torch

PACK = "work/tmp/avito_claude/packed"
DATA = "work/avito_jupyter_bundle/work/data/competition"
MIN_USERS, K = 3, 10


def emb_table(split):
    m = json.load(open(f"{DATA}/{split}/item_embeddings/data.meta"))
    return np.memmap(
        f"{DATA}/{split}/item_embeddings/data.memmap",
        mode="r",
        dtype=m["dtype"],
        shape=tuple(m["shape"]),
    )


def load(split, k):
    return np.load(f"{PACK}/{split}/{k}.npy", mmap_mode="r")


def main():
    t0 = time.time()
    # reference: distinct (user, item) history pairs per item, with one embedding row per item
    keys, embrow, esplit = [], [], []
    for si, split in enumerate(["train", "val", "test"]):
        u = np.repeat(
            np.asarray(load(split, "user_id")).astype(np.int64),
            np.asarray(load(split, "n_hist")),
        )
        it = np.asarray(load(split, "h_item")).astype(np.int64)
        e = np.asarray(load(split, "h_emb")).astype(np.int64)
        m = (u > 0) & (it > 0) & (e >= 0)
        keys.append((u[m] << 32) | it[m])
        embrow.append(np.stack([it[m], e[m], np.full(m.sum(), si)], 1))
    k = np.unique(np.concatenate(keys))
    items, users = np.unique(k & ((1 << 32) - 1), return_counts=True)
    er = np.concatenate(embrow)
    o = np.unique(er[:, 0], return_index=True)[1]
    er = er[o]  # one (item, emb_idx, split) per item
    pos = np.searchsorted(er[:, 0], items)
    keep = users >= MIN_USERS
    ref_items, ref_users, ref_rows = items[keep], users[keep], er[pos[keep]]
    print(
        "history items",
        len(items),
        "reference items (>= %d users)" % MIN_USERS,
        len(ref_items),
        round(time.time() - t0),
        flush=True,
    )
    tabs = [emb_table(s) for s in ["train", "val", "test"]]
    R = np.zeros((len(ref_items), 128), np.float32)
    for si in range(3):
        m = ref_rows[:, 2] == si
        R[m] = tabs[si][ref_rows[m, 1]]
    R /= np.linalg.norm(R, axis=1, keepdims=True) + 1e-6
    R = torch.from_numpy(R.astype(np.float16)).cuda()
    ref_logu = torch.from_numpy(np.log1p(ref_users).astype(np.float32)).cuda()
    # queries: val candidates (unique items)
    vi = np.asarray(load("val", "c_item")).astype(np.int64)
    ve = np.asarray(load("val", "c_emb")).astype(np.int64)
    vy = np.asarray(load("val", "c_y")).astype(np.float64)
    st = np.load(f"{PACK}/val/c_stats.npy", mmap_mode="r")
    own = np.asarray(st[:, 16])
    uq, first = np.unique(vi, return_index=True)
    Q = tabs[1][np.maximum(ve[first], 0)].astype(np.float32)
    Q = torch.nn.functional.normalize(torch.from_numpy(Q).cuda().half(), dim=1)
    top_s, top_u = [], []
    for a in range(0, len(Q), 4096):
        best_s = torch.full(
            (min(4096, len(Q) - a), K), -2.0, device="cuda", dtype=torch.half
        )
        best_i = torch.zeros_like(best_s, dtype=torch.long)
        for b in range(0, len(R), 1 << 18):
            s = Q[a : a + 4096] @ R[b : b + (1 << 18)].T
            v, i = s.topk(K, 1)
            cs = torch.cat([best_s, v], 1)
            ci = torch.cat([best_i, i + b], 1)
            v2, j = cs.topk(K, 1)
            best_s, best_i = v2, ci.gather(1, j)
        top_s.append(best_s.float().cpu())
        top_u.append(ref_logu[best_i].cpu())
    S = torch.cat(top_s).numpy()
    U = torch.cat(top_u).numpy()
    print(
        "knn done",
        round(time.time() - t0),
        "median top1 sim",
        float(np.median(S[:, 0])),
        flush=True,
    )
    # exclude the item itself if it is in the reference set (sim ~ 1 and same item): drop neighbours with sim > 0.999
    w = np.where(S > 0.999, 0, np.maximum(S, 0) ** 4)
    nb_pop = (w * U).sum(1) / np.maximum(w.sum(1), 1e-6)
    nb_max = np.where(S > 0.999, 0, U).max(1)
    inv = np.searchsorted(uq, vi)
    feats = {
        "own_hist_users": np.log1p(own),
        "nb_pop_weighted": nb_pop[inv],
        "nb_pop_max": nb_max[inv],
        "nb_top1_sim": np.where(S[:, 0] > 0.999, S[:, 1], S[:, 0])[inv],
    }
    nc = np.asarray(load("val", "n_cand"))
    off = np.r_[0, np.cumsum(nc)]
    rng = np.random.default_rng(0)

    def feed_auc(x, rows=None):
        aucs = []
        for f in range(len(nc)):
            a, b = off[f], off[f + 1]
            y, xx = vy[a:b], x[a:b]
            if rows is not None:
                sel = rows[a:b]
                y, xx = y[sel], xx[sel]
            if 0 < y.sum() < len(y):
                r = (xx + rng.random(len(y)) * 1e-9).argsort().argsort()
                npos = y.sum()
                aucs.append(
                    (r[y > 0].sum() - npos * (npos - 1) / 2) / (npos * (len(y) - npos))
                )
        return float(np.mean(aucs)), len(aucs)

    cold = own == 0
    print(
        "share of val candidates without own history stats:",
        round(float(cold.mean()), 3),
    )
    for name, x in feats.items():
        print(
            f"{name:18s} AUC all {feed_auc(x)[0]:.4f}   AUC among cold candidates {feed_auc(x, cold)[0]:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
