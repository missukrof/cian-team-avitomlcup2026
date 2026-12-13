"""Probe: does item co-visitation add signal on val over the best net?

Source = train only (strictly before val). Two matrices restricted to (val history item, val candidate item) pairs:
  hh  - history items within W positions of each other in the same train history (both orders);
  hc  - history item of a train feed x contacted candidate of that feed.
Per val candidate: sum / max over the feed history (all and first 32 positions) of both, normalised by popularity.
Then: NDCG of net + w * feature, w tuned on one half of val by time and reported on the other.

python covis_probe.py --net scr_recent_lag/snapshots/c1 [--w 4]
"""

import argparse
import json
import time

import numpy as np

from blend import RUNS, feed_rank
from train_nn import Split, ndcg_feed

PACK = "work/tmp/avito_claude/packed"
SH = np.int64(27)  # item ids < 2**27


def col(split, k):
    return np.load(f"{PACK}/{split}/{k}.npy", mmap_mode="r")


def offsets(n):
    return np.r_[0, np.cumsum(np.asarray(n, np.int64))]


def log(t0, **kw):
    print(json.dumps({**kw, "sec": round(time.time() - t0)}), flush=True)


def count_keys(chunks):
    k = np.concatenate(chunks) if chunks else np.zeros(0, np.int64)
    return np.unique(k, return_counts=True)


def lookup(keys, cnt, q):
    if not len(keys):
        return np.zeros(len(q), np.float32)
    i = np.minimum(np.searchsorted(keys, q), len(keys) - 1)
    return np.where(keys[i] == q, cnt[i], 0).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True)
    ap.add_argument("--w", type=int, default=4)
    ap.add_argument("--out", default="logs/covis_probe.json")
    args = ap.parse_args()
    t0 = time.time()

    vh = np.asarray(col("val", "h_item")).astype(np.int64)
    vc = np.asarray(col("val", "c_item")).astype(np.int64)
    top = (
        int(
            max(
                vh.max(),
                vc.max(),
                np.asarray(col("train", "h_item")).max(),
                np.asarray(col("train", "c_item")).max(),
            )
        )
        + 1
    )
    in_vh = np.zeros(top, bool)
    in_vh[vh] = True
    in_vc = np.zeros(top, bool)
    in_vc[vc] = True
    log(t0, step="val sets", hist_items=int(in_vh.sum()), cand_items=int(in_vc.sum()))

    # popularity in train: history occurrences and contacts of each val candidate item
    th = np.asarray(col("train", "h_item"))
    pop_h = np.bincount(th[in_vc[th]], minlength=top).astype(np.float32)
    tci = np.asarray(col("train", "c_item"))
    ty = np.asarray(col("train", "c_y")).astype(bool)
    pos_mask = ty & in_vc[tci]
    pop_c = np.bincount(tci[pos_mask], minlength=top).astype(np.float32)
    log(
        t0,
        step="popularity",
        val_cands_in_train_hist=float((pop_h[vc] > 0).mean()),
        val_cands_contacted=float((pop_c[vc] > 0).mean()),
    )

    # hh: neighbours within W positions of the same train history
    t_hoff = offsets(col("train", "n_hist"))
    feed_of = np.repeat(np.arange(len(t_hoff) - 1, dtype=np.int32), np.diff(t_hoff))
    a_ok, b_ok = in_vh[th], in_vc[th]
    chunks = []
    for k in range(1, args.w + 1):
        same = feed_of[:-k] == feed_of[k:]
        m1 = same & a_ok[:-k] & b_ok[k:]
        m2 = same & a_ok[k:] & b_ok[:-k]
        x, y = th[:-k], th[k:]
        chunks.append((x[m1].astype(np.int64) << SH) | y[m1])
        chunks.append((y[m2].astype(np.int64) << SH) | x[m2])
        log(t0, step=f"hh offset {k}", pairs=int(m1.sum() + m2.sum()))
    del feed_of, a_ok, b_ok
    hh_k, hh_n = count_keys(chunks)
    del chunks
    log(t0, step="hh", keys=len(hh_k), total=int(hh_n.sum()))

    # hc: history items of a train feed x its contacted candidates (val candidate items only)
    t_coff = offsets(col("train", "n_cand"))
    pidx = np.flatnonzero(pos_mask)
    pfeed = np.searchsorted(t_coff, pidx, side="right") - 1
    chunks = []
    for s in range(0, len(pidx), 200000):
        f = pfeed[s : s + 200000]
        c = tci[pidx[s : s + 200000]].astype(np.int64)
        ln = (t_hoff[f + 1] - t_hoff[f]).astype(np.int64)
        start = np.repeat(t_hoff[f], ln)
        pos = np.arange(ln.sum()) - np.repeat(np.cumsum(ln) - ln, ln)
        h = th[start + pos].astype(np.int64)
        cc = np.repeat(c, ln)
        ok = in_vh[h]
        chunks.append((h[ok] << SH) | cc[ok])
    hc_k, hc_n = count_keys(chunks)
    del chunks
    log(t0, step="hc", positives=len(pidx), keys=len(hc_k), total=int(hc_n.sum()))

    # val features
    va = Split("val")
    v_hoff, v_coff = offsets(col("val", "n_hist")), offsets(col("val", "n_cand"))
    nf = len(v_coff) - 1
    F = np.zeros((len(vc), 8), np.float32)
    for i in range(nf):
        h = vh[v_hoff[i] : v_hoff[i + 1]]
        c = vc[v_coff[i] : v_coff[i + 1]]
        if not len(h):
            continue
        q = ((h[:, None] << SH) | c[None, :]).ravel()
        a = lookup(hh_k, hh_n, q).reshape(len(h), len(c))
        b = lookup(hc_k, hc_n, q).reshape(len(h), len(c))
        r = slice(v_coff[i], v_coff[i + 1])
        F[r, 0], F[r, 1], F[r, 2], F[r, 3] = a.sum(0), a.max(0), a[:32].sum(0), b.sum(0)
        F[r, 4], F[r, 5] = b.max(0), b[:32].sum(0)
    F[:, 6] = F[:, 0] / (pop_h[vc] + 10.0)
    F[:, 7] = F[:, 3] / (pop_c[vc] + 3.0)
    names = [
        "hh_sum",
        "hh_max",
        "hh_sum32",
        "hc_sum",
        "hc_max",
        "hc_sum32",
        "hh_norm",
        "hc_norm",
    ]
    log(
        t0,
        step="features",
        nonzero={n: round(float((F[:, j] > 0).mean()), 4) for j, n in enumerate(names)},
    )

    y = np.asarray(va.a["c_y"]).astype(np.float64)
    ts = np.asarray(va.a["timestamp"])
    early = ts < np.median(ts)

    def nd(s):
        return np.array(
            [
                ndcg_feed(
                    s[va.c_off[i] : va.c_off[i + 1]], y[va.c_off[i] : va.c_off[i + 1]]
                )
                for i in range(len(va))
            ]
        )

    net = feed_rank(va, np.load(f"{RUNS}/{args.net}/val_scores.npy").astype(np.float64))
    base = nd(net)
    res = {"net": args.net, "net_val": float(base.mean()), "features": {}}
    for j, n in enumerate(names):
        x = np.log1p(F[:, j]) if not n.endswith("norm") else np.log1p(10 * F[:, j])
        alone = nd(x + 1e-6 * net)
        grid = {}
        for w in [0.003, 0.01, 0.03, 0.1, 0.3]:
            grid[w] = nd(net + w * x)
        best_e = max(grid, key=lambda w: grid[w][early].mean())
        best_l = max(grid, key=lambda w: grid[w][~early].mean())
        cross = (grid[best_e][~early].sum() + grid[best_l][early].sum()) / len(base)
        d = np.where(early, grid[best_l], grid[best_e]) - base
        res["features"][n] = {
            "alone": round(float(alone.mean()), 5),
            "w_early": best_e,
            "w_late": best_l,
            "cross_val": round(float(cross), 5),
            "gain": round(float(d.mean()), 5),
            "se": round(float(d.std() / np.sqrt(len(d))), 5),
        }
        log(t0, feature=n, **res["features"][n])
    json.dump(res, open(args.out, "w"), indent=1)
    np.save("logs/covis_probe_val_F.npy", F)
    log(t0, step="done", net_val=res["net_val"])


if __name__ == "__main__":
    main()
