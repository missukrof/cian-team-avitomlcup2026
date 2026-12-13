"""Probe for levers on val: where the ensemble loses NDCG, and whether val labels as an item statistic help.

1. Segments of val feeds (unknown user, history length, share of candidates seen in train, feed length): share of feeds,
   NDCG of the ensemble with the later-feed correction.
2. Overlap: test candidates whose item is a val candidate; test users seen in val / train.
3. Val-label item statistic: contacts of the item in other val feeds (all other feeds, or only earlier ones = honest analog
   of test, which sees all of val as its past). NDCG of ens + w * log-rate, w tuned on one half of val by time, scored on the other.

python lever_probe.py --nets a/snapshots/c1,b/snapshots/c2
"""

import argparse
import json

import numpy as np

from blend import RUNS, evaluate, feed_rank, future_flags
from train_nn import Split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nets", required=True)
    ap.add_argument("--out", default="logs/lever_probe.json")
    args = ap.parse_args()
    va, te = Split("val", True), Split("test", True)
    y = np.asarray(va.a["c_y"]).astype(np.float64)
    nets = args.nets.split(",")
    ens = sum(
        feed_rank(va, np.load(f"{RUNS}/{n}/val_scores.npy").astype(np.float64))
        for n in nets
    ) / len(nets)
    fh, fc, _ = future_flags(va)
    s0 = ens + 10.0 * fh - 0.5 * fc
    m0, nd = evaluate(va, s0)
    res = {"ens": m0}
    feed_of = np.repeat(np.arange(len(va)), np.diff(va.c_off))
    nfe = len(va)

    def per_feed(x):
        return np.bincount(feed_of, weights=x, minlength=nfe)

    npos = per_feed(y)
    has_pos = npos > 0
    uid = np.asarray(va.a["user_id"])
    nh = np.asarray(va.a["n_hist"])
    nc = np.asarray(va.a["n_cand"])
    seen = per_feed((np.asarray(va.st[:, 0]) > 0).astype(float)) / nc
    seg = {}

    def add(name, m):
        seg[name] = {
            "feeds": round(float(m.mean()), 4),
            "with_pos": round(float(has_pos[m].mean()), 4),
            "ndcg": round(float(nd[m].mean()), 4),
            "share_of_total": round(float(nd[m].sum() / nd.sum()), 4),
        }

    add("all", np.ones(nfe, bool))
    add("uid0", uid == 0)
    add("uid_known", uid != 0)
    for lo, hi in [(0, 1), (1, 16), (16, 64), (64, 200), (200, 257)]:
        add(f"hist_{lo}_{hi}", (nh >= lo) & (nh < hi))
    for lo, hi in [(0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.01)]:
        add(f"seen_{lo}_{hi}", (seen >= lo) & (seen < hi))
    for lo, hi in [(0, 30), (30, 60), (60, 100), (100, 150), (150, 10000)]:
        add(f"ncand_{lo}_{hi}", (nc >= lo) & (nc < hi))
    for lo, hi in [(1, 2), (2, 3), (3, 1000)]:
        add(f"npos_{lo}_{hi}", (npos >= lo) & (npos < hi))
    res["segments"] = seg
    print(json.dumps(seg, indent=1), flush=True)

    # overlap
    vi = np.asarray(va.a["c_item"])
    ti = np.asarray(te.a["c_item"])
    vset = np.unique(vi)
    tu, vu = np.asarray(te.a["user_id"]), np.unique(uid[uid != 0])
    trn_u = np.unique(np.asarray(Split("train").a["user_id"]))
    t_ts = np.asarray(te.a["timestamp"])
    t_early = np.repeat(t_ts < np.quantile(t_ts, 0.3), np.diff(te.c_off))
    in_v = np.isin(ti, vset)
    res["overlap"] = {
        "test_cand_in_val_cands": round(float(in_v.mean()), 4),
        "test_public_cand_in_val": round(float(in_v[t_early].mean()), 4),
        "test_private_cand_in_val": round(float(in_v[~t_early].mean()), 4),
        "test_feeds_uid0": round(float((tu == 0).mean()), 4),
        "test_users_in_val": round(float(np.isin(tu[tu != 0], vu).mean()), 4),
        "test_users_in_train": round(float(np.isin(tu[tu != 0], trn_u).mean()), 4),
        "val_users_in_train": round(float(np.isin(uid[uid != 0], trn_u).mean()), 4),
        "test_cand_seen_train": round(float((np.asarray(te.st[:, 0]) > 0).mean()), 4),
    }
    print(json.dumps(res["overlap"], indent=1), flush=True)

    # val-label item statistic
    vts = np.asarray(va.a["timestamp"])
    rts = vts[feed_of]
    o = np.lexsort((rts, vi))
    vis, rs, ys = vi[o], rts[o], y[o]
    st = np.flatnonzero(np.r_[True, vis[1:] != vis[:-1]])
    grp = np.repeat(np.arange(len(st)), np.diff(np.r_[st, len(vis)]))
    P = np.bincount(grp, weights=ys)
    N = np.bincount(grp)
    p_other = np.empty(len(y))
    n_other = np.empty(len(y))
    p_other[o] = P[grp] - ys
    n_other[o] = N[grp] - 1
    # earlier feeds only: cumulative before this row's timestamp within the item group
    cp = np.cumsum(ys) - np.r_[0, np.cumsum(ys)][st][grp]
    cn = np.arange(len(ys)) - st[grp]
    # rows with equal timestamps share a feed; exclusive prefix = cumulative minus own
    p_prev = np.empty(len(y))
    n_prev = np.empty(len(y))
    p_prev[o] = cp - ys
    n_prev[o] = cn
    base = y.mean()
    early_f = vts < np.median(vts)
    early = early_f[feed_of]
    out = {}
    for name, p, n in [
        ("other_all", p_other, n_other),
        ("earlier_only", p_prev, n_prev),
    ]:
        cov = n > 0
        for a in [5.0, 20.0]:
            x = np.log((p + a * base) / (n + a) / base)
            grid = {w: evaluate(va, s0 + w * x)[1] for w in [0.03, 0.1, 0.3, 1.0, 3.0]}
            be = max(grid, key=lambda w: grid[w][early_f].mean())
            bl = max(grid, key=lambda w: grid[w][~early_f].mean())
            d = np.where(early_f, grid[bl], grid[be]) - nd
            out[f"{name}_a{a}"] = {
                "coverage": round(float(cov.mean()), 4),
                "pos_covered": round(float(y[cov].sum() / y.sum()), 4),
                "w_early": be,
                "w_late": bl,
                "gain": round(float(d.mean()), 5),
                "se": round(float(d.std() / np.sqrt(len(d))), 5),
                "gain_by_w": {w: round(float((grid[w] - nd).mean()), 5) for w in grid},
            }
            print(name, a, json.dumps(out[f"{name}_a{a}"]), flush=True)
    res["val_label_stat"] = out
    json.dump(res, open(args.out, "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
