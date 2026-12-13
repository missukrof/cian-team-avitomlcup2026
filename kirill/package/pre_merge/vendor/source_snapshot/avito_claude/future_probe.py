"""Probe: finer use of the user's later feeds on val than the binary flags of blend.future_flags.

Per candidate of a feed with later feeds of the same user:
  new  - item appears in a later history but not in this feed's own history (event after this feed);
  old  - item in a later history and already in this feed's own history;
  et   - event type / source of the most recent occurrence among the new ones;
  cand - item is a candidate again in a later feed.
Prints contact rate per group, then NDCG of net + tier score, tier scores fitted on one half of val by time and applied to the other.

python future_probe.py --nets a/snapshots/c1,b/snapshots/c2
"""

import argparse
import json
from collections import defaultdict

import numpy as np

from blend import RUNS, evaluate, feed_rank, future_flags
from train_nn import Split


def groups(sp):
    users = np.asarray(sp.a["user_id"])
    ts = np.asarray(sp.a["timestamp"])
    c_item = np.asarray(sp.a["c_item"])
    h_item = np.asarray(sp.a["h_item"])
    h_et = np.asarray(sp.a["h_et"])
    h_src = np.asarray(sp.a["h_src"])
    n = len(c_item)
    g_new = np.zeros(n, bool)
    g_old = np.zeros(n, bool)
    g_cand = np.zeros(n, bool)
    et = np.full(n, -1, np.int16)
    src = np.full(n, -1, np.int16)
    n_later_feeds = np.zeros(n, np.int16)
    n_new_occ = np.zeros(n, np.int16)
    order = np.argsort(users, kind="stable")
    u = users[order]
    starts = np.flatnonzero(np.r_[True, u[1:] != u[:-1]])
    ends = np.r_[starts[1:], len(order)]
    for a, b in zip(starts, ends):
        if b - a < 2 or u[a] == 0:
            continue
        fs = order[a:b]
        fs = fs[np.argsort(ts[fs], kind="stable")]
        for j, f in enumerate(fs):
            later = fs[j + 1 :]
            later = later[ts[later] > ts[f]]
            if not len(later):
                continue
            own = set(h_item[sp.h_off[f] : sp.h_off[f + 1]].tolist())
            first = {}  # item -> (et, src) of the occurrence closest to feed f in time = latest positions of the earliest later feed
            cnt = defaultdict(int)
            hset = set()
            cset = set()
            for g in later[
                ::-1
            ]:  # latest feed first, so the earliest later feed overwrites
                hs = slice(sp.h_off[g], sp.h_off[g + 1])
                it, e, s = h_item[hs], h_et[hs], h_src[hs]
                for k in range(
                    len(it) - 1, -1, -1
                ):  # position 0 = most recent; keep the oldest occurrence in that feed
                    x = int(it[k])
                    if x not in own:
                        first[x] = (int(e[k]), int(s[k]))
                hset.update(it.tolist())
                cset.update(c_item[sp.c_off[g] : sp.c_off[g + 1]].tolist())
            for g in later:
                for x in set(h_item[sp.h_off[g] : sp.h_off[g + 1]].tolist()) - own:
                    cnt[x] += 1
            cs = range(sp.c_off[f], sp.c_off[f + 1])
            for r in cs:
                x = int(c_item[r])
                n_later_feeds[r] = len(later)
                if x in hset:
                    if x in own:
                        g_old[r] = True
                    else:
                        g_new[r] = True
                        et[r], src[r] = first[x]
                        n_new_occ[r] = cnt[x]
                if x in cset:
                    g_cand[r] = True
    return dict(
        new=g_new,
        old=g_old,
        cand=g_cand,
        et=et,
        src=src,
        n_later=n_later_feeds,
        n_new_occ=n_new_occ,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nets", required=True)
    ap.add_argument("--out", default="logs/future_probe.json")
    args = ap.parse_args()
    va = Split("val")
    y = np.asarray(va.a["c_y"]).astype(np.float64)
    G = groups(va)
    np.savez("logs/future_probe_val.npz", **G)
    fh, fc, _ = future_flags(va)
    has_later = G["n_later"] > 0
    res = {
        "rows": len(y),
        "share_with_later": float(has_later.mean()),
        "pos_with_later": float(y[has_later].sum() / y.sum()),
    }

    def rate(m):
        return {
            "rows": int(m.sum()),
            "share_pos": round(float(y[m].sum() / y.sum()), 4),
            "rate": round(float(y[m].mean()) if m.any() else 0, 4),
        }

    res["groups"] = {
        "new": rate(G["new"]),
        "old": rate(G["old"]),
        "cand_only": rate(G["cand"] & ~G["new"] & ~G["old"]),
        "later_none": rate(has_later & ~G["new"] & ~G["old"] & ~G["cand"]),
        "no_later": rate(~has_later),
        "new_and_cand": rate(G["new"] & G["cand"]),
        "new_not_cand": rate(G["new"] & ~G["cand"]),
        "old_and_cand": rate(G["old"] & G["cand"]),
        "old_not_cand": rate(G["old"] & ~G["cand"]),
    }
    res["new_by_et"] = {
        int(e): rate(G["new"] & (G["et"] == e)) for e in np.unique(G["et"][G["new"]])
    }
    res["new_by_src"] = {
        int(s): rate(G["new"] & (G["src"] == s)) for s in np.unique(G["src"][G["new"]])
    }
    res["new_by_occ"] = {
        int(k): rate(G["new"] & (np.minimum(G["n_new_occ"], 4) == k))
        for k in range(1, 5)
    }
    print(json.dumps(res, indent=1), flush=True)

    # tier key: group x event type (new), with cand flag
    key = np.zeros(len(y), np.int64)
    key[G["old"]] = 1
    key[G["new"]] = (
        100
        + G["et"][G["new"]].astype(np.int64) * 10
        + np.minimum(G["n_new_occ"][G["new"]], 3)
    )
    key += 1000 * G["cand"] + 5000 * has_later
    ts = np.asarray(va.a["timestamp"])
    early_feed = ts < np.median(ts)
    early = np.repeat(early_feed, np.diff(va.c_off))
    base_rate_all = y.mean()

    def tier_scores(mask_fit):
        out = np.zeros(len(y))
        for k in np.unique(key):
            m = key == k
            mf = m & mask_fit
            n1, p1 = mf.sum(), y[mf].sum()
            r = (p1 + 20 * base_rate_all) / (n1 + 20)  # shrink to the global rate
            out[m] = np.log(r / base_rate_all)
        return out

    tier = np.where(early, tier_scores(~early), tier_scores(early))
    nets = args.nets.split(",")
    ens = sum(
        feed_rank(va, np.load(f"{RUNS}/{n}/val_scores.npy").astype(np.float64))
        for n in nets
    ) / len(nets)
    m0, nd0 = evaluate(va, ens)
    m1, nd1 = evaluate(va, ens + 10.0 * fh - 0.5 * fc)
    res["ndcg"] = {"net": m0["val_all"], "net_binary_flags": m1["val_all"]}
    for w in [0.3, 1.0, 3.0, 10.0]:
        m2, nd2 = evaluate(va, ens + w * tier)
        d = nd2 - nd1
        res["ndcg"][f"net_tier_w{w}"] = {
            "val": m2["val_all"],
            "d_vs_binary": round(float(d.mean()), 5),
            "se": round(float(d.std() / np.sqrt(len(d))), 5),
        }
    print(json.dumps(res["ndcg"], indent=1), flush=True)
    json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
