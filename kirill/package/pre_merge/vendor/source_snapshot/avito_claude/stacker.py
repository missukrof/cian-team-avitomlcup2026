"""Second-level LightGBM ranker trained on randomized val feeds (the only labelled data distributed like test).

python stacker.py --runs night_dcn_mlm/snapshots/c1,scr_recent_lag/snapshots/c1 --out stack_v1
Features: network scores (raw, within-feed rank and z-score), item stats, f1-f5, category, feed size, own-history flags,
later-feed flags, same-split transductive counts. 5-fold CV grouped by user on val gives out-of-fold scores that are
compared with the networks alone on the same feeds; the final model is fit on all of val and scores test.
Writes runs/<out>/{val_scores.npy (out-of-fold), test_scores.npy, result.json}.
"""

import argparse
import json
import os

import lightgbm as lgb
import numpy as np

from blend import future_flags
from train_nn import Split, ndcg_feed

RUNS = os.path.expanduser("~/avito_claude/runs")


def feed_transforms(sp, s):
    rank = np.empty_like(s, dtype=np.float32)
    z = np.empty_like(s, dtype=np.float32)
    for i in range(len(sp)):
        a, b = sp.c_off[i], sp.c_off[i + 1]
        x = s[a:b].astype(np.float64)
        rank[a:b] = x.argsort(kind="stable").argsort() / max(b - a - 1, 1)
        z[a:b] = (x - x.mean()) / (x.std() + 1e-9)
    return rank, z


def own_history(sp):
    """Per candidate: item is in this user's own history (flag, number of times, position from the end of the last one)."""
    nc, nh = sp.n_cand.astype(np.int64), sp.n_hist.astype(np.int64)
    f_c = np.repeat(np.arange(len(sp), dtype=np.int64), nc)
    f_h = np.repeat(np.arange(len(sp), dtype=np.int64), nh)
    ci = np.asarray(sp.a["c_item"]).astype(np.int64)
    hi = np.asarray(sp.a["h_item"]).astype(np.int64)
    pos_from_end = (
        np.concatenate([np.arange(n, 0, -1) for n in nh])
        if len(hi)
        else np.zeros(0, np.int64)
    )
    hk = (f_h << 32) | hi
    o = np.argsort(hk, kind="stable")
    hk_s, pe_s = hk[o], pos_from_end[o]
    u, first, cnt = np.unique(hk_s, return_index=True, return_counts=True)
    last_pe = np.minimum.reduceat(pe_s, first)
    ck = (f_c << 32) | ci
    idx = np.minimum(np.searchsorted(u, ck), len(u) - 1)
    hit = u[idx] == ck
    return (
        hit.astype(np.float32),
        np.where(hit, cnt[idx], 0).astype(np.float32),
        np.where(hit, last_pe[idx], 999).astype(np.float32),
    )


def same_split_counts(sp):
    """Distinct feeds of the split where the item is a candidate / in history, per 10k feeds of the split."""
    ci = np.asarray(sp.a["c_item"]).astype(np.int64)
    hi = np.asarray(sp.a["h_item"]).astype(np.int64)
    f_h = np.repeat(np.arange(len(sp), dtype=np.int64), sp.n_hist.astype(np.int64))
    hk = np.unique((hi << 32) | f_h)
    hu, hc = np.unique(hk >> 32, return_counts=True)
    cu, cc = np.unique(ci, return_counts=True)
    norm = 1e4 / len(sp)

    def look(u, c, q):
        idx = np.minimum(np.searchsorted(u, q), len(u) - 1)
        return np.where(u[idx] == q, c[idx], 0).astype(np.float32) * norm

    return look(cu, cc, ci), look(hu, hc, ci)


def features(sp, runs, split):
    cols, names = [], []
    for j, r in enumerate(runs):
        s = np.load(f"{RUNS}/{r}/{split}_scores.npy").astype(np.float32)
        rank, z = feed_transforms(sp, s)
        cols += [s, rank, z]
        names += [f"net{j}_raw", f"net{j}_rank", f"net{j}_z"]
    st = np.load(f"work/tmp/avito_claude/packed/{sp.name}/c_stats.npy", mmap_mode="r")
    st = np.log1p(np.asarray(st, dtype=np.float32))
    cols += [st[:, k] for k in range(st.shape[1])]
    names += [f"stat{k}" for k in range(st.shape[1])]
    cf = np.asarray(sp.a["c_f"]).astype(np.float32)
    cols += [cf[:, k] for k in range(5)]
    names += [f"f{k + 1}" for k in range(5)]
    cols.append(np.asarray(sp.a["c_cat"]).astype(np.float32))
    names.append("cat")
    cols.append(np.repeat(sp.n_cand, sp.n_cand).astype(np.float32))
    names.append("n_cand")
    cols.append(np.repeat(sp.n_hist, sp.n_cand).astype(np.float32))
    names.append("n_hist")
    cols.append(
        np.repeat(np.asarray(sp.a["user_id"]) == 0, sp.n_cand).astype(np.float32)
    )
    names.append("anon")
    h1, h2, h3 = own_history(sp)
    cols += [h1, h2, h3]
    names += ["own_hist", "own_hist_n", "own_hist_pos_from_end"]
    fh, fc, _ = future_flags(sp)
    cols += [fh.astype(np.float32), fc.astype(np.float32)]
    names += ["later_hist", "later_cand"]
    a, b = same_split_counts(sp)
    cols += [a, b]
    names += ["split_cand_feeds", "split_hist_feeds"]
    return np.stack(cols, 1), names


def ndcg_all(sp, scores):
    y = np.asarray(sp.a["c_y"]).astype(np.float64)
    return np.array(
        [
            ndcg_feed(
                scores[sp.c_off[i] : sp.c_off[i + 1]], y[sp.c_off[i] : sp.c_off[i + 1]]
            )
            for i in range(len(sp))
        ]
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=600)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--leaves", type=int, default=31)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    runs = args.runs.split(",")
    va, te = Split("val"), Split("test")
    Xv, names = features(va, runs, "val")
    Xt, _ = features(te, runs, "test")
    y = np.asarray(va.a["c_y"]).astype(np.float32)
    print("features", len(names), "val rows", len(Xv), flush=True)
    users = np.asarray(va.a["user_id"]).astype(np.int64)
    groups = np.where(users > 0, users, -1 - np.arange(len(va)))
    ug = np.unique(groups)
    fold_of_group = np.random.default_rng(0).integers(0, 5, len(ug))
    feed_fold = fold_of_group[np.searchsorted(ug, groups)]
    params = dict(
        objective="lambdarank",
        learning_rate=args.lr,
        num_leaves=args.leaves,
        min_data_in_leaf=100,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=1,
        lambda_l2=1.0,
        num_threads=args.threads,
        lambdarank_truncation_level=1000,
        verbose=-1,
        seed=7,
    )
    checkpoints = [100, 200, 300, 400, 600, 800]
    checkpoints = [c for c in checkpoints if c <= args.rounds]
    oof = {c: np.zeros(len(Xv), np.float64) for c in checkpoints}
    gains = np.zeros(len(names))
    for k in range(5):
        tr_f, te_f = np.flatnonzero(feed_fold != k), np.flatnonzero(feed_fold == k)
        rows = lambda fs: np.concatenate(
            [np.arange(va.c_off[f], va.c_off[f + 1]) for f in fs]
        )
        rtr, rte = rows(tr_f), rows(te_f)
        ds = lgb.Dataset(
            Xv[rtr],
            y[rtr],
            group=va.n_cand[tr_f],
            feature_name=names,
            free_raw_data=False,
        )
        m = lgb.train(params, ds, num_boost_round=args.rounds)
        for c in checkpoints:
            oof[c][rte] = m.predict(Xv[rte], num_iteration=c)
        gains += m.feature_importance("gain")
        print("fold", k, "done", flush=True)
    base = {
        r: float(ndcg_all(va, np.load(f"{RUNS}/{r}/val_scores.npy")).mean())
        for r in runs
    }
    res = {
        "base_networks": base,
        "stacker_oof": {c: float(ndcg_all(va, oof[c]).mean()) for c in checkpoints},
    }
    best_c = max(res["stacker_oof"], key=res["stacker_oof"].get)
    top = np.argsort(-gains)[:20]
    res["top_features"] = [
        (names[i], round(float(gains[i] / gains.sum()), 4)) for i in top
    ]
    print(json.dumps(res, indent=1), flush=True)
    d = f"{RUNS}/{args.out}"
    os.makedirs(d, exist_ok=True)
    np.save(f"{d}/val_scores.npy", oof[best_c])
    full = lgb.train(
        params,
        lgb.Dataset(Xv, y, group=va.n_cand, feature_name=names),
        num_boost_round=best_c,
    )
    np.save(f"{d}/test_scores.npy", full.predict(Xt))
    json.dump(
        {**res, "best_rounds": best_c, "runs": runs, "params": params},
        open(f"{d}/result.json", "w"),
        indent=1,
    )
    print("DONE best_rounds", best_c, flush=True)


if __name__ == "__main__":
    main()
