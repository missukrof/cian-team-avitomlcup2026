"""Blend run scores by within-feed rank, apply the later-feed correction, evaluate on val, write a test submission.

python blend.py --runs v2_d256_b3_h2:1,v3_stats:1 [--no-future] [--out NAME]
Later-feed correction: for a feed of user u, candidates found in the history of any later feed of u in the same split
go to the top; candidates shown again as candidates in a later feed of u go down.
"""

import argparse
import json
import os

import numpy as np

from train_nn import CODEX_TUNE, Split, ndcg_feed

RUNS = os.path.expanduser("~/avito_claude/runs")
SUB = os.path.expanduser("~/avito_claude/submissions")
DATA = "work/avito_jupyter_bundle/work/data/competition"


MODE = "rank"


def feed_rank(sp, s):
    """Within-feed transform: rank in [0, 1] plus a tiny z-score term so that averaged ranks never tie
    (ties are scored with negatives first); MODE == "z" returns the z-score itself."""
    out = np.empty_like(s, dtype=np.float64)
    for i in range(len(sp)):
        a, b = sp.c_off[i], sp.c_off[i + 1]
        x = s[a:b].astype(np.float64)
        z = (x - x.mean()) / (x.std() + 1e-9)
        if MODE == "z":
            out[a:b] = z
        else:
            out[a:b] = x.argsort(kind="stable").argsort() / max(b - a - 1, 1) + 1e-7 * z
    return out


def int_ranks(sp, s):
    """Within-feed integer ranks of the final float64 scores, ties kept as ties: exact in float32, unlike scores near 10
    where float32 steps are ~1e-6 and the 1e-7 tie-break term of feed_rank is lost."""
    out = np.empty(len(s), np.float64)
    for i in range(len(sp)):
        a, b = sp.c_off[i], sp.c_off[i + 1]
        x = s[a:b]
        out[a:b] = np.searchsorted(np.sort(x), x, side="left")
    return out


def future_flags(sp):
    """Per candidate: (in history of a later feed of the same user, candidate again in a later feed of the same user)."""
    users = np.asarray(sp.a["user_id"])
    ts = np.asarray(sp.a["timestamp"])
    c_item = np.asarray(sp.a["c_item"])
    h_item = np.asarray(sp.a["h_item"])
    in_hist = np.zeros(len(c_item), bool)
    in_cand = np.zeros(len(c_item), bool)
    order = np.argsort(users, kind="stable")
    u_sorted = users[order]
    starts = np.flatnonzero(np.r_[True, u_sorted[1:] != u_sorted[:-1]])
    ends = np.r_[starts[1:], len(order)]
    n_feeds = 0
    for a, b in zip(starts, ends):
        if b - a < 2 or u_sorted[a] == 0:
            continue
        fs = order[a:b]
        for f in fs:
            later = fs[ts[fs] > ts[f]]
            if not len(later):
                continue
            n_feeds += 1
            hset = set()
            cset = set()
            for g in later:
                hset.update(h_item[sp.h_off[g] : sp.h_off[g + 1]].tolist())
                cset.update(c_item[sp.c_off[g] : sp.c_off[g + 1]].tolist())
            cs = slice(sp.c_off[f], sp.c_off[f + 1])
            items = c_item[cs]
            in_hist[cs] = np.fromiter((x in hset for x in items), bool, len(items))
            in_cand[cs] = np.fromiter((x in cset for x in items), bool, len(items))
    return in_hist, in_cand, n_feeds


def evaluate(sp, scores):
    y = np.asarray(sp.a["c_y"]).astype(np.float64)
    ts = np.asarray(sp.a["timestamp"])
    nd = np.array(
        [
            ndcg_feed(
                scores[sp.c_off[i] : sp.c_off[i + 1]], y[sp.c_off[i] : sp.c_off[i + 1]]
            )
            for i in range(len(sp))
        ]
    )
    tune = (ts >= CODEX_TUNE[0]) & (ts < CODEX_TUNE[1])
    half = ts < np.median(ts)
    return {
        "val_all": round(float(nd.mean()), 6),
        "val_codex_tune": round(float(nd[tune].mean()), 6),
        "val_early": round(float(nd[half].mean()), 6),
        "val_late": round(float(nd[~half].mean()), 6),
    }, nd


def extra_scores(sp, path):
    """Scores of an external test submission aligned with packed test order."""
    import pyarrow.parquet as pq

    t = pq.read_table(path)
    k_ext = t["feed_id"].to_numpy().astype(np.int64) << 32 | t[
        "item_id"
    ].to_numpy().astype(np.int64)
    fid = np.repeat(np.asarray(sp.a["feed_id"]), sp.n_cand).astype(np.int64)
    k_own = fid << 32 | np.asarray(sp.a["c_item"]).astype(np.int64)
    o = np.argsort(k_ext)
    idx = np.searchsorted(k_ext[o], k_own)
    assert np.array_equal(k_ext[o][idx], k_own)
    return t["score"].to_numpy().astype(np.float64)[o][idx]


def combine(sp, split, runs, future, extras=()):
    tot = None
    wsum = 0.0
    for name, w in runs:
        s = np.load(f"{RUNS}/{name}/{split}_scores.npy").astype(np.float64)
        r = feed_rank(sp, s) * w
        tot = r if tot is None else tot + r
        wsum += w
    if split == "test":
        for path, w in extras:
            tot = tot + feed_rank(sp, extra_scores(sp, path)) * w
            wsum += w
    tot = tot / wsum
    info = {}
    if future:
        fh, fc, nf = future_flags(sp)
        tot = tot + 10.0 * fh - 0.5 * fc
        info = {
            "future_feeds": nf,
            "future_hist_cands": int(fh.sum()),
            "future_cand_repeats": int(fc.sum()),
        }
    return tot, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--no-future", action="store_true")
    ap.add_argument("--out", default="")
    ap.add_argument(
        "--extra", default="", help="test-only parquet:weight, comma separated"
    )
    ap.add_argument("--mode", default="rank", choices=["rank", "z"])
    args = ap.parse_args()
    global MODE
    MODE = args.mode
    runs = [
        (x.split(":")[0], float(x.split(":")[1]) if ":" in x else 1.0)
        for x in args.runs.split(",")
    ]
    va, te = Split("val"), Split("test")
    res = {}
    for fut in [False] if args.no_future else [False, True]:
        vs, info = combine(va, "val", runs, fut)
        m, _ = evaluate(va, vs)
        m32, _ = evaluate(va, vs.astype(np.float32).astype(np.float64))
        mr, _ = evaluate(va, int_ranks(va, vs).astype(np.float32).astype(np.float64))
        res[f"future={fut}"] = {
            **m,
            "val_all_float32": m32["val_all"],
            "val_all_int_ranks": mr["val_all"],
            **info,
        }
    print(json.dumps(res, indent=1), flush=True)
    if args.out:
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.parquet as pq

        extras = [
            (x.rsplit(":", 1)[0], float(x.rsplit(":", 1)[1]))
            for x in args.extra.split(",")
            if x
        ]
        ts_, info = combine(te, "test", runs, not args.no_future, extras)
        ts_ = int_ranks(te, ts_)
        fid = np.repeat(np.asarray(te.a["feed_id"]), te.n_cand)
        t = pa.table(
            {
                "feed_id": pa.array(fid, pa.int32()),
                "item_id": pa.array(np.asarray(te.a["c_item"]), pa.int32()),
                "score": pa.array(ts_.astype(np.float32), pa.float32()),
            }
        )
        sample = pq.read_table(
            f"{DATA}/sample_submission.parquet", columns=["feed_id", "item_id"]
        )
        k1 = np.sort(
            np.asarray(fid, np.int64) << 32 | np.asarray(te.a["c_item"], np.int64)
        )
        k2 = np.sort(
            sample["feed_id"].to_numpy().astype(np.int64) << 32
            | sample["item_id"].to_numpy().astype(np.int64)
        )
        assert len(k1) == len(k2) and np.array_equal(k1, k2), (
            "keys differ from sample_submission"
        )
        assert len(np.unique(k1)) == len(k1) and np.isfinite(ts_).all()
        os.makedirs(SUB, exist_ok=True)
        path = f"{SUB}/{args.out}.parquet"
        assert not os.path.exists(path)
        pq.write_table(t, path, compression="zstd")
        json.dump(
            {
                "runs": runs,
                "extra": args.extra,
                "future": not args.no_future,
                "val": res,
                "test_info": info,
                "rows": len(k1),
            },
            open(f"{SUB}/{args.out}.json", "w"),
            indent=1,
        )
        print("WROTE", path, json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
