"""Share of V11 in the final rank blend, measured on the val feeds where Codex saved V11 predictions (3 folds, ~45% of val).

python v11_weight.py --runs a:1,b:1 [--dir ext/v11_val]
For each share v of V11: NDCG of (1-v) * nets + v * V11 + later-feed correction on those feeds, per fold; also nets alone.
"""

import argparse
import glob
import json

import numpy as np
import pyarrow.parquet as pq

from blend import RUNS, feed_rank, future_flags
from train_nn import Split, ndcg_feed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--dir", default="ext/v11_val")
    args = ap.parse_args()
    va = Split("val")
    fid = np.asarray(va.a["feed_id"]).astype(np.int64)
    k_own = np.repeat(fid, va.n_cand) << 32 | np.asarray(va.a["c_item"]).astype(
        np.int64
    )
    runs = [
        (r.rsplit(":", 1)[0], float(r.rsplit(":", 1)[1])) for r in args.runs.split(",")
    ]
    nets = sum(
        feed_rank(va, np.load(f"{RUNS}/{n}/val_scores.npy").astype(np.float64)) * w
        for n, w in runs
    ) / sum(w for _, w in runs)
    fh, fc, _ = future_flags(va)
    corr = 10.0 * fh - 0.5 * fc
    y = np.asarray(va.a["c_y"]).astype(np.float64)
    res = {}
    allf = {}
    for path in sorted(glob.glob(f"{args.dir}/*.parquet")):
        t = pq.read_table(path)
        k = t["feed_id"].to_numpy().astype(np.int64) << 32 | t[
            "item_id"
        ].to_numpy().astype(np.int64)
        o = np.argsort(k)
        v11 = np.full(len(k_own), np.nan)
        idx = np.searchsorted(k[o], k_own)
        idx = np.minimum(idx, len(k) - 1)
        hit = k[o][idx] == k_own
        v11[hit] = t["score"].to_numpy().astype(np.float64)[o][idx[hit]]
        feeds = [i for i in range(len(va)) if hit[va.c_off[i] : va.c_off[i + 1]].all()]
        sub = np.zeros(len(k_own), bool)
        for i in feeds:
            sub[va.c_off[i] : va.c_off[i + 1]] = True
        vr = np.zeros(len(k_own))
        for i in feeds:
            a, b = va.c_off[i], va.c_off[i + 1]
            x = v11[a:b]
            vr[a:b] = (np.argsort(np.argsort(x)) / max(b - a - 1, 1)) + 1e-6 * (
                x - x.mean()
            ) / (x.std() + 1e-9)
        fold = path.split("/")[-1].replace(".parquet", "")
        res[fold] = {"feeds": len(feeds)}
        for v in [0.0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4]:
            s = (1 - v) * nets + v * vr + corr
            nd = np.array(
                [
                    ndcg_feed(
                        s[va.c_off[i] : va.c_off[i + 1]],
                        y[va.c_off[i] : va.c_off[i + 1]],
                    )
                    for i in feeds
                ]
            )
            res[fold][v] = round(float(nd.mean()), 5)
            allf.setdefault(v, []).append(nd)
        s = vr + corr
        res[fold]["v11_alone"] = round(
            float(
                np.mean(
                    [
                        ndcg_feed(
                            s[va.c_off[i] : va.c_off[i + 1]],
                            y[va.c_off[i] : va.c_off[i + 1]],
                        )
                        for i in feeds
                    ]
                )
            ),
            5,
        )
        print(fold, json.dumps(res[fold]), flush=True)
    base = np.concatenate(allf[0.0])
    for v in allf:
        d = np.concatenate(allf[v]) - base
        print(
            "all folds",
            v,
            round(float(np.concatenate(allf[v]).mean()), 5),
            "d",
            round(float(d.mean()), 5),
            "se",
            round(float(d.std() / np.sqrt(len(d))), 5),
            flush=True,
        )


if __name__ == "__main__":
    main()
