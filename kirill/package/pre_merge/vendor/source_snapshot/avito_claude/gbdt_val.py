"""LightGBM lambdarank trained on val itself (randomly shuffled shows, like test) on gbdt_feats.py features, no nets as inputs.
Val scores are out-of-fold over time halves (fit on one half, predict the other) for each number of rounds; test scores come from
a model fitted on all of val with the rounds that are best out of fold. Then the blend with the best nets is evaluated.

python gbdt_val.py --run gbdtval_v1 --nets ftval_lagc2_s0:1,ftval_lagc2_s1:1,ftval_t4c4_s0:1,ftval_t4c4_s1:1,seed102_lag/snapshots/c3:2
Writes runs/<run>/{val_scores,test_scores}.npy, result.json.
"""

import argparse
import json
import os

import lightgbm as lgb
import numpy as np

from blend import RUNS, combine, evaluate, feed_rank
from train_nn import Split

G = "work/tmp/avito_claude/gbdt"


def load(name):
    d = f"{G}/{name}"
    return {k: np.load(f"{d}/{k}.npy") for k in ["X", "y", "group"]}, json.load(
        open(f"{d}/names.json")
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--nets", required=True)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--leaves", type=int, default=63)
    ap.add_argument("--rounds", default="150,300,600,1000")
    ap.add_argument("--threads", type=int, default=10)
    args = ap.parse_args()
    va_d, names = load("val")
    te_d, _ = load("test")
    va, te = Split("val"), Split("test")
    assert np.array_equal(va_d["group"], va.n_cand) and np.array_equal(
        te_d["group"], te.n_cand
    )
    cat = [names.index("cat")]
    ts = np.asarray(va.a["timestamp"])
    early = ts < np.median(ts)
    rows_e = np.repeat(early, va.n_cand)
    rounds = [int(x) for x in args.rounds.split(",")]
    params = dict(
        objective="lambdarank",
        metric="ndcg",
        eval_at=[30],
        learning_rate=args.lr,
        num_leaves=args.leaves,
        min_data_in_leaf=200,
        feature_fraction=0.7,
        bagging_fraction=0.8,
        bagging_freq=1,
        lambda_l2=10.0,
        lambdarank_truncation_level=300,
        max_cat_to_onehot=8,
        cat_smooth=50,
        num_threads=args.threads,
        verbose=-1,
        seed=0,
    )
    oof = {r: np.zeros(len(va_d["y"])) for r in rounds}
    for fit_e in (True, False):
        fr = rows_e if fit_e else ~rows_e
        g = va.n_cand[early if fit_e else ~early]
        bst = lgb.train(
            params,
            lgb.Dataset(
                va_d["X"][fr],
                va_d["y"][fr],
                group=g,
                feature_name=names,
                categorical_feature=cat,
            ),
            max(rounds),
        )
        for r in rounds:
            oof[r][~fr] = bst.predict(va_d["X"][~fr], num_iteration=r)
    res = {r: evaluate(va, oof[r])[0]["val_all"] for r in rounds}
    best_r = max(res, key=res.get)
    print(json.dumps({"oof_val_all_by_rounds": res, "best_rounds": best_r}), flush=True)
    bst = lgb.train(
        params,
        lgb.Dataset(
            va_d["X"],
            va_d["y"],
            group=va.n_cand,
            feature_name=names,
            categorical_feature=cat,
        ),
        best_r,
    )
    run = f"{RUNS}/{args.run}"
    os.makedirs(run, exist_ok=True)
    np.save(f"{run}/val_scores.npy", oof[best_r].astype(np.float32))
    np.save(f"{run}/test_scores.npy", bst.predict(te_d["X"]).astype(np.float32))
    nets = [
        (x.split(":")[0], float(x.split(":")[1]) if ":" in x else 1.0)
        for x in args.nets.split(",")
    ]
    wn = sum(w for _, w in nets)
    out = {"oof_val_all_by_rounds": res, "best_rounds": best_r}
    for share in (0.0, 0.1, 0.2, 0.3):
        runs = nets + ([(args.run, wn * share / (1 - share))] if share else [])
        s, _ = combine(va, "val", runs, True)
        out[f"blend_share_{share}"] = evaluate(va, s)[0]
        print(
            json.dumps({f"blend_share_{share}": out[f"blend_share_{share}"]}),
            flush=True,
        )
    json.dump(out, open(f"{run}/result.json", "w"), indent=1)


if __name__ == "__main__":
    main()
