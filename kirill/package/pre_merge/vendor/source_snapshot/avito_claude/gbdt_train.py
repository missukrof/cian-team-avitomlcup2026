"""LightGBM lambdarank on gbdt_feats.py features, trained on recent train days with position debiasing (Dataset position=),
early stopping on the early half of val, report on the late half and all of val with the competition NDCG; blend with nets.

python gbdt_train.py --train train3 --run gbdt_v1 --nets a/snapshots/c1,b/snapshots/c2
Writes runs/<run>/{val_scores,test_scores}.npy, result.json, importance.json.
"""

import argparse
import json
import os

import lightgbm as lgb
import numpy as np

from blend import RUNS, evaluate, feed_rank, future_flags
from train_nn import Split

G = "work/tmp/avito_claude/gbdt"


def load(name):
    d = f"{G}/{name}"
    return {k: np.load(f"{d}/{k}.npy") for k in ["X", "y", "group", "pos"]}, json.load(
        open(f"{d}/names.json")
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="train3")
    ap.add_argument("--run", required=True)
    ap.add_argument("--nets", required=True)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--leaves", type=int, default=255)
    ap.add_argument("--rounds", type=int, default=3000)
    ap.add_argument("--no-position", action="store_true")
    ap.add_argument("--threads", type=int, default=10)
    args = ap.parse_args()
    tr, names = load(args.train)
    va_d, _ = load("val")
    te_d, _ = load("test")
    va = Split("val")
    vts = np.asarray(va.a["timestamp"])
    early_f = vts < np.median(vts)
    early_r = np.repeat(early_f, va_d["group"])
    cat = [names.index("cat")]
    kw = (
        {}
        if args.no_position
        else {"position": np.minimum(tr["pos"], 99).astype(np.int32)}
    )
    dtr = lgb.Dataset(
        tr["X"],
        tr["y"],
        group=tr["group"],
        feature_name=names,
        categorical_feature=cat,
        free_raw_data=False,
        **kw,
    )
    g_e = va_d["group"][early_f]
    dve = lgb.Dataset(va_d["X"][early_r], va_d["y"][early_r], group=g_e, reference=dtr)
    params = dict(
        objective="lambdarank",
        metric="ndcg",
        eval_at=[30],
        learning_rate=args.lr,
        num_leaves=args.leaves,
        min_data_in_leaf=200,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=1,
        lambda_l2=10.0,
        lambdarank_truncation_level=40,
        num_threads=args.threads,
        verbose=-1,
        max_cat_to_onehot=8,
        cat_smooth=50,
    )
    bst = lgb.train(
        params,
        dtr,
        args.rounds,
        valid_sets=[dve],
        valid_names=["val_early"],
        callbacks=[lgb.early_stopping(150), lgb.log_evaluation(100)],
    )
    sv = bst.predict(va_d["X"], num_iteration=bst.best_iteration)
    st = bst.predict(te_d["X"], num_iteration=bst.best_iteration)
    run = f"{RUNS}/{args.run}"
    os.makedirs(run, exist_ok=True)
    np.save(f"{run}/val_scores.npy", sv)
    np.save(f"{run}/test_scores.npy", st)
    imp = dict(
        sorted(zip(names, bst.feature_importance("gain").tolist()), key=lambda t: -t[1])
    )
    json.dump(imp, open(f"{run}/importance.json", "w"), indent=1)

    fh, fc, _ = future_flags(va)
    corr = 10.0 * fh - 0.5 * fc
    g = feed_rank(va, sv)
    nets = args.nets.split(",")
    ens = sum(
        feed_rank(va, np.load(f"{RUNS}/{n}/val_scores.npy").astype(np.float64))
        for n in nets
    ) / len(nets)
    m_g, _ = evaluate(va, g + corr)
    m_e, nd_e = evaluate(va, ens + corr)
    res = {
        "best_iter": bst.best_iteration,
        "gbdt": m_g,
        "ens": m_e,
        "corr_with_ens": float(np.corrcoef(g, ens)[0, 1]),
        "args": vars(args),
        "top_features": list(imp)[:25],
        "blend": {},
    }
    for w in [0.1, 0.2, 0.3, 0.4, 0.5]:
        m, nd = evaluate(va, (1 - w) * ens + w * g + corr)
        d = nd - nd_e
        res["blend"][w] = {
            "val": m["val_all"],
            "late": m["val_late"],
            "d": round(float(d.mean()), 5),
            "d_late": round(float(d[~early_f].mean()), 5),
            "se": round(float(d.std() / np.sqrt(len(d))), 5),
        }
    print(json.dumps(res, indent=1), flush=True)
    json.dump(res, open(f"{run}/result.json", "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
