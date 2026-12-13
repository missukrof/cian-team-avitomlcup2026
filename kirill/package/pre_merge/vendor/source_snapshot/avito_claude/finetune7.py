"""finetune4 with item statistics of val swapped: --fit-val-stats (one pass over val per file, e.g. c_stats.npy,c_stats_aged4.npy)
and --eval-val-stats (OOF scored with each file, result per file; val_scores.npy uses the first). Test is scored with its own stats.

python finetune7.py --src main_t4c4/snapshots/c1 --run ft7_x --lr 3e-5 --fit-val-stats c_stats_aged4.npy --eval-val-stats c_stats.npy,c_stats_aged4.npy
Cross-fit on two time halves of val (fit on one half + recent train, score the other); val_scores.npy are out-of-fold.
Then the same recipe on all of val scores test.
"""

import argparse
import copy
import json
import os

import numpy as np
import torch

from train_nn_v9 import (
    PACK,
    RUNS,
    Split,
    build_model,
    evaluate,
    listwise_loss,
    make_batch,
    predict,
    to_dev,
    write_submission,
)


def batches(sp, feeds, batch, rng):
    order = rng.permutation(feeds)
    return [(sp, order[s : s + batch]) for s in range(0, len(order), batch)]


def tune(model, vas, va_feeds, tr, tr_feeds, args, seed):
    m = copy.deepcopy(model)
    m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    for ep in range(args.epochs):
        plan = [b for va in vas for b in batches(va, va_feeds, args.batch, rng)]
        if tr is not None and len(tr_feeds):
            plan += batches(tr, tr_feeds, args.batch, rng)
        plan = [plan[i] for i in rng.permutation(len(plan))]
        for sp, idx in plan:
            bt = to_dev(
                {
                    k: torch.from_numpy(v)
                    for k, v in make_batch(sp, idx, 384 if sp is tr else 0, rng).items()
                },
                "cuda",
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = m(bt)
            if sp is tr:
                out = out + m.bias(bt["c_pos"])
            loss = listwise_loss(out, bt["c_y"], bt["c_mask"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
    m.eval()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument(
        "--seed",
        type=int,
        default=0,
        help="offset of the tuning seeds (order of feeds)",
    )
    ap.add_argument("--train-days", type=float, default=0.0)
    ap.add_argument("--train-feeds", type=int, default=30000)
    ap.add_argument(
        "--train-stats",
        default="c_stats.npy",
        help="item-stats file for train rows, e.g. c_stats_lag.npy",
    )
    ap.add_argument("--fit-val-stats", default="c_stats.npy")
    ap.add_argument("--eval-val-stats", default="c_stats.npy")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    ck = torch.load(
        f"{RUNS}/{args.src}/model.pt", map_location="cuda", weights_only=False
    )
    a = ck["args"]
    model = build_model(a).cuda()
    model.load_state_dict(ck["state_dict"])
    model.eval()
    stats = a.get("stats", False)
    va, te = Split("val", stats), Split("test", stats)
    vstat = lambda f: np.load(f"{PACK}/val/{f}", mmap_mode="r")
    vas = []
    for f in args.fit_val_stats.split(","):
        sp = Split("val", stats)
        sp.st = vstat(f)
        vas.append(sp)
    evs = args.eval_val_stats.split(",")
    tr, tr_feeds = None, np.zeros(0, np.int64)
    if args.train_days > 0:
        tr = Split("train", stats)
        if stats and args.train_stats != "c_stats.npy":
            tr.st = np.load(f"{PACK}/train/{args.train_stats}", mmap_mode="r")
        ts = np.asarray(tr.a["timestamp"])
        recent = np.flatnonzero(ts >= ts.max() - args.train_days * 86400)
        rng = np.random.default_rng(0)
        tr_feeds = rng.choice(recent, min(args.train_feeds, len(recent)), replace=False)
    run = f"{RUNS}/{args.run}"
    os.makedirs(run, exist_ok=False)
    vts = np.asarray(va.a["timestamp"])
    early, late = (
        np.flatnonzero(vts < np.median(vts)),
        np.flatnonzero(vts >= np.median(vts)),
    )
    base, oof = {}, {}
    for f in evs:
        va.st = vstat(f)
        base[f] = predict(model, va, "cuda")
        oof[f] = base[f].copy()
    for fit_f, score_f, seed in (
        (early, late, 1 + 10 * args.seed),
        (late, early, 2 + 10 * args.seed),
    ):
        m = tune(model, vas, fit_f, tr, tr_feeds, args, seed)
        for f in evs:
            va.st = vstat(f)
            s = predict(m, va, "cuda")
            for i in score_f:
                oof[f][va.c_off[i] : va.c_off[i + 1]] = s[va.c_off[i] : va.c_off[i + 1]]
        del m
    res = {
        "base": {f: evaluate(va, base[f])[0]["val_all"] for f in evs},
        "finetuned_oof": {f: evaluate(va, oof[f])[0]["val_all"] for f in evs},
        "args": vars(args),
        "train_feeds": int(len(tr_feeds)),
    }
    print(json.dumps(res), flush=True)
    json.dump(res, open(f"{run}/result.json", "w"), indent=1)
    np.save(f"{run}/val_scores.npy", oof[evs[0]])
    for f in evs[1:]:
        np.save(f"{run}/val_scores_{f[:-4]}.npy", oof[f])
    m = tune(model, vas, np.arange(len(va)), tr, tr_feeds, args, 3 + 10 * args.seed)
    torch.save(
        {"state_dict": m.state_dict(), "args": a, "finetune": vars(args)},
        f"{run}/model.pt",
    )
    tsc = predict(m, te, "cuda")
    np.save(f"{run}/test_scores.npy", tsc)
    write_submission(te, tsc, f"{run}/test_submission.parquet")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
