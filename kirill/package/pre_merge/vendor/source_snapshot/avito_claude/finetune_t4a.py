"""finetune_t4.py + augmentation of val feeds and an lr schedule, for multi-epoch tuning.

--aug-cand K: each val feed keeps a random share U(K, 1) of its candidates (dropped ones become padding); 0 = off.
--aug-hist P: with probability P a val feed keeps only its newest U(16, H) history events; 0 = off.
--sched cos: cosine decay of lr to 0 over all tuning steps; const = as finetune_t4.py.

T4 copy of finetune4.py: fp16 autocast with a grad scaler (T4 has no bf16). Gentle recency fine-tuning: val feeds (no position bias) mixed with the last days of train (with position bias).

python finetune4.py --src night_dcn_mlm/snapshots/c3 --run night_c3_ftval --lr 1e-5 --epochs 1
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


def augment(b, args, rng):
    """In place: dropped candidates and cut history events are turned into padding exactly as make_batch pads."""
    if args.aug_cand > 0:
        cm = b["c_mask"]
        keep = rng.uniform(args.aug_cand, 1.0, size=(cm.shape[0], 1))
        nm = cm & (rng.random(cm.shape) < keep)
        few = nm.sum(1) < 2
        nm[few] = cm[few]
        drop = cm & ~nm
        b["c_mask"] = nm
        b["c_emb"][drop] = 0
        b["c_miss"][drop] = True
        for k in ("c_cat", "c_pos", "c_y", "c_f", "c_st", "c_vs"):
            if k in b:
                b[k][drop] = 0
    if args.aug_hist > 0:
        hm = b["h_mask"]
        n = hm.sum(1)
        for i in np.flatnonzero((rng.random(len(n)) < args.aug_hist) & (n > 16)):
            L = int(rng.integers(16, n[i] + 1))
            hm[i, L:] = False
            b["h_emb"][i, L:] = 0
            b["h_miss"][i, L:] = True
            for k in ("h_cat", "h_et", "h_src"):
                b[k][i, L:] = 0


def tune(model, va, va_feeds, tr, tr_feeds, args, seed):
    m = copy.deepcopy(model)
    m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler(init_scale=2.0**12)
    rng = np.random.default_rng(seed)
    nb_ep = len(batches(va, va_feeds, args.batch, rng)) + (
        len(batches(tr, tr_feeds, args.batch, rng))
        if tr is not None and len(tr_feeds)
        else 0
    )
    rng = np.random.default_rng(seed)
    total, step = max(1, nb_ep * args.epochs), 0
    for ep in range(args.epochs):
        plan = batches(va, va_feeds, args.batch, rng)
        if tr is not None and len(tr_feeds):
            plan += batches(tr, tr_feeds, args.batch, rng)
        plan = [plan[i] for i in rng.permutation(len(plan))]
        for sp, idx in plan:
            for g in opt.param_groups:
                g["lr"] = args.lr * (
                    0.5 * (1 + np.cos(np.pi * step / total))
                    if args.sched == "cos"
                    else 1.0
                )
            step += 1
            nb = make_batch(sp, idx, 384 if sp is tr else 0, rng)
            if sp is va:
                augment(nb, args, rng)
            bt = to_dev({k: torch.from_numpy(v) for k, v in nb.items()}, "cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                out = m(bt)
            if sp is tr:
                out = out + m.bias(bt["c_pos"])
            loss = listwise_loss(out, bt["c_y"], bt["c_mask"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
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
    ap.add_argument("--aug-cand", type=float, default=0.0)
    ap.add_argument("--aug-hist", type=float, default=0.0)
    ap.add_argument("--sched", default="const", choices=["const", "cos"])
    ap.add_argument("--train-days", type=float, default=0.0)
    ap.add_argument("--train-feeds", type=int, default=30000)
    ap.add_argument(
        "--train-stats",
        default="c_stats.npy",
        help="item-stats file for train rows, e.g. c_stats_lag.npy",
    )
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
    base = predict(model, va, "cuda")
    oof = base.copy()
    for fit_f, score_f, seed in (
        (early, late, 1 + 10 * args.seed),
        (late, early, 2 + 10 * args.seed),
    ):
        m = tune(model, va, fit_f, tr, tr_feeds, args, seed)
        s = predict(m, va, "cuda")
        for f in score_f:
            oof[va.c_off[f] : va.c_off[f + 1]] = s[va.c_off[f] : va.c_off[f + 1]]
        del m
    res = {
        "base": evaluate(va, base)[0],
        "finetuned_oof": evaluate(va, oof)[0],
        "args": vars(args),
        "train_feeds": int(len(tr_feeds)),
    }
    print(json.dumps(res), flush=True)
    json.dump(res, open(f"{run}/result.json", "w"), indent=1)
    np.save(f"{run}/val_scores.npy", oof)
    m = tune(model, va, np.arange(len(va)), tr, tr_feeds, args, 3 + 10 * args.seed)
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
