"""Copy of finetune5.py with --loss listwise|lambda|mix (LambdaRank pairs weighted by |delta NDCG|, IDCG@30).
Variant of finetune4.py with switches for hypotheses (--params, --bce, --frac, --no-dropout). Gentle recency fine-tuning: val feeds (no position bias) mixed with the last days of train (with position bias).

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
import torch.nn.functional as F

from train_nn_v9 import (
    PACK,
    RUNS,
    Split,
    build_model,
    evaluate,
    listwise_loss,
    make_batch,
    masked_bce,
    predict,
    to_dev,
    write_submission,
)


def lambda_loss(logits, y, mask):
    """Pairwise logistic loss over (positive, negative) pairs of a feed weighted by the NDCG change of swapping them."""
    s = logits.float().masked_fill(~mask, -1e4)
    B, N = s.shape
    order = torch.argsort(s.detach(), 1, descending=True)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(1, N + 1, device=s.device).expand(B, N))
    disc = 1.0 / torch.log2(1.0 + rank.float())
    npos = y.sum(1)
    top = torch.minimum(npos, torch.full_like(npos, 30.0))
    ideal = 1.0 / torch.log2(torch.arange(2, 32, device=s.device).float())
    idcg = (
        (ideal[None, :] * (torch.arange(30, device=s.device)[None, :] < top[:, None]))
        .sum(1)
        .clamp(min=1e-6)
    )
    pair = (y[:, :, None] > y[:, None, :]) & mask[:, :, None] & mask[:, None, :]
    w = (disc[:, :, None] - disc[:, None, :]).abs() / idcg[:, None, None]
    l = F.softplus(-(s[:, :, None] - s[:, None, :])) * w * pair
    has = (npos > 0).float()
    return l.sum((1, 2)).sum() / has.sum().clamp(min=1.0)


def batches(sp, feeds, batch, rng):
    order = rng.permutation(feeds)
    return [(sp, order[s : s + batch]) for s in range(0, len(order), batch)]


def tune(model, va, va_feeds, tr, tr_feeds, args, seed):
    m = copy.deepcopy(model)
    m.train()
    if args.no_dropout:
        m.eval()
    if args.params == "all":
        params = list(m.parameters())
    else:
        keep = ("head.", "out_norm.") + (
            (f"layers.{len(m.layers) - 1}.", f"layers.{len(m.layers) - 2}.")
            if args.params == "top2"
            else ()
        )
        params = [p for n, p in m.named_parameters() if n.startswith(keep)]
        for n, p in m.named_parameters():
            p.requires_grad_(n.startswith(keep))
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    if args.frac < 1:
        va_feeds = np.sort(
            rng.choice(va_feeds, int(len(va_feeds) * args.frac), replace=False)
        )
    for ep in range(args.epochs):
        plan = batches(va, va_feeds, args.batch, rng)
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
            if args.loss == "listwise":
                loss = listwise_loss(out, bt["c_y"], bt["c_mask"])
            elif args.loss == "lambda":
                loss = args.lam * lambda_loss(out, bt["c_y"], bt["c_mask"])
            else:
                loss = listwise_loss(
                    out, bt["c_y"], bt["c_mask"]
                ) + args.lam * lambda_loss(out, bt["c_y"], bt["c_mask"])
            if args.bce:
                loss = loss + args.bce * masked_bce(
                    out.float(), bt["c_y"], bt["c_mask"]
                )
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
    ap.add_argument("--params", default="all", choices=["all", "top2", "head"])
    ap.add_argument("--bce", type=float, default=0.0)
    ap.add_argument(
        "--frac",
        type=float,
        default=1.0,
        help="fraction of the fit feeds (learning curve)",
    )
    ap.add_argument("--no-dropout", action="store_true")
    ap.add_argument("--loss", default="listwise", choices=["listwise", "lambda", "mix"])
    ap.add_argument("--lam", type=float, default=1.0)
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
