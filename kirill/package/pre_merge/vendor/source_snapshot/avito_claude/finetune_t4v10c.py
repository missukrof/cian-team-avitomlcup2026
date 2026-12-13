"""Copy with env switches: AV_FT_CLEAN=1 turns off history masking (mlm/nce) while fine-tuning; AV_FT_SSL=w keeps masking and adds
w * the model's InfoNCE loss (v10 only); AV_FT_COLDW=a weighs positives unseen among train candidates (1 + a). v10 models (seed103_ssl): same as finetune_t4.py, imports train_nn_v10. T4 copy of finetune4.py: fp16 autocast with a grad scaler (T4 has no bf16). Gentle recency fine-tuning: val feeds (no position bias) mixed with the last days of train (with position bias).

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

from train_nn_v10 import (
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


FT_CLEAN = os.environ.get("AV_FT_CLEAN", "0") == "1"
FT_SSL = float(os.environ.get("AV_FT_SSL", "0"))
FT_COLDW = float(
    os.environ.get("AV_FT_COLDW", "0")
)  # extra weight of positives unseen among train candidates


def batches(sp, feeds, batch, rng):
    order = rng.permutation(feeds)
    return [(sp, order[s : s + batch]) for s in range(0, len(order), batch)]


def tune(model, va, va_feeds, tr, tr_feeds, args, seed):
    m = copy.deepcopy(model)
    m.train()
    if FT_CLEAN:
        m.mlm = 0.0
        if hasattr(m, "nce"):
            m.nce = 0.0
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler(init_scale=2.0**12)
    rng = np.random.default_rng(seed)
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
            with torch.autocast("cuda", dtype=torch.float16):
                out = m(bt)
            if sp is tr:
                out = out + m.bias(bt["c_pos"])
            if FT_COLDW > 0 and "c_st" in bt:
                yy = bt["c_y"] * (1 + FT_COLDW * (bt["c_st"][..., 0] == 0).float())
                lg = torch.log_softmax(out.float().masked_fill(~bt["c_mask"], -1e4), 1)
                npos = bt["c_y"].sum(1)
                wf = (npos > 0).float()
                loss = (
                    (-(yy * lg).sum(1) / npos.clamp(min=1.0)) * wf
                ).sum() / wf.sum().clamp(min=1.0)
            else:
                loss = listwise_loss(out, bt["c_y"], bt["c_mask"])
            if FT_SSL > 0 and getattr(m, "last_nce", None) is not None:
                loss = loss + FT_SSL * m.last_nce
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
