"""09.11 (research_improve): copy of finetune_t4v10.py with --frac F: in the cross-fit over the two time halves of val the model is tuned
on a random fraction F of the fitting half (seeded), the other half is scored in full -> OOF val_scores.npy and result.json as usual.
No tuning on all of val and no test scoring (--no-test default here). Purpose: does OOF grow with the amount of tuning data differently
for d384 and d640 snapshots (val OOF uses 50% of val, test scores use 100%)?

python research_improve/ft_frac.py --src seed142_d640L10_preM60L64/snapshots/c2 --run ftfrac_m42c2_f025_s0 --frac 0.25 --seed 0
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
)


def batches(sp, feeds, batch, rng):
    order = rng.permutation(feeds)
    return [(sp, order[s : s + batch]) for s in range(0, len(order), batch)]


def tune(model, va, va_feeds, args, seed):
    m = copy.deepcopy(model)
    m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler(init_scale=2.0**12)
    rng = np.random.default_rng(seed)
    for ep in range(args.epochs):
        plan = batches(va, va_feeds, args.batch, rng)
        plan = [plan[i] for i in rng.permutation(len(plan))]
        for sp, idx in plan:
            bt = to_dev(
                {
                    k: torch.from_numpy(v)
                    for k, v in make_batch(sp, idx, 0, rng).items()
                },
                "cuda",
            )
            with torch.autocast("cuda", dtype=torch.float16):
                out = m(bt)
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
        help="offset of the tuning seeds (order of feeds and the subsample)",
    )
    ap.add_argument(
        "--frac",
        type=float,
        default=1.0,
        help="fraction of the fitting half used for tuning",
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
    va = Split("val", stats)
    run = f"{RUNS}/{args.run}"
    os.makedirs(run, exist_ok=False)
    vts = np.asarray(va.a["timestamp"])
    early, late = (
        np.flatnonzero(vts < np.median(vts)),
        np.flatnonzero(vts >= np.median(vts)),
    )
    base = predict(model, va, "cuda")
    oof = base.copy()
    n_fit = []
    for fit_f, score_f, seed in (
        (early, late, 1 + 10 * args.seed),
        (late, early, 2 + 10 * args.seed),
    ):
        sub = np.random.default_rng(100 + seed).choice(
            fit_f, int(round(args.frac * len(fit_f))), replace=False
        )
        n_fit.append(int(len(sub)))
        m = tune(model, va, sub, args, seed)
        s = predict(m, va, "cuda")
        for f in score_f:
            oof[va.c_off[f] : va.c_off[f + 1]] = s[va.c_off[f] : va.c_off[f + 1]]
        del m
    res = {
        "base": evaluate(va, base)[0],
        "finetuned_oof": evaluate(va, oof)[0],
        "args": vars(args),
        "n_fit": n_fit,
    }
    print(json.dumps(res), flush=True)
    json.dump(res, open(f"{run}/result.json", "w"), indent=1)
    np.save(f"{run}/val_scores.npy", oof)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
