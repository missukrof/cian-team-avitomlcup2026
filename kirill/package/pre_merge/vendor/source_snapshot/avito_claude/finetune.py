"""Fine-tune a train-set run on randomized val feeds.

python finetune.py --src v2_d256_b3_h2 --run v2_ft [--epochs 2 --lr 1e-4]
Cross-fit on two time halves of val: half A -> score half B and back; val_scores.npy holds these out-of-fold scores.
Then fine-tune on all of val with the same recipe and score test.
"""

import argparse
import copy
import json
import os

import numpy as np
import torch

from train_nn_v4 import (
    RUNS,
    Split,
    build_model,
    evaluate,
    listwise_loss,
    loader,
    predict,
    to_dev,
    write_submission,
)


def tune(model, sp, feeds, epochs, lr, batch, dev, seed):
    m = copy.deepcopy(model)
    m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=False)
    rng = np.random.default_rng(seed)
    from train_nn_v4 import make_batch

    for ep in range(epochs):
        order = rng.permutation(feeds)
        for s in range(0, len(order), batch):
            idx = order[s : s + batch]
            bt = {
                k: torch.from_numpy(v) for k, v in make_batch(sp, idx, 0, rng).items()
            }
            bt = to_dev(bt, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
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
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    dev = "cuda"
    ck = torch.load(f"{RUNS}/{args.src}/model.pt", map_location=dev)
    a = ck["args"]
    stats = a.get("stats", False)
    model = build_model(a).to(dev)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    va, te = Split("val", stats), Split("test", stats)
    run = f"{RUNS}/{args.run}"
    os.makedirs(run, exist_ok=False)
    ts = np.asarray(va.a["timestamp"])
    early = np.flatnonzero(ts < np.median(ts))
    late = np.flatnonzero(ts >= np.median(ts))
    base = predict(model, va, dev)
    oof = base.copy()
    for fit_f, score_f, seed in ((early, late, 1), (late, early, 2)):
        m = tune(model, va, fit_f, args.epochs, args.lr, args.batch, dev, seed)
        s = predict(m, va, dev)
        for f in score_f:
            oof[va.c_off[f] : va.c_off[f + 1]] = s[va.c_off[f] : va.c_off[f + 1]]
        del m
    mb, _ = evaluate(va, base)
    mo, _ = evaluate(va, oof)
    res = {"base": mb, "finetuned_oof": mo, "args": vars(args)}
    print(json.dumps(res, indent=1), flush=True)
    json.dump(res, open(f"{run}/result.json", "w"), indent=1)
    np.save(f"{run}/val_scores.npy", oof)
    m = tune(model, va, np.arange(len(va)), args.epochs, args.lr, args.batch, dev, 3)
    torch.save(
        {"state_dict": m.state_dict(), "args": a, "finetune": vars(args)},
        f"{run}/model.pt",
    )
    tsc = predict(m, te, dev)
    np.save(f"{run}/test_scores.npy", tsc)
    write_submission(te, tsc, f"{run}/test_submission.parquet")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
