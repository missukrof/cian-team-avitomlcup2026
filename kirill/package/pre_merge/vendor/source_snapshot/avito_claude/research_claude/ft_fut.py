"""06.11: finetune on val (as finetune_t4v10.py: OOF by time halves, then on all val for test) with future features inside the network:
score = model(batch) + head(future features of the candidate). Features: research_claude/futX_{val,test}.npy (fut_X.py), standardized on val,
clipped to +-5, NaN -> 0 plus NaN flags. head: Linear-GELU-Linear, last layer zero-init, own lr. --nofut zeroes the features (control, same code path).
Writes runs/RUN/{val_scores,test_scores}.npy and result.json (no model.pt)."""

import argparse, copy, json, os, sys

sys.path.insert(0, os.path.expanduser("~/avito_claude"))
os.chdir(os.path.expanduser("~/avito_claude"))
import numpy as np
import torch
import torch.nn as nn
from train_nn_v10 import (
    RUNS,
    Split,
    build_model,
    evaluate,
    listwise_loss,
    make_batch,
    predict,
    to_dev,
)
from finetune_t4v10 import batches

G = {}


def prep(Xv, Xt):
    nanc = [
        c
        for c in range(Xv.shape[1])
        if np.isnan(Xv[:, c]).any() or np.isnan(Xt[:, c]).any()
    ]
    mu = np.nanmean(Xv, 0)
    sd = np.nanstd(Xv, 0) + 1e-6

    def f(X):
        Z = np.clip((X - mu) / sd, -5, 5)
        fl = np.isnan(X[:, nanc]).astype(np.float32)
        return np.concatenate([np.nan_to_num(Z, nan=0.0), fl], 1).astype(np.float32)

    return f(Xv), f(Xt)


class FutModel(nn.Module):
    def __init__(self, base, d, hidden):
        super().__init__()
        self.base = base
        self.head = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.head[2].weight)
        nn.init.zeros_(self.head[2].bias)

    def forward(self, bt):
        s = self.base(bt)
        X, coff = G[G["cur"]]
        N = s.shape[1]
        rows = coff[bt["feed"]][:, None] + torch.arange(N, device=s.device)[None, :]
        rows = torch.where(bt["c_mask"], rows, torch.zeros_like(rows))
        return s + self.head(X[rows]).squeeze(-1).to(s.dtype)


def tune(model, va, va_feeds, args, seed):
    m = copy.deepcopy(model)
    m.train()
    opt = torch.optim.AdamW(
        [
            {"params": m.base.parameters(), "lr": args.lr},
            {"params": m.head.parameters(), "lr": args.head_lr},
        ],
        weight_decay=1e-4,
    )
    scaler = torch.cuda.amp.GradScaler(init_scale=2.0**12)
    rng = np.random.default_rng(seed)
    G["cur"] = "val"
    for ep in range(args.epochs):
        for sp, idx in batches(va, va_feeds, args.batch, rng):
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
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nofut", action="store_true")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    ck = torch.load(
        f"{RUNS}/{args.src}/model.pt", map_location="cuda", weights_only=False
    )
    base = build_model(ck["args"]).cuda()
    base.load_state_dict(ck["state_dict"])
    stats = ck["args"].get("stats", False)
    va, te = Split("val", stats), Split("test", stats)
    Xv, Xt = prep(
        np.load("research_claude/futX_val.npy"),
        np.load("research_claude/futX_test.npy"),
    )
    if args.nofut:
        Xv, Xt = np.zeros_like(Xv), np.zeros_like(Xt)
    G["val"] = (
        torch.from_numpy(Xv).cuda(),
        torch.from_numpy(np.asarray(va.c_off, np.int64)).cuda(),
    )
    G["test"] = (
        torch.from_numpy(Xt).cuda(),
        torch.from_numpy(np.asarray(te.c_off, np.int64)).cuda(),
    )
    model = FutModel(base, Xv.shape[1], args.hidden).cuda()
    model.eval()
    run = f"{RUNS}/{args.run}"
    os.makedirs(run, exist_ok=False)
    vts = np.asarray(va.a["timestamp"])
    early, late = (
        np.flatnonzero(vts < np.median(vts)),
        np.flatnonzero(vts >= np.median(vts)),
    )
    G["cur"] = "val"
    base_s = predict(model, va, "cuda")
    oof = base_s.copy()
    for fit_f, score_f, seed in (
        (early, late, 1 + 10 * args.seed),
        (late, early, 2 + 10 * args.seed),
    ):
        m = tune(model, va, fit_f, args, seed)
        G["cur"] = "val"
        s = predict(m, va, "cuda")
        for f in score_f:
            oof[va.c_off[f] : va.c_off[f + 1]] = s[va.c_off[f] : va.c_off[f + 1]]
        del m
    res = {
        "base": evaluate(va, base_s)[0],
        "finetuned_oof": evaluate(va, oof)[0],
        "args": vars(args),
    }
    print(json.dumps(res), flush=True)
    json.dump(res, open(f"{run}/result.json", "w"), indent=1)
    np.save(f"{run}/val_scores.npy", oof)
    m = tune(model, va, np.arange(len(va)), args, 3 + 10 * args.seed)
    G["cur"] = "test"
    np.save(f"{run}/test_scores.npy", predict(m, te, "cuda"))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
