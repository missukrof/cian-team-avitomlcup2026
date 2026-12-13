"""research_claude/cfv_ft_fut2_c0.py (12.11 claude): copy of research_fable2/k3_ft_fut2_c0.py importing cfv_train_nn (snapshots with cfv in args:
own item vectors in the tokens, tables in AV_CFVDIR). Nothing else is changed. Source docstring:
research_fable2/k3_ft_fut2.py (make_k3.py): research_claude/ft_fut2.py importing k3_train_nn and k3_finetune_t4v10 (snapshots with k3 / hfx in args).
06.11 (2): as ft_fut.py, but each training feed sees its future truncated to a horizon drawn from the test rows' horizons
(versions futX_val_h{H}.npy from fut_X_h.py, H in HS hours, plus full); OOF val is written for every version (val_scores_h{H}.npy) to estimate private.
Based on ft_fut.py: finetune on val (as finetune_t4v10.py: OOF by time halves, then on all val for test) with future features inside the network:
score = model(batch) + head(future features of the candidate). Features: research_claude/futX_{val,test}.npy (fut_X.py), standardized on val,
clipped to +-5, NaN -> 0 plus NaN flags. head: Linear-GELU-Linear, last layer zero-init, own lr. --nofut zeroes the features (control, same code path).
Writes runs/RUN/{val_scores,test_scores}.npy and result.json (no model.pt)."""

import argparse, copy, json, os, sys

sys.path.insert(0, os.path.expanduser("~/avito_claude"))
os.chdir(os.path.expanduser("~/avito_claude"))
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.expanduser("~/avito_claude/research_fable2"))
sys.path.insert(0, os.path.expanduser("~/avito_claude/research_claude"))
from cfv_train_nn import (
    RUNS,
    Split,
    build_model,
    evaluate,
    listwise_loss,
    make_batch,
    predict,
    to_dev,
)  # build_model sets CFV from the snapshot args


def batches(
    sp, feeds, batch, rng
):  # as k3_finetune_t4v10.batches (not imported: that module loads k3_train_nn)
    order = rng.permutation(feeds)
    return [(sp, order[s : s + batch]) for s in range(0, len(order), batch)]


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
        if X.dim() == 3:
            ver = (
                G["ver"][bt["feed"]]
                if "ver" in G
                else torch.full_like(bt["feed"], G["fix"])
            )
            F = X[ver[:, None].expand_as(rows), rows]
        else:
            F = X[rows]
        return s + self.head(F).squeeze(-1).to(s.dtype)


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
        G["ver"] = torch.from_numpy(
            rng.choice(len(G["probs"]), size=len(va), p=G["probs"])
        ).cuda()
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
    G.pop("ver", None)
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
    ap.add_argument(
        "--full-p",
        type=float,
        default=0.0,
        help="extra share of training feeds with the full future",
    )
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    ck = torch.load(
        f"{RUNS}/{args.src}/model.pt", map_location="cuda", weights_only=False
    )
    ck["args"]["cmlm"] = (
        0.0  # 11.11: snapshot model.pt has no set-MLM parameters (the trainer drops cmask / cmlm_*), the fine-tune has no SSL-only batches
    )
    base = build_model(ck["args"]).cuda()
    base.load_state_dict(ck["state_dict"])
    stats = ck["args"].get("stats", False)
    va, te = Split("val", stats), Split("test", stats)
    HS = [1, 3, 6, 12, 24, 48, 72]
    Xv, Xt = prep(
        np.load("research_claude/futX_val.npy"),
        np.load("research_claude/futX_test.npy"),
    )
    ref = np.load("research_claude/futX_val.npy")
    mu = np.nanmean(ref, 0)
    sd = np.nanstd(ref, 0) + 1e-6
    nanc = [
        c
        for c in range(ref.shape[1])
        if np.isnan(ref[:, c]).any()
        or np.isnan(np.load("research_claude/futX_test.npy", mmap_mode="r")[:, c]).any()
    ]

    def pz(X):
        return np.concatenate(
            [
                np.nan_to_num(np.clip((X - mu) / sd, -5, 5), nan=0.0),
                np.isnan(X[:, nanc]).astype(np.float32),
            ],
            1,
        ).astype(np.float32)

    vers = [pz(np.load(f"research_claude/futX_val_h{h}.npy")) for h in HS] + [Xv]
    tts = np.repeat(np.asarray(te.a["timestamp"]).astype(np.int64), te.n_cand)
    hor = (tts.max() - tts) / 3600.0
    idx = np.searchsorted(np.array(HS), hor, side="right") - 1
    idx = np.where(hor >= 96, len(HS), np.maximum(idx, 0))
    probs = np.bincount(idx, minlength=len(HS) + 1) / len(idx)
    probs = (1 - args.full_p) * probs
    probs[-1] += args.full_p
    G["probs"] = probs
    print("version probs", dict(zip(HS + ["full"], probs.round(3))), flush=True)
    Xs = np.stack(vers)
    if args.nofut:
        Xs, Xt = np.zeros_like(Xs), np.zeros_like(Xt)
    G["val"] = (
        torch.from_numpy(Xs).cuda(),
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
    G["fix"] = len(HS)
    base_s = predict(model, va, "cuda")
    oofs = [base_s.copy() for _ in range(len(HS) + 1)]
    for fit_f, score_f, seed in (
        (early, late, 1 + 10 * args.seed),
        (late, early, 2 + 10 * args.seed),
    ):
        m = tune(model, va, fit_f, args, seed)
        G["cur"] = "val"
        for v in range(len(HS) + 1):
            G["fix"] = v
            s = predict(m, va, "cuda")
            for f in score_f:
                oofs[v][va.c_off[f] : va.c_off[f + 1]] = s[
                    va.c_off[f] : va.c_off[f + 1]
                ]
        del m
    res = {
        "base": evaluate(va, base_s)[0],
        "finetuned_oof": evaluate(va, oofs[-1])[0],
        "args": vars(args),
        "probs": probs.round(4).tolist(),
        "by_horizon": {
            str(h): round(evaluate(va, oofs[v])[0]["val_all"], 6)
            for v, h in enumerate(HS)
        },
    }
    res["test_weighted"] = round(
        float(
            sum(
                p
                * (
                    res["by_horizon"][str(h)]
                    if h != "full"
                    else res["finetuned_oof"]["val_all"]
                )
                for p, h in zip(probs, HS + ["full"])
            )
        ),
        6,
    )
    print(json.dumps(res), flush=True)
    json.dump(res, open(f"{run}/result.json", "w"), indent=1)
    np.save(f"{run}/val_scores.npy", oofs[-1])
    for v, h in enumerate(HS):
        np.save(f"{run}/val_scores_h{h}.npy", oofs[v])
    m = tune(model, va, np.arange(len(va)), args, 3 + 10 * args.seed)
    G["cur"] = "test"
    np.save(f"{run}/test_scores.npy", predict(m, te, "cuda"))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
