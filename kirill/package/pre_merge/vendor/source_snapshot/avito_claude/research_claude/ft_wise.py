"""09.11 claude: ft_fut2.py with WiSE-FT (arXiv 2109.01903) and L2-SP (arXiv 1802.01483).
Same finetune on val as ft_fut2.py (OOF by time halves, then all val for test, future features inside the net). After each finetune the base
network weights are interpolated w = (1 - a) * w_snapshot + a * w_finetuned for every a in --alphas (the future head keeps its finetuned
weights); a = 1 is plain ft_fut2. --l2sp lam adds lam * sum ||w - w_snapshot||^2 over the base network to the finetune loss.
Writes runs/<RUN>_a<100a>/{val_scores,val_scores_h*,test_scores}.npy and result.json per a (inputs for mk_hmatch.py)."""

import argparse, copy, json, os, sys

sys.path.insert(0, os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.path.expanduser("~/avito_claude/research_claude"))
os.chdir(os.path.expanduser("~/avito_claude"))
import numpy as np
import torch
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
import ft_fut2 as B

G = B.G


def tune(model, va, va_feeds, args, seed):
    m = copy.deepcopy(model)
    m.train()
    p0 = (
        [p.detach().clone().float() for p in model.base.parameters()]
        if args.l2sp
        else None
    )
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
            if p0 is not None:
                loss = loss + args.l2sp * sum(
                    ((p.float() - q) ** 2).sum()
                    for p, q in zip(m.base.parameters(), p0)
                )
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
    G.pop("ver", None)
    m.eval()
    return m


def interp(model, m, a):
    if a == 1.0:
        return m
    mi = copy.deepcopy(
        model
    )  # the finetuned copy holds non-leaf tensors from its last forward and cannot be deep-copied
    with torch.no_grad():
        for p, q0, q1 in zip(
            mi.base.parameters(), model.base.parameters(), m.base.parameters()
        ):
            p.copy_((1 - a) * q0 + a * q1)
    mi.head.load_state_dict(m.head.state_dict())
    mi.eval()
    return mi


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
    ap.add_argument("--full-p", type=float, default=0.0)
    ap.add_argument("--alphas", default="0.25,0.5,0.75,1.0")
    ap.add_argument("--l2sp", type=float, default=0.0)
    args = ap.parse_args()
    alphas = [float(x) for x in args.alphas.split(",")]
    torch.backends.cuda.matmul.allow_tf32 = True
    ck = torch.load(
        f"{RUNS}/{args.src}/model.pt", map_location="cuda", weights_only=False
    )
    base = build_model(ck["args"]).cuda()
    base.load_state_dict(ck["state_dict"])
    stats = ck["args"].get("stats", False)
    va, te = Split("val", stats), Split("test", stats)
    HS = [1, 3, 6, 12, 24, 48, 72]
    Xv, Xt = B.prep(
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
    Xs = np.stack(vers)
    G["val"] = (
        torch.from_numpy(Xs).cuda(),
        torch.from_numpy(np.asarray(va.c_off, np.int64)).cuda(),
    )
    G["test"] = (
        torch.from_numpy(Xt).cuda(),
        torch.from_numpy(np.asarray(te.c_off, np.int64)).cuda(),
    )
    model = B.FutModel(base, Xv.shape[1], args.hidden).cuda()
    model.eval()
    runs = {a: f"{RUNS}/{args.run}_a{int(round(a * 100)):03d}" for a in alphas}
    for r in runs.values():
        os.makedirs(r, exist_ok=False)
    vts = np.asarray(va.a["timestamp"])
    early, late = (
        np.flatnonzero(vts < np.median(vts)),
        np.flatnonzero(vts >= np.median(vts)),
    )
    G["cur"] = "val"
    G["fix"] = len(HS)
    base_s = predict(model, va, "cuda")
    oofs = {a: [base_s.copy() for _ in range(len(HS) + 1)] for a in alphas}
    for fit_f, score_f, seed in (
        (early, late, 1 + 10 * args.seed),
        (late, early, 2 + 10 * args.seed),
    ):
        m = tune(model, va, fit_f, args, seed)
        for a in alphas:
            mi = interp(model, m, a)
            G["cur"] = "val"
            for v in range(len(HS) + 1):
                G["fix"] = v
                s = predict(mi, va, "cuda")
                for f in score_f:
                    oofs[a][v][va.c_off[f] : va.c_off[f + 1]] = s[
                        va.c_off[f] : va.c_off[f + 1]
                    ]
            del mi
        del m
    out = {}
    for a in alphas:
        res = {
            "alpha": a,
            "base": evaluate(va, base_s)[0],
            "finetuned_oof": evaluate(va, oofs[a][-1])[0],
            "args": vars(args),
            "by_horizon": {
                str(h): round(evaluate(va, oofs[a][v])[0]["val_all"], 6)
                for v, h in enumerate(HS)
            },
        }
        json.dump(res, open(f"{runs[a]}/result.json", "w"), indent=1)
        np.save(f"{runs[a]}/val_scores.npy", oofs[a][-1])
        for v, h in enumerate(HS):
            np.save(f"{runs[a]}/val_scores_h{h}.npy", oofs[a][v])
        out[a] = {
            k: round(res["finetuned_oof"][k], 6)
            for k in ("val_all", "val_early", "val_late")
        }
    print(json.dumps({"run": args.run, "oof": out}), flush=True)
    m = tune(model, va, np.arange(len(va)), args, 3 + 10 * args.seed)
    for a in alphas:
        mi = interp(model, m, a)
        G["cur"] = "test"
        np.save(f"{runs[a]}/test_scores.npy", predict(mi, te, "cuda"))
        del mi
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
