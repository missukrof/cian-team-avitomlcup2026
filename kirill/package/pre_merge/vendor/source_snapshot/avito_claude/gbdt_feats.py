"""Candidate x history features for a GBDT ranker -> work/tmp/avito_claude/gbdt/<name>/{X,y,group,pos}.npy

python gbdt_feats.py --split val
python gbdt_feats.py --split train --days 3 --feeds 60000 --name train3   (train rows use c_stats_lag.npy, as in test the stats lag)
Columns are listed in names.json. Computed on GPU in batches of feeds via train_nn_v9.make_batch.
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import train_nn_v9 as T

OUT = "work/tmp/avito_claude/gbdt"
ET = list(range(0, 11))


def feed_pct(x, mask):
    """Within-feed percentile rank of x (B, N) among valid candidates, in [0, 1]."""
    big = torch.where(mask, x, torch.full_like(x, float("inf")))
    r = big.argsort(1).argsort(1).float()
    n = mask.sum(1, keepdim=True).clamp(min=2).float()
    return r / (n - 1)


@torch.no_grad()
def batch_feats(bt):
    d = {k: torch.from_numpy(v).cuda() for k, v in bt.items()}
    cm, hm = d["c_mask"], d["h_mask"] & ~d["h_miss"]
    c = F.normalize(d["c_emb"].float(), dim=-1)
    h = F.normalize(d["h_emb"].float(), dim=-1)
    u = F.normalize(d["u_emb"].float(), dim=-1)
    B, N, _ = c.shape
    H = h.shape[1]
    S = torch.einsum("bnd,bhd->bnh", c, h)
    hmask = hm[:, None, :].expand(B, N, H)
    neg = torch.full_like(S, -2.0)
    Sm = torch.where(hmask, S, neg)
    nh = hm.sum(1).clamp(min=1).float()
    pos = torch.arange(H, device=S.device)
    f = {}
    f["uc"] = (c * u[:, None, :]).sum(-1)
    f["s_max"] = Sm.max(-1).values
    f["s_mean"] = torch.where(hmask, S, torch.zeros_like(S)).sum(-1) / nh[:, None]
    f["s_top5"] = Sm.topk(min(5, H), -1).values.clamp(min=-1).mean(-1)
    for k in (4, 16, 64):
        f[f"s_max{k}"] = Sm[:, :, :k].max(-1).values
    w = (0.97 ** pos.float())[None, :] * hm.float()
    hv = F.normalize((h * w[:, :, None]).sum(1), dim=-1)
    f["s_rec"] = (c * hv[:, None, :]).sum(-1)
    dup = (S > 0.999) & hmask
    f["dup_cnt"] = dup.sum(-1).float()
    f["dup_first"] = (
        torch.where(
            dup,
            pos[None, None, :].expand(B, N, H),
            torch.full_like(dup, H, dtype=torch.long),
        )
        .min(-1)
        .values.float()
    )
    het = d["h_et"]
    for e in ET:
        me = hmask & (het[:, None, :] == e)
        f[f"s_max_et{e}"] = torch.where(me, S, neg).max(-1).values
        f[f"dup_et{e}"] = (dup & me).any(-1).float()
    same = (d["c_cat"][:, :, None] == d["h_cat"][:, None, :]) & hmask
    f["cat_share"] = same.sum(-1).float() / nh[:, None]
    f["cat_cnt16"] = same[:, :, :16].sum(-1).float()
    f["cat_first"] = (
        torch.where(
            same,
            pos[None, None, :].expand(B, N, H),
            torch.full_like(same, H, dtype=torch.long),
        )
        .min(-1)
        .values.float()
    )
    cs = (d["c_cat"][:, :, None] == d["c_cat"][:, None, :]) & cm[:, None, :]
    f["cat_in_feed"] = cs.sum(-1).float() / cm.sum(1, keepdim=True).float()
    f["c_miss"] = d["c_miss"].float()
    for j in range(5):
        f[f"f{j + 1}"] = d["c_f"][:, :, j]
    st = torch.log1p(d["c_st"].clamp(min=0)) if "c_st" in d else None
    for j in range(st.shape[-1]):
        f[f"st{j}"] = st[:, :, j]
    f["cat"] = d["c_cat"].float()
    f["n_cand"] = cm.sum(1, keepdim=True).float().expand(B, N)
    f["n_hist"] = nh[:, None].expand(B, N)
    f["uid0"] = d["uid0"][:, None].expand(B, N)
    for k in [
        "uc",
        "s_max",
        "s_rec",
        "s_top5",
        "s_max16",
        "cat_share",
        "st0",
        "st3",
        "st5",
        "st16",
        "f1",
        "f2",
        "f3",
        "f4",
        "f5",
    ]:
        f[f"p_{k}"] = feed_pct(f[k], cm)
    names = list(f)
    X = torch.stack([f[k] for k in names], -1)[cm]
    return (
        names,
        X.float().cpu().numpy(),
        d["c_y"][cm].cpu().numpy(),
        d["c_pos"][cm].cpu().numpy(),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--days", type=float, default=0)
    ap.add_argument("--feeds", type=int, default=0)
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()
    name = args.name or args.split
    sp = T.Split(args.split, True)
    if args.split == "train":
        sp.st = np.load(f"{T.PACK}/train/c_stats_lag.npy", mmap_mode="r")
    feeds = np.arange(len(sp))
    if args.days:
        ts = np.asarray(sp.a["timestamp"])
        feeds = np.flatnonzero(ts >= ts.max() - args.days * 86400)
    if args.feeds and len(feeds) > args.feeds:
        feeds = np.sort(
            np.random.default_rng(0).choice(feeds, args.feeds, replace=False)
        )
    os.makedirs(f"{OUT}/{name}", exist_ok=True)
    rng = np.random.default_rng(0)
    Xs, ys, ps = [], [], []
    t0 = time.time()
    for s in range(0, len(feeds), args.batch):
        idx = feeds[s : s + args.batch]
        names, X, y, p = batch_feats(T.make_batch(sp, idx, 0, rng))
        Xs.append(X)
        ys.append(y)
        ps.append(p)
        if s % (args.batch * 100) == 0:
            print(
                json.dumps(
                    {"feeds": s, "of": len(feeds), "sec": round(time.time() - t0)}
                ),
                flush=True,
            )
    np.save(f"{OUT}/{name}/X.npy", np.concatenate(Xs))
    np.save(f"{OUT}/{name}/y.npy", np.concatenate(ys))
    np.save(f"{OUT}/{name}/pos.npy", np.concatenate(ps))
    np.save(f"{OUT}/{name}/group.npy", np.asarray(sp.n_cand[feeds], np.int64))
    np.save(f"{OUT}/{name}/feeds.npy", feeds)
    json.dump(names, open(f"{OUT}/{name}/names.json", "w"))
    print(
        "DONE",
        name,
        len(names),
        sum(len(y) for y in ys),
        round(time.time() - t0),
        flush=True,
    )


if __name__ == "__main__":
    main()
