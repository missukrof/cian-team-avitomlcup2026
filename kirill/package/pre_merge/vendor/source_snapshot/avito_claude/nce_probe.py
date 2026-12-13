"""Next-event retrieval score of an SSL (v10, --nce) snapshot as a second ranker, no training.

A masked event slot is put in front of the history (as the --span pretext does for the newest events); its NCE query
q = nce_q(h0) is matched against candidate keys k = nce_k(item(c_emb)). Item features come from the original batch.
Writes runs/<out>/{val,test}_scores.npy and prints NDCG alone and in the best blend with weights chosen on one val half.
python nce_probe.py --src seed103_ssl/snapshots/c1 --out nce_sslc1
"""

import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from train_nn_v10 import (
    RUNS,
    Split,
    build_model,
    evaluate,
    loader,
    numeric_features,
    to_dev,
)
from blend import combine

BASE = [
    ("ftval_lagc2_s0", 1),
    ("ftval_lagc2_s1", 1),
    ("ftval_t4c4_s0", 1),
    ("ftval_t4c4_s1", 1),
    ("seed102_lag/snapshots/c3", 2),
]


@torch.no_grad()
def nce_scores(m, sp):
    out = np.zeros(int(sp.c_off[-1]), np.float32)
    for bt in loader(sp, 64, 0, 0, False, 6):
        feeds = bt["feed"].numpy()
        cmask = bt["c_mask"].numpy()
        bt = to_dev(bt, "cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            with torch.autocast("cuda", enabled=False):
                feats = numeric_features(bt)
            feats = m.fnorm(feats)
            cm, hm = bt["c_mask"], bt["h_mask"]
            B, N = cm.shape
            H = hm.shape[1] + 1
            hm1 = torch.cat(
                [torch.ones(B, 1, dtype=torch.bool, device=hm.device), hm], 1
            )
            c = (
                m.item(bt["c_emb"].float() / 64)
                + m.cat(bt["c_cat"].clamp(0, 63))
                + m.fproj(feats)
                + m.typ.weight[2]
            )
            item_h = m.item(bt["h_emb"].float() / 64)
            hc = (
                item_h
                + m.cat(bt["h_cat"].clamp(0, 63))
                + m.et(bt["h_et"].clamp(0, 15))
                + m.src(bt["h_src"].clamp(0, 31))
            )
            hc = torch.cat([m.hmask.to(hc.dtype).expand(B, 1, -1), hc], 1)
            rec = torch.arange(H, device=hm.device).clamp(max=256)
            h = hc + m.rec(rec)[None] + m.typ.weight[1]
            u = m.user(bt["u_emb"].float() / 64)[:, None, :] + m.typ.weight[0]
            x = torch.cat([u, h, c], 1)
            valid = torch.cat(
                [torch.ones(B, 1, dtype=torch.bool, device=hm.device), hm1, cm], 1
            )
            for layer in m.layers:
                x = layer(x, valid[:, None, None, :])
            q = F.normalize(m.nce_q(m.out_norm(x[:, 1])).float(), dim=-1)
            k = F.normalize(m.nce_k(m.item(bt["c_emb"].float() / 64)).float(), dim=-1)
            s = (k @ q[:, :, None]).squeeze(-1).cpu().numpy()
        for b, f in enumerate(feeds):
            n = int(cmask[b].sum())
            out[sp.c_off[f] : sp.c_off[f] + n] = s[b, :n]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ck = torch.load(
        f"{RUNS}/{args.src}/model.pt", map_location="cuda", weights_only=False
    )
    a = ck["args"]
    m = build_model(a).cuda()
    m.load_state_dict(ck["state_dict"])
    m.eval()
    stats = a.get("stats", False)
    va = Split("val", stats)
    os.makedirs(f"{RUNS}/{args.out}", exist_ok=True)
    sv = nce_scores(m, va)
    np.save(f"{RUNS}/{args.out}/val_scores.npy", sv)
    res = {"alone": evaluate(va, sv)[0]["val_all"]}
    ts = np.asarray(va.a["timestamp"])
    early = ts < np.median(ts)
    nds = {}
    for w in [0, 0.25, 0.5, 1, 2, 3]:
        runs = BASE + ([(args.out, w)] if w > 0 else [])
        tot, _ = combine(va, "val", runs, True)
        r, nd = evaluate(va, tot)
        nds[w] = nd
        res[f"w{w}"] = round(r["val_all"], 6)
    best_e = max(nds, key=lambda w: nds[w][early].mean())
    best_l = max(nds, key=lambda w: nds[w][~early].mean())
    cross = (
        nds[best_e][~early].mean()
        - nds[0][~early].mean()
        + nds[best_l][early].mean()
        - nds[0][early].mean()
    ) / 2
    d = nds[best_e] - nds[0]
    res.update(
        best_on_early=best_e, best_on_late=best_l, cross_gain=round(float(cross), 6)
    )
    print(json.dumps(res), flush=True)
    te = Split("test", stats)
    np.save(f"{RUNS}/{args.out}/test_scores.npy", nce_scores(m, te))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
