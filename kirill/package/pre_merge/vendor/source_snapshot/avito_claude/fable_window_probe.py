"""Probe for the windowed SSL target (PinRec 4.3.2 idea): with the seed103_ssl c1 model (train_nn_v10.py), val feeds with
>= 64 history events, batches of 16, eval mode, CPU 4 threads. For a cut depth d in (8, 24) and k = 16 every event with index
< d + k is hidden (the cut objective of fable_train_nn_v11.py), the queries are the k hidden target positions [d, d + k),
keys are all history events of the batch (nce_q / nce_k, same-content keys not counted, as nce_loss). Reported per d:
exact top-1 (own event), window top-1 (top-1 key is any event of the same user's window), neighbour-miss share (top-1 is
another event of the same window), rank of the own event vs rank of the best window event, and how similar the queries of
one window are to each other (mean cosine). Writes logs/fable_window_probe.json."""

import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

os.chdir("work/avito_claude")
sys.path.insert(0, "work/avito_claude")
torch.set_num_threads(4)
import train_nn_v10 as A

DEPTHS, K = (8, 24), 16
N_FEEDS, BATCH = 800, 16
ck = torch.load(
    "runs/seed103_ssl/snapshots/c1/model.pt", map_location="cpu", weights_only=False
)
m = A.build_model(ck["args"])
m.load_state_dict(ck["state_dict"])
m.eval()
va = A.Split("val", True)
rng = np.random.default_rng(0)
cand = np.flatnonzero(va.n_hist >= 64)
feeds = rng.choice(cand, N_FEEDS, replace=False)
feeds = feeds[np.argsort(va.n_cand[feeds], kind="stable")]


@torch.no_grad()
def encode(bt, hide):
    feats = m.fnorm(A.numeric_features(bt))
    cm, hm = bt["c_mask"], bt["h_mask"]
    B, N = cm.shape
    H = hm.shape[1]
    c = (
        m.item(bt["c_emb"].float() / 64)
        + m.cat(bt["c_cat"].clamp(0, 63))
        + m.fproj(feats)
        + m.typ.weight[2]
    )
    rec = torch.arange(H).clamp(max=256)
    item_h = m.item(bt["h_emb"].float() / 64)
    h_content = (
        item_h
        + m.cat(bt["h_cat"].clamp(0, 63))
        + m.et(bt["h_et"].clamp(0, 15))
        + m.src(bt["h_src"].clamp(0, 31))
    )
    h_content = torch.where(hide[:, :, None], m.hmask.expand_as(h_content), h_content)
    h = h_content + m.rec(rec)[None] + m.typ.weight[1]
    u = m.user(bt["u_emb"].float() / 64)[:, None, :] + m.typ.weight[0]
    x = torch.cat([u, h, c], 1)
    valid = torch.cat([torch.ones(B, 1, dtype=torch.bool), hm, cm], 1)
    mask = valid[:, None, None, :]
    for layer in m.layers:
        x = layer(x, mask)
    return m.out_norm(x[:, 1 : 1 + H]), item_h


res = {
    d: {
        "exact": [],
        "window": [],
        "neigh": [],
        "r_own": [],
        "r_best": [],
        "qcos": [],
        "n_keys": [],
    }
    for d in DEPTHS
}
t0 = time.time()
for s in range(0, N_FEEDS, BATCH):
    idx = feeds[s : s + BATCH]
    bt = {k: torch.from_numpy(v) for k, v in A.make_batch(va, idx, 0, rng).items()}
    B, H = bt["h_mask"].shape
    ar = torch.arange(H)[None]
    has = ~bt["h_miss"]
    for d in DEPTHS:
        hide = (ar < d + K) & bt["h_mask"]
        xh, item_h = encode(bt, hide)
        win = (ar >= d) & (ar < d + K) & bt["h_mask"]
        sel = win & has
        keysel = bt["h_mask"] & has
        q = F.normalize(m.nce_q(xh[sel]).float(), dim=-1)
        k = F.normalize(m.nce_k(item_h[keysel]).float(), dim=-1)
        raw = F.normalize(bt["h_emb"].float(), dim=-1)
        own = (torch.cumsum(keysel.flatten().long(), 0) - 1)[sel.flatten()]
        dup = (raw[sel] @ raw[keysel].T) > 0.999
        dup[torch.arange(len(own)), own] = False
        logits = (q @ k.T).masked_fill(dup, -1e4)
        kb = torch.arange(B)[:, None].expand(B, H)[keysel]
        kpos = ar.expand(B, H)[keysel]
        qb = torch.arange(B)[:, None].expand(B, H)[sel]
        same_win = (
            (kb[None, :] == qb[:, None])
            & (kpos[None, :] >= d)
            & (kpos[None, :] < d + K)
        )
        top = logits.argmax(1)
        exact = top == own
        inwin = same_win[torch.arange(len(own)), top]
        ownl = logits[torch.arange(len(own)), own]
        r_own = (logits > ownl[:, None]).sum(1) + 1
        bestl = logits.masked_fill(~same_win, -1e4).max(1).values
        r_best = (logits > bestl[:, None]).sum(1) + 1
        r = res[d]
        r["exact"] += exact.tolist()
        r["window"] += inwin.tolist()
        r["neigh"] += (inwin & ~exact).tolist()
        r["r_own"] += r_own.tolist()
        r["r_best"] += r_best.tolist()
        r["n_keys"].append(int(keysel.sum()))
        # similarity of the queries inside one window (they share the hidden context, differ by position only)
        for b in range(B):
            qq = q[qb == b]
            if len(qq) > 1:
                cs = qq @ qq.T
                r["qcos"].append(
                    float((cs.sum() - len(qq)) / (len(qq) * (len(qq) - 1)))
                )
out = {
    "src": "runs/seed103_ssl/snapshots/c1/model.pt",
    "feeds": N_FEEDS,
    "batch": BATCH,
    "k": K,
}
for d in DEPTHS:
    r = res[d]
    ro, rb = np.array(r["r_own"]), np.array(r["r_best"])
    out[f"d{d}"] = {
        "queries": len(ro),
        "keys_per_batch_mean": round(float(np.mean(r["n_keys"])), 1),
        "exact_top1": round(float(np.mean(r["exact"])), 4),
        "window_top1": round(float(np.mean(r["window"])), 4),
        "neighbour_miss": round(float(np.mean(r["neigh"])), 4),
        "own_rank_median": float(np.median(ro)),
        "best_window_rank_median": float(np.median(rb)),
        "own_mrr": round(float((1.0 / ro).mean()), 4),
        "best_window_mrr": round(float((1.0 / rb).mean()), 4),
        "query_cos_within_window_mean": round(float(np.mean(r["qcos"])), 3),
    }
out["sec"] = round(time.time() - t0)
json.dump(out, open("logs/fable_window_probe.json", "w"), indent=1)
print(json.dumps(out, indent=1))
