"""Probe (a): how predictable is a history event by its depth, with the seed103_ssl c1 model (train_nn_v10.py, heads nce_q / nce_k).
2000 val feeds with >= 64 history events, batches of 16, eval mode (no dropout), CPU 4 threads. For a cut depth d in
(0, 8, 24, 56) the event at index d (0 = most recent) is the target; "forecast" hides every event with index <= d (the model
sees only what is older than the target), "interp" hides only the target (the v10 random-mask regime: fresher events are
visible). The query is the transformer output at the hidden position through nce_q, keys are all history events of the batch
through nce_k (as nce_loss; events with the same content are not counted). Reported: top-1 accuracy, MRR, median rank among
batch keys, and the same among the user's own events. Writes logs/fable_depth_probe.json, progress in logs/fable_depth_probe.log."""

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

DEPTHS = (0, 8, 24, 56)
N_FEEDS, BATCH = 2000, 16
log = open("logs/fable_depth_probe.log", "a")


def say(s):
    log.write(time.strftime("%H:%M:%S ") + s + "\n")
    log.flush()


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
feeds = feeds[
    np.argsort(va.n_cand[feeds], kind="stable")
]  # similar candidate counts per batch: less padding
say(f"start: {len(cand)} val feeds with >= 64 history events, {N_FEEDS} sampled")


@torch.no_grad()
def encode(bt, hide):
    """UNet.forward of train_nn_v10.py with an explicit hidden-event mask; returns normalised history outputs and item_h."""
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


@torch.no_grad()
def ranks(bt, hide, d):
    """Rank of the own key for the query at index d of every sequence, among all batch keys and among own-user keys."""
    xh, item_h = encode(bt, hide)
    has = ~bt["h_miss"]
    B, H = bt["h_mask"].shape
    sel = torch.zeros(B, H, dtype=torch.bool)
    sel[:, d] = True
    sel = sel & bt["h_mask"] & has
    keysel = bt["h_mask"] & has
    q = F.normalize(m.nce_q(xh[sel]).float(), dim=-1)
    k = F.normalize(m.nce_k(item_h[keysel]).float(), dim=-1)
    raw = F.normalize(bt["h_emb"].float(), dim=-1)
    own = (torch.cumsum(keysel.flatten().long(), 0) - 1)[sel.flatten()]
    dup = (raw[sel] @ raw[keysel].T) > 0.999
    dup[torch.arange(len(own)), own] = False
    logits = (q @ k.T).masked_fill(dup, -1e4)
    ownl = logits[torch.arange(len(own)), own]
    r_all = (logits > ownl[:, None]).sum(1) + 1
    # own-user keys: batch index of every key
    kb = torch.arange(B)[:, None].expand(B, H)[keysel]
    qb = torch.arange(B)[:, None].expand(B, H)[sel]
    same_user = kb[None, :] == qb[:, None]
    r_user = ((logits > ownl[:, None]) & same_user).sum(1) + 1
    n_user = same_user.sum(1)
    return r_all.numpy(), r_user.numpy(), n_user.numpy(), int(keysel.sum())


res = {
    f"{mode}_d{d}": {"r_all": [], "r_user": [], "n_user": [], "n_keys": []}
    for d in DEPTHS
    for mode in ("forecast", "interp")
}
t0 = time.time()
nb = 0
for s in range(0, N_FEEDS, BATCH):
    idx = feeds[s : s + BATCH]
    bt = {k: torch.from_numpy(v) for k, v in A.make_batch(va, idx, 0, rng).items()}
    H = bt["h_mask"].shape[1]
    ar = torch.arange(H)[None]
    for d in DEPTHS:
        for mode in ("forecast", "interp"):
            if mode == "interp" and d == 0:
                continue  # identical to forecast at d = 0
            hide = ((ar <= d) if mode == "forecast" else (ar == d)) & bt["h_mask"]
            ra, ru, nu, nk = ranks(bt, hide, d)
            r = res[f"{mode}_d{d}"]
            r["r_all"] += ra.tolist()
            r["r_user"] += ru.tolist()
            r["n_user"] += nu.tolist()
            r["n_keys"].append(nk)
    nb += 1
    if nb % 5 == 0 or s + BATCH >= N_FEEDS:
        say(f"batch {nb}/{(N_FEEDS + BATCH - 1) // BATCH} sec {time.time() - t0:.0f}")
    if nb % 25 == 0 or s + BATCH >= N_FEEDS:
        out = {
            "src": "runs/seed103_ssl/snapshots/c1/model.pt",
            "feeds_done": s + len(idx),
            "batch": BATCH,
            "depths": DEPTHS,
        }
        for d in DEPTHS:
            for mode in ("forecast", "interp"):
                key = (
                    f"{mode}_d{d}"
                    if not (mode == "interp" and d == 0)
                    else "forecast_d0"
                )
                r = res[key]
                ra, ru, nu = (
                    np.array(r["r_all"]),
                    np.array(r["r_user"]),
                    np.array(r["n_user"]),
                )
                if len(ra) == 0:
                    continue
                out[f"{mode}_d{d}"] = {
                    "n": int(len(ra)),
                    "keys_per_batch_mean": round(float(np.mean(r["n_keys"])), 1),
                    "top1": round(float((ra == 1).mean()), 4),
                    "top10": round(float((ra <= 10).mean()), 4),
                    "mrr": round(float((1.0 / ra).mean()), 4),
                    "rank_median": float(np.median(ra)),
                    "user_top1": round(float((ru == 1).mean()), 4),
                    "user_mrr": round(float((1.0 / ru).mean()), 4),
                    "user_rank_median": float(np.median(ru)),
                    "user_keys_mean": round(float(nu.mean()), 1),
                    "user_rank_pct_mean": round(
                        float(((ru - 1) / np.maximum(nu - 1, 1)).mean()), 4
                    ),
                }
        out["sec"] = round(time.time() - t0)
        json.dump(out, open("logs/fable_depth_probe.json", "w"), indent=1)
say("done")
print(json.dumps(out, indent=1))
