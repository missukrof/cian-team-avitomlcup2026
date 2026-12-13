"""Probe: where the masking InfoNCE loss goes. For each snapshot (pretrain-only pre1_mask c1, seed108_ssl_nce3 c2, seed103_ssl c3)
val feeds with >= 8 history events are masked exactly as in training (15% of events replaced by the mask token, eval mode, no span),
queries are the masked positions, keys are all history events of the batch (nce_q / nce_k, temperature 0.07, same-content keys
removed as in train_nn_v10.nce_loss). Reported per model: the training loss; softmax mass and top-1 share by band - own event,
same user at distance <= 1 / 2-4 / 5-16 / > 16 positions, other users; raw cosine between the own event and the top-1 key;
rank of the own event among other users' keys only; what the loss would be if same-user keys within w positions were removed
from the denominator (w = 1, 4, 16, all) or counted as extra positives (window loss). Writes logs/fable_mask_probe.json."""

import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

os.chdir("work/avito_claude")
sys.path.insert(0, "work/avito_claude")
torch.set_num_threads(6)
import train_nn_v10 as A

MODELS = {
    "pre1_mask_c1": "runs/pre1_mask/snapshots/c1/model.pt",
    "seed108_nce3_c2": "runs/seed108_ssl_nce3/snapshots/c2/model.pt",
    "seed103_ssl_c3": "runs/seed103_ssl/snapshots/c3/model.pt",
}
N_FEEDS, BATCH, P_MASK = 800, 16, 0.15
BANDS = ["own", "su_d1", "su_d2_4", "su_d5_16", "su_far", "other"]
WS = [1, 4, 16, 10**6]

va = A.Split("val", True)
rng = np.random.default_rng(0)
cand = np.flatnonzero(va.n_hist >= 8)
feeds = rng.choice(cand, N_FEEDS, replace=False)
feeds = feeds[np.argsort(va.n_cand[feeds], kind="stable")]

fallback = torch.load(
    MODELS["seed108_nce3_c2"], map_location="cpu", weights_only=False
)["args"]
models = {}
for name, path in MODELS.items():
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = ck["args"] if ck.get("args") else dict(fallback, nce=1.0, mlm=0.3, span=0.0)
    m = A.build_model(a)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    models[name] = m


@torch.no_grad()
def encode(m, bt, hide):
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


def lse(x):
    return torch.logsumexp(x, 1)


acc = {
    n: {
        "loss": [],
        "n_q": 0,
        "mass": {b: [] for b in BANDS},
        "top1": {b: [] for b in BANDS},
        "cos_own_top1": [],
        "cos_own_top1_err": [],
        "rank_other": [],
        "rank_all": [],
        "loss_excl": {str(w): [] for w in WS},
        "loss_win": {str(w): [] for w in WS},
        "loss_by_depth": {"d0_7": [], "d8_31": [], "d32_255": []},
    }
    for n in MODELS
}
nb_cos = []
t0 = time.time()
for s in range(0, N_FEEDS, BATCH):
    idx = feeds[s : s + BATCH]
    bt = {k: torch.from_numpy(v) for k, v in A.make_batch(va, idx, 0, rng).items()}
    hm = bt["h_mask"]
    B, H = hm.shape
    ar = torch.arange(H)[None].expand(B, H)
    bi = torch.arange(B)[:, None].expand(B, H)
    has = ~bt["h_miss"]
    mpos = (torch.from_numpy(rng.random(hm.shape)) < P_MASK) & hm
    sel, keysel = mpos & has, hm & has
    raw = F.normalize(bt["h_emb"].float(), dim=-1)
    own = (torch.cumsum(keysel.flatten().long(), 0) - 1)[sel.flatten()]
    nq = int(own.numel())
    if nq == 0:
        continue
    qb, qpos, kb, kpos = bi[sel], ar[sel], bi[keysel], ar[keysel]
    dup = (raw[sel] @ raw[keysel].T) > 0.999
    dup[torch.arange(nq), own] = False
    same_user = kb[None, :] == qb[:, None]
    dist = (kpos[None, :] - qpos[:, None]).abs()
    onehot = torch.zeros(nq, int(keysel.sum()), dtype=torch.bool)
    onehot[torch.arange(nq), own] = True
    band = {
        "own": onehot,
        "su_d1": same_user & (dist <= 1) & ~onehot,
        "su_d2_4": same_user & (dist >= 2) & (dist <= 4),
        "su_d5_16": same_user & (dist >= 5) & (dist <= 16),
        "su_far": same_user & (dist > 16),
        "other": ~same_user,
    }
    # raw cosine of a history event to its newer neighbour (reference for the whole batch)
    nb = (raw[:, 1:] * raw[:, :-1]).sum(-1)[keysel[:, 1:] & keysel[:, :-1]]
    nb_cos.append(float(nb.mean()))
    depth = qpos
    for name, m in models.items():
        xh, item_h = encode(m, bt, mpos)
        q = F.normalize(m.nce_q(xh[sel]).float(), dim=-1)
        k = F.normalize(m.nce_k(item_h[keysel]).float(), dim=-1)
        logits = (q @ k.T / 0.07).masked_fill(dup, -1e4)
        p = torch.softmax(logits, 1)
        lossq = lse(logits) - logits[torch.arange(nq), own]
        a = acc[name]
        a["loss"].append(float(lossq.mean()))
        a["n_q"] += nq
        top = logits.argmax(1)
        for b in BANDS:
            a["mass"][b].append(float((p * band[b]).sum(1).mean()))
            a["top1"][b].append(float(band[b][torch.arange(nq), top].float().mean()))
        rc = (raw[sel] * raw[keysel][top]).sum(-1)
        err = top != own
        a["cos_own_top1"].append(float(rc.mean()))
        if bool(err.any()):
            a["cos_own_top1_err"].append(float(rc[err].mean()))
        ownl = logits[torch.arange(nq), own]
        a["rank_other"] += (
            ((logits > ownl[:, None]) & band["other"]).sum(1) + 1
        ).tolist()
        a["rank_all"] += ((logits > ownl[:, None]).sum(1) + 1).tolist()
        for w in WS:
            near = same_user & (dist <= w) & ~onehot
            lg = logits.masked_fill(near, -1e4)
            a["loss_excl"][str(w)].append(
                float((lse(lg) - lg[torch.arange(nq), own]).mean())
            )
            pos = onehot | (same_user & (dist <= w) & ~dup)
            a["loss_win"][str(w)].append(
                float((lse(logits) - lse(logits.masked_fill(~pos, -1e4))).mean())
            )
        for key, lo, hi in (("d0_7", 0, 7), ("d8_31", 8, 31), ("d32_255", 32, 255)):
            sl = (depth >= lo) & (depth <= hi)
            if bool(sl.any()):
                a["loss_by_depth"][key].append(float(lossq[sl].mean()))
    print(f"{s + BATCH}/{N_FEEDS} {time.time() - t0:.0f}s", flush=True)

out = {
    "feeds": N_FEEDS,
    "batch": BATCH,
    "p_mask": P_MASK,
    "neighbour_raw_cos_mean": round(float(np.mean(nb_cos)), 3),
    "models": {},
}
for name in MODELS:
    a = acc[name]
    ro, ra = np.array(a["rank_other"]), np.array(a["rank_all"])
    out["models"][name] = {
        "queries": a["n_q"],
        "loss_train_like": round(float(np.mean(a["loss"])), 3),
        "softmax_mass": {b: round(float(np.mean(a["mass"][b])), 4) for b in BANDS},
        "top1_share": {b: round(float(np.mean(a["top1"][b])), 4) for b in BANDS},
        "raw_cos_own_vs_top1": round(float(np.mean(a["cos_own_top1"])), 3),
        "raw_cos_own_vs_top1_when_wrong": round(
            float(np.mean(a["cos_own_top1_err"])), 3
        ),
        "own_rank_median_all_keys": float(np.median(ra)),
        "own_rank_median_other_users_only": float(np.median(ro)),
        "own_mrr_all": round(float((1.0 / ra).mean()), 4),
        "own_mrr_other_users_only": round(float((1.0 / ro).mean()), 4),
        "loss_excluding_same_user_within_w": {
            w: round(float(np.mean(v)), 3) for w, v in a["loss_excl"].items()
        },
        "loss_window_positives_within_w": {
            w: round(float(np.mean(v)), 3) for w, v in a["loss_win"].items()
        },
        "loss_by_mask_depth": {
            k: round(float(np.mean(v)), 3) for k, v in a["loss_by_depth"].items()
        },
    }
out["sec"] = round(time.time() - t0)
json.dump(out, open("logs/fable_mask_probe.json", "w"), indent=1)
print(json.dumps(out, indent=1))
