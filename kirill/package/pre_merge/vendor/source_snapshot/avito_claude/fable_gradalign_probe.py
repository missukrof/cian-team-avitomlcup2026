"""Probe without training: (1) is the "which of my own neighbouring events was masked" part of the InfoNCE learnable at all -
for queries with a same-sequence neighbour at distance 1, share of pairs where the trained model scores the own event above
the neighbour, by raw cosine between the two; (2) gradient alignment (Du et al. 2018 style): on labelled val batches the
gradient of the ranking loss (listwise, eval-mode scores) and the gradients of the SSL components over the SHARED encoder
parameters (everything except the nce / mlm / ranking heads, position bias, mask token) - cosine of each component with the
ranking gradient, and the consistency of each component across batches (mean pairwise cosine of its normalised per-batch
gradients: a component whose gradient points the same way batch after batch carries signal, one that does not is noise).
Components: full InfoNCE (train_nn_v10), excl4 (same-sequence keys within 4 positions dropped), win4 (they count as positives),
near = full - excl4 (the neighbour part), InfoNCE restricted to queries at mask depth 0-7 / 8-31 / 32-255, MLM (cat + et + emb).
Models: seed108_ssl_nce3 c2 and pre1_mask c1 (args of seed108 with nce 1.0). 12 val batches of 16 feeds (history >= 8),
mask 15% as in training, eval mode. CPU 6 threads. Writes logs/fable_gradalign_probe.json."""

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
    "seed108_nce3_c2": "runs/seed108_ssl_nce3/snapshots/c2/model.pt",
    "pre1_mask_c1": "runs/pre1_mask/snapshots/c1/model.pt",
}
N_BATCH, BATCH, P_MASK, W = 12, 16, 0.15, 4
HEAD_PREFIX = (
    "nce_q",
    "nce_k",
    "mlm_cat",
    "mlm_et",
    "mlm_emb",
    "head",
    "aux_head",
    "pos_bias",
    "hmask",
)
COMPS = ["rank", "full", "excl4", "win4", "near", "d0_7", "d8_31", "d32_255", "mlm"]

va = A.Split("val", True)
rng = np.random.default_rng(1)
cand = np.flatnonzero(va.n_hist >= 8)
feeds = rng.choice(cand, N_BATCH * BATCH, replace=False)
fallback = torch.load(
    MODELS["seed108_nce3_c2"], map_location="cpu", weights_only=False
)["args"]


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = ck["args"] if ck.get("args") else dict(fallback, nce=1.0, mlm=0.3, span=0.0)
    m = A.build_model(a)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m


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


def grad_vec(loss, params):
    g = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return torch.cat(
        [
            (gi if gi is not None else torch.zeros_like(p)).flatten()
            for gi, p in zip(g, params)
        ]
    )


out = {"batches": N_BATCH, "batch": BATCH, "p_mask": P_MASK, "w": W, "models": {}}
t0 = time.time()
for name, path in MODELS.items():
    m = load(path)
    params = [p for n, p in m.named_parameters() if not n.startswith(HEAD_PREFIX)]
    n_shared = sum(p.numel() for p in params)
    cos_rank = {c: [] for c in COMPS}
    norms = {c: [] for c in COMPS}
    sum_unit = {c: None for c in COMPS}
    pair = {
        "n": 0,
        "own_above": 0,
        "by_cos": {"lt0.8": [0, 0], "0.8_0.95": [0, 0], "ge0.95": [0, 0]},
    }
    for b in range(N_BATCH):
        idx = feeds[b * BATCH : (b + 1) * BATCH]
        bt = {k: torch.from_numpy(v) for k, v in A.make_batch(va, idx, 0, rng).items()}
        hm = bt["h_mask"]
        B, H = hm.shape
        # ranking gradient (eval-mode scores, unmasked history, labels of val)
        s = m(bt)
        l_rank = A.listwise_loss(s, bt["c_y"], bt["c_mask"])
        g = {"rank": grad_vec(l_rank, params)}
        del s, l_rank
        # SSL components on one masked forward
        mpos = (torch.from_numpy(rng.random(hm.shape)) < P_MASK) & hm
        has = ~bt["h_miss"]
        sel, keysel = mpos & has, hm & has
        xh, item_h = encode(m, bt, mpos)
        q = F.normalize(m.nce_q(xh[sel]).float(), dim=-1)
        k = F.normalize(m.nce_k(item_h[keysel]).float(), dim=-1)
        raw = F.normalize(bt["h_emb"].float(), dim=-1)
        own = (torch.cumsum(keysel.flatten().long(), 0) - 1)[sel.flatten()]
        nq = len(own)
        dup = (raw[sel] @ raw[keysel].T) > 0.999
        dup[torch.arange(nq), own] = False
        ar = torch.arange(H)[None].expand(B, H)
        bi = torch.arange(B)[:, None].expand(B, H)
        qb, qpos, kb, kpos = bi[sel], ar[sel], bi[keysel], ar[keysel]
        same = kb[None, :] == qb[:, None]
        dist = (kpos[None, :] - qpos[:, None]).abs()
        onehot = torch.zeros(nq, int(keysel.sum()), dtype=torch.bool)
        onehot[torch.arange(nq), own] = True
        logits = (q @ k.T / 0.07).masked_fill(dup, -1e4)
        lq = torch.logsumexp(logits, 1) - logits[torch.arange(nq), own]
        near = same & (dist <= W) & ~onehot
        lg_ex = logits.masked_fill(near, -1e4)
        l_full = lq.mean()
        l_excl = (torch.logsumexp(lg_ex, 1) - lg_ex[torch.arange(nq), own]).mean()
        posw = onehot | (same & (dist <= W) & ~dup)
        l_win = (
            torch.logsumexp(logits, 1)
            - torch.logsumexp(logits.masked_fill(~posw, -1e4), 1)
        ).mean()
        losses = {"full": l_full, "excl4": l_excl, "win4": l_win}
        for key, lo, hi in (("d0_7", 0, 7), ("d8_31", 8, 31), ("d32_255", 32, 255)):
            sl = (qpos >= lo) & (qpos <= hi)
            losses[key] = lq[sl].mean() if bool(sl.any()) else None
        w = mpos.float()
        n = w.sum().clamp(min=1.0)
        ce_cat = F.cross_entropy(
            m.mlm_cat(xh).flatten(0, 1),
            bt["h_cat"].clamp(0, 63).flatten(),
            reduction="none",
        )
        ce_et = F.cross_entropy(
            m.mlm_et(xh).flatten(0, 1),
            bt["h_et"].clamp(0, 15).flatten(),
            reduction="none",
        )
        cosm = (F.normalize(m.mlm_emb(xh), dim=-1) * raw).sum(-1)
        we = w * has.float()
        losses["mlm"] = ((ce_cat + ce_et).view_as(w) * w).sum() / n + (
            (1 - cosm) * we
        ).sum() / we.sum().clamp(min=1.0)
        for c, l in losses.items():
            if l is not None:
                g[c] = grad_vec(l, params)
        if "full" in g and "excl4" in g:
            g["near"] = g["full"] - g["excl4"]
        gr = g["rank"]
        grn = gr.norm()
        for c in COMPS:
            if c not in g:
                continue
            v = g[c]
            vn = v.norm()
            norms[c].append(float(vn))
            cos_rank[c].append(float((v @ gr) / (vn * grn + 1e-12)))
            u = v / (vn + 1e-12)
            sum_unit[c] = u.clone() if sum_unit[c] is None else sum_unit[c] + u
        # learnability of the neighbour choice: own vs neighbour at distance 1 (same sequence), by raw cosine of the pair
        with torch.no_grad():
            d1 = same & (dist == 1)
            has_nb = d1.any(1)
            if bool(has_nb.any()):
                nb_logit = logits.masked_fill(~d1, -1e9).max(1).values
                nb_idx = logits.masked_fill(~d1, -1e9).argmax(1)
                ownl = logits[torch.arange(nq), own]
                rc = (raw[sel] * raw[keysel][nb_idx]).sum(-1)
                for i in torch.nonzero(has_nb).flatten().tolist():
                    key = (
                        "lt0.8"
                        if rc[i] < 0.8
                        else ("0.8_0.95" if rc[i] < 0.95 else "ge0.95")
                    )
                    pair["n"] += 1
                    pair["by_cos"][key][0] += 1
                    if ownl[i] > nb_logit[i]:
                        pair["own_above"] += 1
                        pair["by_cos"][key][1] += 1
        del g, xh, item_h, logits, lq, lg_ex
        print(f"{name} batch {b + 1}/{N_BATCH} {time.time() - t0:.0f}s", flush=True)
    res = {
        "shared_params": n_shared,
        "cos_with_rank_grad": {},
        "consistency_across_batches": {},
        "grad_norm_mean": {},
    }
    for c in COMPS:
        if not cos_rank[c]:
            continue
        a = np.array(cos_rank[c])
        res["cos_with_rank_grad"][c] = {
            "mean": round(float(a.mean()), 4),
            "se": round(float(a.std(ddof=1) / np.sqrt(len(a))), 4),
            "n": len(a),
        }
        nb = len(cos_rank[c])
        s2 = float(sum_unit[c] @ sum_unit[c])
        res["consistency_across_batches"][c] = (
            round((s2 - nb) / (nb * (nb - 1)), 4) if nb > 1 else None
        )
        res["grad_norm_mean"][c] = round(float(np.mean(norms[c])), 5)
    res["own_vs_neighbour1"] = {
        "pairs": pair["n"],
        "own_above_share": round(pair["own_above"] / max(1, pair["n"]), 4),
        "by_raw_cos": {
            k: {"pairs": v[0], "own_above_share": round(v[1] / max(1, v[0]), 4)}
            for k, v in pair["by_cos"].items()
        },
    }
    out["models"][name] = res
out["sec"] = round(time.time() - t0)
json.dump(out, open("logs/fable_gradalign_probe.json", "w"), indent=1)
print(json.dumps(out, indent=1))
