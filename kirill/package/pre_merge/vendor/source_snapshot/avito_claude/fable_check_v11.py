"""CPU check of fable_train_nn_v11.py against train_nn_v10.py on the seed103_ssl c1 weights (4 threads, no GPU).
1. cut = 0: scores, InfoNCE and MLM losses bitwise equal to train_nn_v10.py on one val batch (micro 8, fixed seed).
2. cut = 1.0 + cut_ssl_only on a train-like forward (ssl_only False): also bitwise equal to v10.
3. cut = 0.5 / 1.0 on two val batches (micro 8): share of sequences with the cut objective, hidden share, targets per
   sequence, finiteness of the full training loss and of the gradients. Writes logs/fable_check_v11.json."""

import json
import os
import sys
import time

import numpy as np
import torch

os.chdir("work/avito_claude")
sys.path.insert(0, "work/avito_claude")
torch.set_num_threads(4)
import train_nn_v10 as A
import fable_train_nn_v11 as B

ck = torch.load(
    "runs/seed103_ssl/snapshots/c1/model.pt", map_location="cpu", weights_only=False
)
cfg = dict(ck["args"])
out = {"cfg": cfg, "src": "runs/seed103_ssl/snapshots/c1/model.pt"}
va = A.Split("val", True)
rng = np.random.default_rng(0)
batches = []
for _ in range(3):
    idx = rng.choice(len(va), 8, replace=False)
    batches.append(
        {k: torch.from_numpy(v) for k, v in A.make_batch(va, idx, 0, rng).items()}
    )


def build(mod, extra):
    m = mod.build_model({**cfg, **extra})
    m.load_state_dict(ck["state_dict"])
    m.train()
    return m


def fwd(m, bt, seed, ssl_only=False):
    torch.manual_seed(seed)
    m.ssl_only = ssl_only
    s = m(bt)
    m.ssl_only = False
    return s.detach(), m.last_nce.detach(), m.last_mlm.detach()


ma = build(A, {})
t0 = time.time()
sa = fwd(ma, batches[0], 1)
out["forward_sec_micro8"] = round(time.time() - t0, 1)
mb = build(B, {"cut": 0.0})
sb = fwd(mb, batches[0], 1)
out["cut0_bitwise_score_nce_mlm"] = [bool(torch.equal(x, y)) for x, y in zip(sa, sb)]
out["cut0_max_abs_diff"] = float((sa[0] - sb[0]).abs().max())
out["v10_nce_mlm"] = [float(sa[1]), float(sa[2])]
mc = build(B, {"cut": 1.0, "cut_ssl_only": True})
sc = fwd(mc, batches[0], 1, ssl_only=False)
out["cut1_sslonly_trainbatch_bitwise"] = [
    bool(torch.equal(x, y)) for x, y in zip(sa, sc)
]
sc2 = fwd(mc, batches[0], 1, ssl_only=True)
out["cut1_sslonly_sslbatch_differs"] = not torch.equal(sa[1], sc2[1])

for cut in (0.5, 1.0):
    m = build(B, {"cut": cut})
    rows, losses = [], []
    for bi, bt in enumerate(batches[1:]):
        torch.manual_seed(10 + bi)
        s = m(bt)
        nh = bt["h_mask"].sum(1)
        hid, tg = m.last_hidden.sum(1), m.last_targets.sum(1)
        ar = torch.arange(bt["h_mask"].shape[1])[None]
        prefix = (
            (ar < hid[:, None]) & bt["h_mask"]
        ) == m.last_hidden  # hidden set is exactly the freshest `hid` events
        on = prefix.all(1) & (tg > 0)
        for b in range(len(nh)):
            rows.append(
                {
                    "n_hist": int(nh[b]),
                    "hidden": int(hid[b]),
                    "targets": int(tg[b]),
                    "cut_on": bool(on[b]),
                    "hidden_share": round(float(hid[b]) / max(int(nh[b]), 1), 3),
                }
            )
        logits = s + m.bias(bt["c_pos"])
        loss = (
            A.listwise_loss(logits, bt["c_y"], bt["c_mask"])
            + 0.1 * A.masked_bce(logits, bt["c_y"], bt["c_mask"])
            + 0.3 * m.last_mlm
            + 0.1 * m.last_nce
        )
        m.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1e9))
        losses.append(
            {
                "loss": float(loss),
                "nce": float(m.last_nce),
                "mlm": float(m.last_mlm),
                "grad_norm": gn,
                "finite": bool(torch.isfinite(loss)) and bool(np.isfinite(gn)),
            }
        )
    on = [r for r in rows if r["cut_on"]]
    off = [r for r in rows if not r["cut_on"]]
    out[f"cut{cut}"] = {
        "sequences": len(rows),
        "cut_on": len(on),
        "cut_on_share": round(len(on) / len(rows), 3),
        "on_hidden_mean": round(float(np.mean([r["hidden"] for r in on])), 1)
        if on
        else None,
        "on_hidden_share_mean": round(
            float(np.mean([r["hidden_share"] for r in on])), 3
        )
        if on
        else None,
        "on_targets_mean": round(float(np.mean([r["targets"] for r in on])), 1)
        if on
        else None,
        "on_targets_min_max": [
            min(r["targets"] for r in on),
            max(r["targets"] for r in on),
        ]
        if on
        else None,
        "off_hidden_share_mean": round(
            float(np.mean([r["hidden_share"] for r in off])), 3
        )
        if off
        else None,
        "off_targets_mean": round(float(np.mean([r["targets"] for r in off])), 1)
        if off
        else None,
        "losses": losses,
        "rows": rows,
    }
out["expected"] = {
    "on_hidden_mean_if_long_history": "E[d + k] = 32 + 8.5 = 40.5",
    "on_targets_mean": "E[k] = 8.5 (less when d + k > n_hist)",
    "off_hidden_share": "0.15 random + span 1-8 in half of the sequences (v10 objective)",
}
out["sec"] = round(time.time() - t0, 1)
json.dump(out, open("logs/fable_check_v11.json", "w"), indent=1)
print(
    json.dumps(
        {k: v for k, v in out.items() if k not in ("cut0.5", "cut1.0")}, indent=1
    )
)
for cut in ("cut0.5", "cut1.0"):
    print(cut, json.dumps({k: v for k, v in out[cut].items() if k != "rows"}, indent=1))
