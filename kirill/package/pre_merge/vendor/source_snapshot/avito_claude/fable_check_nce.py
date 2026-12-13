"""CPU checks of fable_train_nn_v11.py nce_excl / nce_win (4 threads, no GPU). Model: seed108_ssl_nce3 c2 weights.
1. nce_excl 0, nce_win 0: scores, InfoNCE, MLM of a training forward bitwise equal to train_nn_v10.py (3 val batches of 8).
2. Controlled mask (15% of events, eval-mode encoding as in fable_mask_probe.py): nce_loss with nce_excl 4 / nce_win 4 equals
   an independent computation of the same formulas (abs diff < 1e-4), nce_excl 4 >= v10 loss is not required (keys removed),
   nce_win 4 <= v10 loss (positives are a superset); gradients finite.
3. cut 1.0 + cut_set + nce_excl 4 on a val batch: finite loss and gradient (both masks combine).
4. Trainer dry run (fable_overnight3.py --device cpu --pretrain 4 --cycles 0, AV_RUNS=work/tmp/avito_claude/fable_runs):
   --nce-excl 4 and --nce-win 4 run to pretrain_done, config.json / snapshot args carry the keys, nce values finite.
Writes logs/fable_check_nce.json."""

import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

os.chdir("work/avito_claude")
sys.path.insert(0, "work/avito_claude")
torch.set_num_threads(4)
import train_nn_v10 as A
import fable_train_nn_v11 as B

SRC = "runs/seed108_ssl_nce3/snapshots/c2/model.pt"
W = 4
ck = torch.load(SRC, map_location="cpu", weights_only=False)
cfg = dict(ck["args"])
out = {"src": SRC, "w": W}
va = A.Split("val", True)
rng = np.random.default_rng(0)
batches = []
for _ in range(3):
    idx = rng.choice(len(va), 8, replace=False)
    batches.append(
        {k: torch.from_numpy(v) for k, v in A.make_batch(va, idx, 0, rng).items()}
    )
t0 = time.time()


def build(mod, extra, train=True):
    m = mod.build_model({**cfg, **extra})
    m.load_state_dict(ck["state_dict"])
    m.train(train)
    return m


def fwd(m, bt, seed):
    torch.manual_seed(seed)
    s = m(bt)
    return s.detach(), m.last_nce.detach(), m.last_mlm.detach()


# 1. off == v10
eq = []
for i, bt in enumerate(batches):
    sa = fwd(build(A, {}), bt, 10 + i)
    sb = fwd(build(B, {"nce_excl": 0, "nce_win": 0}), bt, 10 + i)
    eq.append([bool(torch.equal(x, y)) for x, y in zip(sa, sb)])
out["off_vs_v10_bitwise"] = eq


# 2. controlled mask, independent reference
@torch.no_grad()
def encode(m, bt, hide):
    feats = m.fnorm(A.numeric_features(bt))
    cm, hm = bt["c_mask"], bt["h_mask"]
    Bn, N = cm.shape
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
    valid = torch.cat([torch.ones(Bn, 1, dtype=torch.bool), hm, cm], 1)
    mask = valid[:, None, None, :]
    for layer in m.layers:
        x = layer(x, mask)
    return m.out_norm(x[:, 1 : 1 + H]), item_h


def reference(m, bt, mpos, w, mode):
    has = ~bt["h_miss"]
    sel, keysel = mpos & has, bt["h_mask"] & has
    xh, item_h = encode(m, bt, mpos)
    q = F.normalize(m.nce_q(xh[sel]).float(), dim=-1)
    k = F.normalize(m.nce_k(item_h[keysel]).float(), dim=-1)
    raw = F.normalize(bt["h_emb"].float(), dim=-1)
    own = (torch.cumsum(keysel.flatten().long(), 0) - 1)[sel.flatten()]
    nq = len(own)
    dup = (raw[sel] @ raw[keysel].T) > 0.999
    dup[torch.arange(nq), own] = False
    Bn, H = bt["h_mask"].shape
    ar = torch.arange(H)[None].expand(Bn, H)
    bi = torch.arange(Bn)[:, None].expand(Bn, H)
    same = bi[keysel][None, :] == bi[sel][:, None]
    dist = (ar[keysel][None, :] - ar[sel][:, None]).abs()
    onehot = torch.zeros(nq, int(keysel.sum()), dtype=torch.bool)
    onehot[torch.arange(nq), own] = True
    logits = (q @ k.T / 0.07).masked_fill(dup, -1e4)
    if mode == "off":
        return float(F.cross_entropy(logits, own))
    near = same & (dist <= w) & ~onehot
    if mode == "excl":
        lg = logits.masked_fill(near, -1e4)
        return float(F.cross_entropy(lg, own))
    pos = onehot | (same & (dist <= w) & ~dup)
    return float(
        (
            torch.logsumexp(logits, 1)
            - torch.logsumexp(logits.masked_fill(~pos, -1e4), 1)
        ).mean()
    )


chk = []
for i, bt in enumerate(batches):
    hm = bt["h_mask"]
    mpos = (torch.from_numpy(rng.random(hm.shape)) < 0.15) & hm
    row = {}
    for mode, extra in (
        ("off", {}),
        ("excl", {"nce_excl": W}),
        ("win", {"nce_win": W}),
    ):
        m = build(B, extra, train=False)
        xh, item_h = encode(m, bt, mpos)
        xh = xh.clone().requires_grad_(True)
        loss = m.nce_loss(xh, item_h, mpos, bt)
        loss.backward()
        row[mode] = {
            "model": round(float(loss), 5),
            "reference": round(reference(m, bt, mpos, W, mode), 5),
            "grad_finite": bool(torch.isfinite(xh.grad).all()),
        }
        row[mode]["match"] = abs(row[mode]["model"] - row[mode]["reference"]) < 1e-4
    row["win_le_off"] = row["win"]["model"] <= row["off"]["model"] + 1e-6
    chk.append(row)
out["controlled_mask"] = chk

# 3. cut_set + nce_excl together
m = build(B, {"cut": 1.0, "cut_set": True, "nce_excl": W})
torch.manual_seed(5)
s = m(batches[0])
l = m.last_nce
(l + s.sum() * 0.0).backward()
out["cut_set_plus_excl"] = {
    "nce": round(float(l), 5),
    "finite": bool(torch.isfinite(l)),
    "grad_finite": all(
        bool(torch.isfinite(p.grad).all()) for p in m.parameters() if p.grad is not None
    ),
}
out["model_sec"] = round(time.time() - t0, 1)

# 4. trainer dry run
RUNS = "work/tmp/avito_claude/fable_runs"
shutil.rmtree(RUNS, ignore_errors=True)
os.makedirs(RUNS, exist_ok=True)
env = {**os.environ, "AV_RUNS": RUNS, "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
PY = "/opt/conda/bin/python"
BASE = [
    PY,
    "fable_overnight3.py",
    "--device",
    "cpu",
    "--cycles",
    "0",
    "--micro",
    "2",
    "--accum",
    "1",
    "--maxc",
    "64",
    "--workers",
    "0",
    "--warmup",
    "1",
    "--amp",
    "bf16",
    "--local-only",
    "--train-stats",
    "c_stats_lag.npy",
    "--nce",
    "0.3",
    "--mlm",
    "0.3",
    "--span",
    "0.5",
    "--ssl-extra",
    "val,test",
    "--ssl-every",
    "4",
    "--pretrain",
    "4",
    "--pretrain-every",
    "2",
    "--pretrain-nce",
    "1.0",
    "--pretrain-cut",
    "0",
    "--eval-every",
    "2",
    "--ckpt-every",
    "2",
    "--seed",
    "7",
]


def run(name, extra):
    t = time.time()
    p = subprocess.run(
        BASE + ["--run", name] + extra,
        env=env,
        capture_output=True,
        text=True,
        timeout=3600,
    )
    ev = (
        [json.loads(l) for l in open(f"{RUNS}/{name}/train.jsonl")]
        if os.path.exists(f"{RUNS}/{name}/train.jsonl")
        else []
    )
    r = {
        "rc": p.returncode,
        "sec": round(time.time() - t, 1),
        "events": [e["event"] for e in ev],
        "nce": [e.get("nce") for e in ev if e["event"] == "pretrain"],
        "stderr_tail": p.stderr[-1500:] if p.returncode else "",
    }
    if os.path.exists(f"{RUNS}/{name}/config.json"):
        c = json.load(open(f"{RUNS}/{name}/config.json"))
        r["config_keys"] = {k: c.get(k) for k in ("nce_excl", "nce_win")}
    sp = f"{RUNS}/{name}/snapshots/p2/model.pt"
    if os.path.exists(sp):
        a = torch.load(sp, map_location="cpu", weights_only=False)["args"]
        r["snapshot_args"] = {k: a.get(k) for k in ("nce_excl", "nce_win")}
    return r


out["dry_run_excl"] = run("fable_smoke_excl", ["--nce-excl", str(W)])
out["dry_run_win"] = run("fable_smoke_win", ["--nce-win", str(W)])
shutil.rmtree(RUNS, ignore_errors=True)
out["ok"] = (
    all(all(e) for e in eq)
    and all(
        r[m]["match"] and r[m]["grad_finite"]
        for r in chk
        for m in ("off", "excl", "win")
    )
    and all(r["win_le_off"] for r in chk)
    and out["cut_set_plus_excl"]["finite"]
    and out["cut_set_plus_excl"]["grad_finite"]
    and out["dry_run_excl"]["rc"] == 0
    and out["dry_run_win"]["rc"] == 0
    and "pretrain_done" in out["dry_run_excl"]["events"]
    and "pretrain_done" in out["dry_run_win"]["events"]
    and out["dry_run_excl"].get("snapshot_args", {}).get("nce_excl") == W
    and out["dry_run_win"].get("snapshot_args", {}).get("nce_win") == W
)
out["sec"] = round(time.time() - t0, 1)
json.dump(out, open("logs/fable_check_nce.json", "w"), indent=1)
print(json.dumps(out, indent=1))
