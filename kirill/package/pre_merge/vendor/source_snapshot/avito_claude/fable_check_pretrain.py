"""CPU checks of fable_train_nn_v11.py cut_types and fable_overnight3.py --pretrain (4 threads, no GPU).
Model (seed103_ssl c1 weights, val batches of 8 feeds, fixed seeds):
1. cut = 0 + cut_types "5,6,8": scores, InfoNCE, MLM bitwise equal to train_nn_v10.py.
2. cut = 0.5 with cut_types "" bitwise equal to cut = 0.5 without the argument; cut = 0.5 with cut_set False likewise.
2b. cut = 1.0 + cut_set on two val batches: InfoNCE finite, not above the exact-target InfoNCE of the same draw
   (positives are a superset), positives per query; loss and gradients finite.
3. cut = 1.0 / 0.5 + cut_types "5,6,8" on two val batches: every target has a listed type, hidden set is a prefix, hidden
   typed non-targets are fresher than the first target, targets per sequence, hidden share, finite loss and gradients.
Trainer (subprocess, /opt/conda/bin/python fable_overnight3.py --device cpu, AV_RUNS=work/tmp/avito_claude/fable_runs):
4. --pretrain 4 --cycles 0: events, snapshots p1 / p2, model weights after the switch == p2 state_dict, fresh optimizer.
5. --resume after the switch: no second pretraining. 6. --resume from a checkpoint in the middle of the phase (pre_step 2).
Writes logs/fable_check_pretrain.json."""

import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

os.chdir("work/avito_claude")
sys.path.insert(0, "work/avito_claude")
torch.set_num_threads(4)
import train_nn_v10 as A
import fable_train_nn_v11 as B

TYPES = "5,6,8"
ck = torch.load(
    "runs/seed103_ssl/snapshots/c1/model.pt", map_location="cpu", weights_only=False
)
cfg = dict(ck["args"])
out = {"cfg": cfg, "src": "runs/seed103_ssl/snapshots/c1/model.pt", "types": TYPES}
va = A.Split("val", True)
rng = np.random.default_rng(0)
batches = []
for _ in range(3):
    idx = rng.choice(len(va), 8, replace=False)
    batches.append(
        {k: torch.from_numpy(v) for k, v in A.make_batch(va, idx, 0, rng).items()}
    )
t0 = time.time()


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


sa = fwd(build(A, {}), batches[0], 1)
sb = fwd(build(B, {"cut": 0.0, "cut_types": TYPES}), batches[0], 1)
out["cut0_types_vs_v10_bitwise"] = [bool(torch.equal(x, y)) for x, y in zip(sa, sb)]
sc = fwd(build(B, {"cut": 0.5}), batches[1], 2)
sd = fwd(build(B, {"cut": 0.5, "cut_types": ""}), batches[1], 2)
out["cut05_emptytypes_vs_cut05_bitwise"] = [
    bool(torch.equal(x, y)) for x, y in zip(sc, sd)
]
se = fwd(build(B, {"cut": 0.5, "cut_types": TYPES}), batches[1], 2)
out["cut05_types_differs_from_cut05"] = not torch.equal(sc[1], se[1])
sf = fwd(build(B, {"cut": 0.5, "cut_set": False}), batches[1], 2)
out["cut05_noset_vs_cut05_bitwise"] = [bool(torch.equal(x, y)) for x, y in zip(sc, sf)]
setres = []
for bi, bt in enumerate(batches[1:]):
    m0 = build(B, {"cut": 1.0})
    e0 = fwd(m0, bt, 20 + bi)
    m1 = build(B, {"cut": 1.0, "cut_set": True})
    torch.manual_seed(20 + bi)
    s1 = m1(bt)
    same_draw = bool(torch.equal(m0.last_targets, m1.last_targets)) and bool(
        torch.equal(e0[2], m1.last_mlm.detach())
    )
    tg, has = m1.last_targets, ~bt["h_miss"]
    npos = (tg & has).sum(1)
    loss = (
        A.listwise_loss(s1 + m1.bias(bt["c_pos"]), bt["c_y"], bt["c_mask"])
        + 0.3 * m1.last_mlm
        + 1.0 * m1.last_nce
    )
    m1.zero_grad(set_to_none=True)
    loss.backward()
    gn = float(torch.nn.utils.clip_grad_norm_(m1.parameters(), 1e9))
    setres.append(
        {
            "same_draw_as_exact": same_draw,
            "nce_exact": float(e0[1]),
            "nce_set": float(m1.last_nce),
            "set_le_exact": float(m1.last_nce) <= float(e0[1]) + 1e-6,
            "positives_per_query_mean": round(float(npos[npos > 0].float().mean()), 2),
            "finite": bool(torch.isfinite(loss)) and bool(np.isfinite(gn)),
            "grad_norm": gn,
        }
    )
out["cut1.0_set"] = setres

tset = torch.tensor([int(x) for x in TYPES.split(",")])
for cut in (1.0, 0.5):
    m = build(B, {"cut": cut, "cut_types": TYPES})
    rows, losses = [], []
    for bi, bt in enumerate(batches[1:]):
        torch.manual_seed(10 + bi)
        s = m(bt)
        hm, et = bt["h_mask"], bt["h_et"]
        H = hm.shape[1]
        ar = torch.arange(H)[None].expand_as(hm)
        typed = hm & torch.isin(et, tset)
        tg, hid = m.last_targets, m.last_hidden
        nh, ntg, nhid = hm.sum(1), tg.sum(1), hid.sum(1)
        prefix = ((ar < nhid[:, None]) & hm) == hid
        on = prefix.all(1) & (ntg > 0)
        for b in range(len(nh)):
            r = {
                "n_hist": int(nh[b]),
                "n_typed": int(typed[b].sum()),
                "hidden": int(nhid[b]),
                "targets": int(ntg[b]),
                "targets_typed": int((tg[b] & typed[b]).sum()),
                "cut_on": bool(on[b]),
                "hidden_share": round(float(nhid[b]) / max(int(nh[b]), 1), 3),
            }
            if on[b]:
                first = int(ar[b][tg[b]].min())
                other = ar[b][typed[b] & hid[b] & ~tg[b]]
                r["hidden_typed_nontargets_fresher_than_first_target"] = (
                    bool((other < first).all()) if len(other) else True
                )
                r["first_target_depth"] = first
            rows.append(r)
        logits = s + m.bias(bt["c_pos"])
        loss = (
            A.listwise_loss(logits, bt["c_y"], bt["c_mask"])
            + 0.1 * A.masked_bce(logits, bt["c_y"], bt["c_mask"])
            + 0.3 * m.last_mlm
            + 1.0 * m.last_nce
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
    out[f"cut{cut}_types"] = {
        "sequences": len(rows),
        "cut_on": len(on),
        "cut_on_share": round(len(on) / len(rows), 3),
        "on_all_targets_typed": all(r["targets"] == r["targets_typed"] for r in on),
        "on_targets_le_16": all(r["targets"] <= 16 for r in on),
        "on_hidden_typed_nontargets_fresher": all(
            r["hidden_typed_nontargets_fresher_than_first_target"] for r in on
        ),
        "on_targets_mean": round(float(np.mean([r["targets"] for r in on])), 2)
        if on
        else None,
        "on_targets_min_max": [
            min(r["targets"] for r in on),
            max(r["targets"] for r in on),
        ]
        if on
        else None,
        "on_hidden_mean": round(float(np.mean([r["hidden"] for r in on])), 1)
        if on
        else None,
        "on_hidden_share_mean": round(
            float(np.mean([r["hidden_share"] for r in on])), 3
        )
        if on
        else None,
        "on_first_target_depth_mean": round(
            float(np.mean([r["first_target_depth"] for r in on])), 1
        )
        if on
        else None,
        "typed_share_of_history": round(
            float(sum(r["n_typed"] for r in rows))
            / max(sum(r["n_hist"] for r in rows), 1),
            3,
        ),
        "off_hidden_share_mean": round(
            float(np.mean([r["hidden_share"] for r in off])), 3
        )
        if off
        else None,
        "losses": losses,
        "rows": rows,
    }
out["model_sec"] = round(time.time() - t0, 1)

# --- trainer dry run on CPU -------------------------------------------------------------------------------------------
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
    "0.5",
    "--cut-types",
    TYPES,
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
    return {
        "rc": p.returncode,
        "sec": round(time.time() - t, 1),
        "events": [{k: v for k, v in e.items() if k != "snapshots"} for e in ev],
        "stderr_tail": p.stderr[-1500:] if p.returncode else "",
    }


r1 = run("fable_smoke_pre", [])
ckp = torch.load(
    f"{RUNS}/fable_smoke_pre/ckpt.pt", map_location="cpu", weights_only=False
)
p2 = torch.load(
    f"{RUNS}/fable_smoke_pre/snapshots/p2/model.pt",
    map_location="cpu",
    weights_only=False,
)
r1["snapshots"] = sorted(os.listdir(f"{RUNS}/fable_smoke_pre/snapshots"))
r1["model_after_switch_equals_p2"] = all(
    torch.equal(ckp["model"][k], v) for k, v in p2["state_dict"].items()
) and set(ckp["model"]) == set(p2["state_dict"])
r1["ema_after_switch_equals_p2"] = all(
    torch.equal(ckp["ema"]["module." + k], v) for k, v in p2["state_dict"].items()
)
r1["opt_state_fresh"] = len(ckp["opt"]["state"]) == 0
r1["state"] = {k: v for k, v in ckp["state"].items() if k != "snapshots"}
r1["p2_step_phase"] = [p2["step"], p2.get("phase")]
out["dry_run"] = r1

r2 = run("fable_smoke_pre", ["--resume"])
r2["no_second_pretraining"] = not any(
    e["event"] in ("pretrain_start", "pretrain")
    for e in r2["events"][len(r1["events"]) :]
)
out["dry_run_resume_after_switch"] = r2

# checkpoint in the middle of the phase: pre_step 2, pre_done False -> resume must do steps 3-4, snapshot p2, switch
shutil.copytree(f"{RUNS}/fable_smoke_pre", f"{RUNS}/fable_smoke_mid")
os.remove(f"{RUNS}/fable_smoke_mid/train.jsonl")
ckm = torch.load(
    f"{RUNS}/fable_smoke_mid/ckpt.pt", map_location="cpu", weights_only=False
)
ckm["state"]["pre_step"], ckm["state"]["pre_done"] = 2, False
torch.save(ckm, f"{RUNS}/fable_smoke_mid/ckpt.pt")
r3 = run("fable_smoke_mid", ["--resume"])
evs = [e["event"] for e in r3["events"]]
r3["resumed_pre_step"] = next(
    (e.get("pre_step") for e in r3["events"] if e["event"] == "resumed"), None
)
r3["sequence_ok"] = (
    evs[:1] == ["resumed"]
    and "pretrain_snapshot" in evs
    and "pretrain_done" in evs
    and evs[-1] == "done"
)
out["dry_run_resume_mid_phase"] = r3
out["dry_run_pretrain_log"] = [e for e in r1["events"] if e["event"] == "pretrain"]
shutil.rmtree(RUNS, ignore_errors=True)

out["ok"] = (
    all(out["cut0_types_vs_v10_bitwise"])
    and all(out["cut05_emptytypes_vs_cut05_bitwise"])
    and out["cut05_types_differs_from_cut05"]
    and all(out["cut05_noset_vs_cut05_bitwise"])
    and all(
        r["same_draw_as_exact"] and r["set_le_exact"] and r["finite"] for r in setres
    )
    and all(
        out[f"cut{c}_types"]["on_all_targets_typed"]
        and out[f"cut{c}_types"]["on_targets_le_16"]
        and out[f"cut{c}_types"]["on_hidden_typed_nontargets_fresher"]
        and all(l["finite"] for l in out[f"cut{c}_types"]["losses"])
        for c in (1.0, 0.5)
    )
    and r1["rc"] == 0
    and r1["model_after_switch_equals_p2"]
    and r1["opt_state_fresh"]
    and r1["snapshots"] == ["p1", "p2"]
    and r2["rc"] == 0
    and r2["no_second_pretraining"]
    and r3["rc"] == 0
    and r3["sequence_ok"]
)
out["sec"] = round(time.time() - t0, 1)
json.dump(out, open("logs/fable_check_pretrain.json", "w"), indent=1)
skip = {"rows", "losses", "events", "stderr_tail"}
print(
    json.dumps(
        {
            k: (
                {kk: vv for kk, vv in v.items() if kk not in skip}
                if isinstance(v, dict)
                else v
            )
            for k, v in out.items()
            if k != "cfg"
        },
        indent=1,
    )
)
for k in ("dry_run", "dry_run_resume_after_switch", "dry_run_resume_mid_phase"):
    print(k, [e["event"] for e in out[k]["events"]], out[k]["stderr_tail"][-600:])
