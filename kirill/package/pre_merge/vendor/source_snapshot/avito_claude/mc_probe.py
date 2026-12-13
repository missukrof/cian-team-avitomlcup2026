"""Probe: MC-dropout test-time averaging (dropout on, K passes, mean score) vs a single eval pass, on val.
python mc_probe.py --src night_dcn_mlm/snapshots/c3 --k 8
"""

import argparse
import json

import numpy as np
import torch

from train_nn_v9 import RUNS, Split, build_model, evaluate, predict

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--k", type=int, default=8)
ap.add_argument("--out", required=True)
args = ap.parse_args()
ck = torch.load(f"{RUNS}/{args.src}/model.pt", map_location="cuda", weights_only=False)
m = build_model(ck["args"]).cuda()
m.load_state_dict(ck["state_dict"])
va = Split("val", ck["args"].get("stats", False))
base = predict(m, va, "cuda")
res = {"src": args.src, "eval": evaluate(va, base)[0]["val_all"]}
m.eval()
for mod in m.modules():
    if isinstance(mod, torch.nn.Dropout):
        mod.train()
m.eval = lambda: m  # predict() calls model.eval(); keep the dropout layers on
acc = np.zeros_like(base, dtype=np.float64)
curve = {}
for k in range(1, args.k + 1):
    torch.manual_seed(k)
    acc += predict(m, va, "cuda")
    if k in (1, 2, 4, 8, 16):
        curve[k] = evaluate(va, acc / k)[0]["val_all"]
        print(json.dumps({"k": k, "val": curve[k]}), flush=True)
res["mc"] = curve
res["mc_plus_eval"] = evaluate(va, acc / args.k + base)[0]["val_all"]
json.dump(res, open(args.out, "w"), indent=1)
print(json.dumps(res), flush=True)
