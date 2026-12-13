"""Sensitivity of nets to the split-count columns 1-2 of c_stats on val.

Variants of val rows: asis (train, own=val, future=test); nofut (col2=0); testlike (col1=0, col2=own val count x test/val feed ratio,
as in test rows: own split in col2, nothing in the future); swap (col1<->col2).
python stats_sens.py --runs night_dcn_mlm/snapshots/c3,ftval_mainc3_lr3_e1,seed102_lag/snapshots/c3
"""

import argparse
import json

import numpy as np
import torch

from train_nn_v9 import RUNS, Split, build_model, evaluate, predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    va = Split("val", True)
    te = Split("test", True)
    st0 = np.array(va.st, dtype=np.float32)
    ratio = len(te) / len(va)
    var = {"asis": st0}
    v = st0.copy()
    v[:, 2] = 0
    var["nofut"] = v
    v = st0.copy()
    v[:, 2] = st0[:, 1] * ratio
    v[:, 1] = 0
    var["testlike"] = v
    v = st0.copy()
    v[:, 1], v[:, 2] = st0[:, 2], st0[:, 1]
    var["swap"] = v
    res = {"ratio": ratio}
    for r in args.runs.split(","):
        ck = torch.load(f"{RUNS}/{r}/model.pt", map_location="cuda", weights_only=False)
        m = build_model(ck["args"]).cuda()
        m.load_state_dict(ck["state_dict"])
        m.eval()
        res[r] = {}
        for k, st in var.items():
            va.st = st
            res[r][k] = round(evaluate(va, predict(m, va, "cuda"))[0]["val_all"], 5)
        print(r, json.dumps(res[r]), flush=True)
    json.dump(res, open("logs/stats_sens.json", "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
