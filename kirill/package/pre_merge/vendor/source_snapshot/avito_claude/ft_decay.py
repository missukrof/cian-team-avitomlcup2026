"""Does the val fine-tuning gain hold further in time? Fit on the first quarter of val by time, score the later quarters,
report NDCG gain per quarter against the source net (no later-feed correction).

python ft_decay.py --src night_dcn_mlm/snapshots/c3 --lr 3e-5 --out logs/ft_decay_mainc3.json
"""

import argparse
import json

import numpy as np
import torch

import finetune5 as F5
from train_nn_v9 import RUNS, Split, build_model, predict
from train_nn import ndcg_feed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--out", required=True)
    a2 = ap.parse_args()
    args = argparse.Namespace(
        lr=a2.lr, epochs=1, batch=32, params="all", bce=0.0, frac=1.0, no_dropout=False
    )
    torch.backends.cuda.matmul.allow_tf32 = True
    ck = torch.load(
        f"{RUNS}/{a2.src}/model.pt", map_location="cuda", weights_only=False
    )
    model = build_model(ck["args"]).cuda()
    model.load_state_dict(ck["state_dict"])
    model.eval()
    va = Split("val", ck["args"].get("stats", False))
    ts = np.asarray(va.a["timestamp"])
    q = np.quantile(ts, [0.25, 0.5, 0.75])
    quart = np.searchsorted(q, ts, side="right")
    y = np.asarray(va.a["c_y"]).astype(np.float64)

    def nd(s, feeds):
        return np.array(
            [
                ndcg_feed(
                    s[va.c_off[i] : va.c_off[i + 1]], y[va.c_off[i] : va.c_off[i + 1]]
                )
                for i in feeds
            ]
        )

    base = predict(model, va, "cuda")
    res = {"src": a2.src, "lr": a2.lr, "quarters": {}}
    for seed in (1, 2):
        m = F5.tune(
            model,
            va,
            np.flatnonzero(quart == 0),
            None,
            np.zeros(0, np.int64),
            args,
            seed,
        )
        s = predict(m, va, "cuda")
        for k in (1, 2, 3):
            f = np.flatnonzero(quart == k)
            d = nd(s, f) - nd(base, f)
            res["quarters"].setdefault(str(k), []).append(
                {
                    "gain": round(float(d.mean()), 5),
                    "se": round(float(d.std() / np.sqrt(len(d))), 5),
                }
            )
        print(json.dumps(res), flush=True)
    json.dump(res, open(a2.out, "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
