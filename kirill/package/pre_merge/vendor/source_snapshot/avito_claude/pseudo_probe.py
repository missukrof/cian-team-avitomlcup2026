"""Probe: does self-training on pseudo-labels of the unlabeled target feeds help on top of val fine-tuning?

Simulated on val: fit = early half (true labels) + late half with soft pseudo-labels from a teacher whose late-half
scores are out-of-fold (teacher models were tuned on the early half only); evaluate on the late half.
Teacher = within-feed z-mean of the given OOF runs; soft label = softmax(z / T) per feed.

python pseudo_probe.py --src night_dcn_mlm/snapshots/c3 --teacher ftval_mainc3_lr3_e1,ftval_mainc3_lr3_e1_s1,ftval_s102c3_lr3_e1 --T 0.5 --w 1.0
"""

import argparse
import copy
import json

import numpy as np
import torch

from finetune5 import tune
from train_nn_v9 import RUNS, Split, build_model, ndcg_feed, predict


def zfeed(sp, s):
    out = np.empty_like(s, dtype=np.float64)
    for i in range(len(sp)):
        a, b = sp.c_off[i], sp.c_off[i + 1]
        x = s[a:b].astype(np.float64)
        out[a:b] = (x - x.mean()) / (x.std() + 1e-9)
    return out


def soft(sp, z, T):
    y = np.empty_like(z, dtype=np.float32)
    for i in range(len(sp)):
        a, b = sp.c_off[i], sp.c_off[i + 1]
        e = np.exp((z[a:b] - z[a:b].max()) / T)
        y[a:b] = e / e.sum()
    return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--T", type=float, default=0.5)
    ap.add_argument(
        "--hard-k",
        type=int,
        default=0,
        help="if >0: top-k of the teacher per feed as positives instead of soft labels",
    )
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    ck = torch.load(
        f"{RUNS}/{args.src}/model.pt", map_location="cuda", weights_only=False
    )
    a = ck["args"]
    model = build_model(a).cuda()
    model.load_state_dict(ck["state_dict"])
    model.eval()
    va = Split("val", a.get("stats", False))
    y = np.asarray(va.a["c_y"]).astype(np.float64)
    vts = np.asarray(va.a["timestamp"])
    early, late = (
        np.flatnonzero(vts < np.median(vts)),
        np.flatnonzero(vts >= np.median(vts)),
    )

    z = np.mean(
        [
            zfeed(va, np.load(f"{RUNS}/{r}/val_scores.npy"))
            for r in args.teacher.split(",")
        ],
        0,
    )
    if args.hard_k:
        pl = np.zeros(len(z), np.float32)
        for i in range(len(va)):
            s, e = va.c_off[i], va.c_off[i + 1]
            pl[s + np.argsort(-z[s:e])[: args.hard_k]] = 1.0
    else:
        pl = soft(va, z, args.T)
    yl = np.asarray(va.a["c_y"]).astype(np.float32).copy()
    for f in late:
        yl[va.c_off[f] : va.c_off[f + 1]] = pl[va.c_off[f] : va.c_off[f + 1]]
    vp = copy.copy(va)
    vp.a = dict(va.a)
    vp.a["c_y"] = yl

    targs = argparse.Namespace(
        lr=args.lr,
        epochs=args.epochs,
        batch=32,
        params="all",
        bce=0.0,
        frac=1.0,
        no_dropout=False,
    )

    def late_ndcg(s):
        return np.array(
            [
                ndcg_feed(
                    s[va.c_off[f] : va.c_off[f + 1]], y[va.c_off[f] : va.c_off[f + 1]]
                )
                for f in late
            ]
        )

    res = {"args": vars(args)}
    res["teacher_late"] = float(late_ndcg(z).mean())
    m = tune(model, va, early, None, None, targs, 1 + 10 * args.seed)
    plain = predict(m, va, "cuda")
    del m
    m = tune(model, vp, np.arange(len(va)), None, None, targs, 1 + 10 * args.seed)
    stud = predict(m, va, "cuda")
    del m
    a_, b_ = late_ndcg(plain), late_ndcg(stud)
    res["plain_late"], res["student_late"] = float(a_.mean()), float(b_.mean())
    d = b_ - a_
    res["gain"], res["se"] = float(d.mean()), float(d.std() / np.sqrt(len(d)))
    zt = z.copy()
    for name, s in (("plain", plain), ("student", stud)):
        mix = (2 * z + zfeed(va, s)) / 3
        res[f"teacher_plus_{name}_late"] = float(late_ndcg(mix).mean())
    np.save(args.out.replace(".json", "_student.npy"), stud)
    print(json.dumps(res), flush=True)
    json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
