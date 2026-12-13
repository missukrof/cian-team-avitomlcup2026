# Teacher for pseudo-labels (H4): equal-weight mean of raw (feed-centred) logits c+0.25p of the 36 heads of sub_v22b. No val labels used.
import numpy as np, sys, json

sys.path.insert(0, "work/fresh_1113/src")
from nn import ndcg_np

D = "work/fresh_1113/data"
R = "work/fresh_1113/runs"
O = "work/fresh2_1117/data/feat"
runs = json.loads(
    open("work/fresh_1113/logs/assemble_v22b.log").read().split("\n")[-2]
    if False
    else [
        l
        for l in open("work/fresh_1113/logs/assemble_v22b.log")
        if l.startswith('{"out"')
    ][-1]
)["runs"]
for s in ["val", "test"]:
    M = np.load(f"{D}/{s}/M.npy").astype(np.int64)
    fx = np.repeat(np.arange(len(M)), M)
    T = np.zeros(int(M.sum()))
    for rn in runs:
        n, t = rn.split(":")
        P = np.load(f"{R}/{n}/{s}_pred_{t}.npy").astype(np.float64)
        x = P[:, 0] + 0.25 * P[:, 1]
        T += x - (np.bincount(fx, x) / M)[fx]
    T /= len(runs)
    np.save(f"{O}/{s}_teacher.npy", T.astype(np.float32))
    sd = np.sqrt(np.bincount(fx, T**2) / M)
    print(
        s,
        "within-feed std of teacher logit: median",
        np.median(sd).round(3),
        flush=True,
    )
    if s == "val":
        y = np.load(f"{D}/val/c_target.npy").astype(np.float64)
        clean = np.load(f"{D}/feat/val_clean_feed_mask.npy")
        n_ = ndcg_np(T, y, fx)
        print("teacher val all", n_.mean().round(5), "clean", n_[clean].mean().round(5))
