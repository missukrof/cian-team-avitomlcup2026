# ev5.py [--base RUN] run1 run2 ... : val NDCG (c+0.25p) clean / d1 / d2 for best (and ema); with --base also z-blend with base and feed-level rank correlation
import numpy as np, sys, os

sys.path.insert(0, "work/fresh_1113/src")
from nn import ndcg_np

D = "work/fresh_1113/data"
M = np.load(f"{D}/val/M.npy").astype(np.int64)
N = len(M)
fx = np.repeat(np.arange(N), M)
y = np.load(f"{D}/val/c_target.npy").astype(np.float64)
clean = np.load(f"{D}/feat/val_clean_feed_mask.npy")
ts = np.load(f"{D}/val/ts.npy").astype(np.int64)
day = (ts + 3 * 3600) // 86400
d2 = day > day.min() + 1
st = np.r_[0, np.cumsum(M)[:-1]]


def fz(x):
    mu = np.add.reduceat(x, st) / M
    d = x - mu[fx]
    sd = np.sqrt(np.add.reduceat(d * d, st) / M)
    return d / (sd[fx] + 1e-6)


def line(sc):
    n = ndcg_np(sc, y, fx)
    return f"clean {n[clean].mean():.5f} d1 {n[clean & ~d2].mean():.5f} d2 {n[clean & d2].mean():.5f}"


def RD(n):
    for r in [
        "work/fresh5_1118/runs",
        "work/fresh4_1118/runs",
        "work/fresh3_1117/runs",
        "work/fresh2_1117/runs",
        "work/fresh_1113/runs",
    ]:
        if os.path.isdir(f"{r}/{n}"):
            return f"{r}/{n}"


def load(rn):
    if "+" in rn:
        return fz(sum(load(r) for r in rn.split("+")))
    name, tag = (rn.split(":") + ["best"])[:2]
    P = np.load(f"{RD(name)}/val_pred_{tag}.npy").astype(np.float64)
    return fz(P[:, 0] + 0.25 * P[:, 1])


if __name__ == "__main__":
    a = sys.argv[1:]
    base = None
    zA = fz(
        np.load(
            "work/avito_claude/research_claude/lastfeed/u4749_s42_h47w3_h49w3_val_corr.npy"
        ).astype(np.float64)
    )
    if a[0] == "--base":
        base = [load(r) for r in a[1].split(",")]
        a = a[2:]
    for r in a:
        try:
            z = load(r)
        except Exception as e:
            print(r, "missing", e)
            continue
        rs_ = r if len(r) < 29 else r[:12] + ".." + r[-14:]
        s = f"{rs_:28s} {line(z)} cA {np.mean((zA * z)[clean[fx]]):.4f}"
        if base is not None:
            for zb in base:
                s += f" | corr {np.mean((zb * z)[clean[fx]]):.4f} blend {line(zb + z)[:13]}"
        print(s, flush=True)
