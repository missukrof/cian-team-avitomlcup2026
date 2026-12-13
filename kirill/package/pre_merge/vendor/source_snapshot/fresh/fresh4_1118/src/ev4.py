# fresh4: evaluate heads / equal-weight ensembles on val with predictions from several feature variants.
# usage: python ev4.py VARIANTS(comma: orig|vt|...) RUNLIST(file or comma list) [groups]
import sys, os, numpy as np

sys.path.insert(0, "work/fresh_1113/src")
from nn import ndcg_np

D = "work/fresh_1113/data"
P4 = "work/fresh4_1118/preds"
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
    return (
        n,
        f"clean {n[clean].mean():.5f} d1 {n[clean & ~d2].mean():.5f} d2 {n[clean & d2].mean():.5f}",
    )


def RD(n):
    for r in [
        "work/fresh4_1118/runs",
        "work/fresh3_1117/runs",
        "work/fresh2_1117/runs",
        "work/fresh_1113/runs",
    ]:
        if os.path.isdir(f"{r}/{n}"):
            return f"{r}/{n}"


def load(var, rn):
    name, tag = (rn.split(":") + ["best"])[:2]
    f = (
        f"{RD(name)}/val_pred_{tag}.npy"
        if var == "saved"
        else f"{P4}/{var}/val_{name}_{tag}.npy"
    )
    P = np.load(f).astype(np.float64)
    return P[:, 0] + 0.25 * P[:, 1]


if __name__ == "__main__":
    vars_ = sys.argv[1].split(",")
    rl = sys.argv[2]
    runs = (open(rl).read().strip() if os.path.exists(rl) else rl).split(",")
    groups = {
        "all": runs,
        "cd": [r for r in runs if "_cd" in r],
        "ic": [r for r in runs if "_ic" in r or "ist2c" in r],
        "full_ist2c": [r for r in runs if r.startswith("full_ist2c")],
    }
    for v in vars_:
        Z = {r: fz(load(v, r)) for r in runs}
        for g, rs in groups.items():
            if not rs:
                continue
            _, s = line(fz(sum(Z[r] for r in rs)))
            print(f"{v:6s} eq[{g:10s}] n={len(rs):2d} {s}", flush=True)
        if len(sys.argv) > 3:
            for r in runs:
                _, s = line(Z[r])
                print(f"{v:6s}   {r:22s} {s}", flush=True)
