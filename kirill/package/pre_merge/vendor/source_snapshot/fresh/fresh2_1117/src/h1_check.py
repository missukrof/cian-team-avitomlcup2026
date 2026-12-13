# H1: time-local item clicks by OTHER users, read from histories of later (and earlier) val/test feeds.
import numpy as np, sys, os

sys.path.insert(0, "work/fresh_1113/src")
from nn import ndcg_np

D = "work/fresh_1113/data"
R = "work/fresh_1113/runs"
L = lambda s, n: np.load(f"{D}/{s}/{n}.npy")
S = ["val", "test"]
ts = {s: L(s, "ts").astype(np.int64) for s in S}
uid = {s: L(s, "user_id").astype(np.int64) for s in S}
M = {s: L(s, "M").astype(np.int64) for s in S}
H = {s: L(s, "H").astype(np.int64) for s in S}
fbase = {"val": 0, "test": len(ts["val"])}
# owner user code (anon -> unique per feed)
ucode = {
    s: np.where(uid[s] > 0, uid[s], 10**8 + fbase[s] + np.arange(len(uid[s])))
    for s in S
}
et = np.concatenate([L(s, "h_etype") for s in S])
es = np.concatenate([L(s, "h_esrc") for s in S])
hi = np.concatenate([L(s, "h_item_id") for s in S]).astype(np.int64)
print(
    "etype x esrc top:",
    sorted(
        [
            (int(c), int(a), int(b))
            for (a, b), c in zip(
                *np.unique(np.stack([et, es], 1), axis=0, return_counts=True)[::-1][
                    ::-1
                ][:2][::-1]
                if False
                else []
            )
        ]
    )
    if False
    else "",
)
u_, c_ = np.unique(et.astype(np.int64) * 100 + es, return_counts=True)
print("etype*100+esrc counts", dict(zip(u_.tolist(), c_.tolist())))
hidx = np.concatenate(
    [np.arange(H[s].sum()) - np.repeat(np.cumsum(H[s]) - H[s], H[s]) for s in S]
)
hts = np.concatenate([np.repeat(ts[s], H[s]) for s in S])
hu = np.concatenate([np.repeat(ucode[s], H[s]) for s in S])
uts = np.unique(np.concatenate([ts[s] for s in S]))
NT = len(uts)
print("unique ts", NT)
items = np.unique(
    np.concatenate([hi] + [L(s, "c_item_id").astype(np.int64) for s in S])
)
NI = len(items)
allu = np.unique(np.concatenate([ucode[s] for s in S]))
NU = len(allu)
yv = L("val", "c_target").astype(np.float64)
fidx = np.repeat(np.arange(len(M["val"])), M["val"])
clean = np.load(f"{D}/feat/val_clean_feed_mask.npy")
day = (ts["val"] + 3 * 3600) // 86400
d0 = day == day.min()
civ = np.searchsorted(items, L("val", "c_item_id").astype(np.int64))
ctv = np.repeat(ts["val"], M["val"])
cuv = np.searchsorted(allu, np.repeat(ucode["val"], M["val"]))


def nd(sc):
    n = ndcg_np(sc.astype(np.float64), yv, fidx)
    return f"all {n.mean():.4f} clean {n[clean].mean():.4f} d1 {n[clean & d0].mean():.4f} d2 {n[clean & ~d0].mean():.4f}"


# ensemble of a few nets
ens = np.zeros(len(yv))
k = 0


def fz(x):
    m = np.bincount(fidx, x) / M["val"]
    v = np.bincount(fidx, (x - m[fidx]) ** 2) / M["val"]
    return (x - m[fidx]) / (np.sqrt(v[fidx]) + 1e-6)


for r in ["full_ab", "full_z", "full_y", "full_u", "full_aa", "full_w"]:
    f = f"{R}/{r}/val_pred_best.npy"
    if os.path.exists(f):
        P = np.load(f).astype(np.float64)
        ens += fz(P[:, 0] + 0.25 * P[:, 1])
        k += 1
ens /= max(k, 1)
print("ensemble of", k, nd(ens))


def counts(sel, K, dts):
    e_i = np.searchsorted(items, hi[sel])
    e_t = np.searchsorted(uts, hts[sel])
    e_u = np.searchsorted(allu, hu[sel])
    k1 = np.sort(e_i * NT + e_t)
    k2 = np.sort((e_i * NU + e_u) * NT + e_t)
    out = {}
    for dt in dts:
        for side in ["after", "before"]:
            lo = ctv if side == "after" else ctv - dt
            hi_ = ctv + dt if side == "after" else ctv
            rl = np.searchsorted(uts, lo, side="right")
            rh = np.searchsorted(uts, hi_, side="right")  # ts-rank window (lo,hi]
            if side == "before":
                rh = np.searchsorted(uts, ctv, side="left")
            a = np.searchsorted(k1, civ * NT + rh, side="left") - np.searchsorted(
                k1, civ * NT + rl, side="left"
            )
            b = np.searchsorted(
                k2, (civ * NU + cuv) * NT + rh, side="left"
            ) - np.searchsorted(k2, (civ * NU + cuv) * NT + rl, side="left")
            out[(side, dt)] = a - b
    return out


for name, sel0 in [
    ("recclick", (et == 1) & (es == 1)),
    ("any", np.ones(len(et), bool)),
]:
    for K in [5, 20, 256]:
        sel = sel0 & (hidx < K)
        C = counts(sel, K, [6 * 3600, 24 * 3600, 72 * 3600])
        for (side, dt), c in C.items():
            x = np.log1p(c.astype(np.float64))
            cov = (c > 0).mean()
            print(
                f"{name} K{K} {side} {dt // 3600}h cov {cov:.4f} | alone {nd(x + 1e-9 * np.random.rand(len(x)))} | ens+0.1z {nd(ens + 0.1 * fz(x))} | ens+0.3z {nd(ens + 0.3 * fz(x))}",
                flush=True,
            )
