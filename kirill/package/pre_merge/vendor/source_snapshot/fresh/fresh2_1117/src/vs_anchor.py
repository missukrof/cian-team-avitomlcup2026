# vs_anchor.py SUB ... : on test (no future feeds), mean within-feed z gap  z(anchorA) - z(SUB)  for cold (ist2 n==0) / warm rows, by days since train end
import numpy as np, sys

W = "work/fresh_1113"
D = W + "/data"
K = np.load(f"{D}/feat/test_v1_K.npy")
ft = K[:, 0]
st = np.r_[0, np.flatnonzero(np.diff(ft)) + 1]
cnt = np.diff(np.r_[st, len(ft)])
inv = np.repeat(np.arange(len(st)), cnt)


def z(x):
    x = np.asarray(x, np.float64)
    mu = np.add.reduceat(x, st) / cnt
    d = x - mu[inv]
    sd = np.sqrt(np.add.reduceat(d * d, st) / cnt)
    return d / (sd[inv] + 1e-12)


hasf = np.load(f"{D}/leak/test_hasf.npy")[ft].astype(bool)
cold = np.asarray(np.load(f"{D}/feat/test_ist2.npy", mmap_mode="r")[:, 0]) == 0
ts = np.load(f"{D}/test/ts.npy").astype(np.int64)
day = ((ts + 3 * 3600) // 86400)[ft]
day = day - day.min()
zA = z(np.load(f"{D}/feat/test_score_anchorA.npy"))
ok = ~hasf
for nm in sys.argv[1:]:
    zb = z(
        np.load(
            f"{W}/subs/{nm}_test.npy"
            if nm.startswith("sub_")
            else f"work/fresh2_1117/subs/{nm}_test.npy"
        )
    )
    d = zA - zb
    out = (
        f"{nm:12s} corr {np.corrcoef(zA[ok], zb[ok])[0, 1]:.4f} | A-mine cold {d[ok & cold].mean():+.3f} warm {d[ok & ~cold].mean():+.3f} | by test day cold:"
        + " ".join(f"{d[ok & cold & (day == k)].mean():+.3f}" for k in np.unique(day))
    )
    print(out, flush=True)
print(
    "cold share by test day:",
    " ".join(f"{cold[ok & (day == k)].mean():.3f}" for k in np.unique(day)),
)
