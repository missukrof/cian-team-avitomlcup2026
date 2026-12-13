# calib4.py SRC : fact/expected on val clean for cold/warm candidates by user-level quintiles: share of rare items in history (i2v tok -1),
# share of rec-clicks (etype1 esrc1) in history, H, anon. Shows whether miscalibration on cold items depends on the user.
import numpy as np, sys, os, pandas as pd

D = "work/fresh_1113/data"
M = np.load(f"{D}/val/M.npy").astype(np.int64)
H = np.load(f"{D}/val/H.npy").astype(np.int64)
N = len(M)
fx = np.repeat(np.arange(N), M)
y = np.load(f"{D}/val/c_target.npy").astype(np.float64)
clean = np.load(f"{D}/feat/val_clean_feed_mask.npy")[fx].astype(bool)
I = np.load(f"{D}/feat/val_ist2.npy").astype(np.float64)
cold = I[:, 0] == 0
ctok = np.load(f"{D}/i2v/val_ctok.npy")
crare = ctok < 0
tok = np.load(f"{D}/i2v/val_tok.npy")
et = np.load(f"{D}/val/h_etype.npy")
es = np.load(f"{D}/val/h_esrc.npy")
ho = np.r_[0, np.cumsum(H)]
hidx = np.arange(ho[-1]) - np.repeat(ho[:-1], H)
hf = np.repeat(np.arange(N), H)


def frac(mask, lim):
    m = hidx < lim
    return np.bincount(hf[m], mask[m].astype(float), minlength=N) / np.maximum(
        np.bincount(hf[m], minlength=N), 1
    )


U = {
    "rare50": frac(tok < 0, 50),
    "rare256": frac(tok < 0, 256),
    "rec50": frac((et == 1) & (es == 1), 50),
    "H": H.astype(float),
}
uid = np.load(f"{D}/val/user_id.npy")
print(
    "tok len ok",
    len(tok) == ho[-1],
    "anon",
    np.mean(uid == 0),
    "cand rare",
    crare.mean(),
    "cold",
    cold.mean(),
    flush=True,
)
npos = np.bincount(fx, y)
st = np.r_[0, np.cumsum(M)[:-1]]


def sc(a):
    if a.startswith("sub:"):
        return np.load(f"work/fresh2_1117/subs/{a[4:]}_val.npy").astype(np.float64)
    r, t = (a.split(":") + ["best"])[:2]
    for root in [
        "work/fresh3_1117/runs",
        "work/fresh2_1117/runs",
        "work/fresh_1113/runs",
    ]:
        if os.path.isdir(f"{root}/{r}"):
            break
    P = np.load(f"{root}/{r}/val_pred_{t}.npy").astype(np.float64)
    return P[:, 0] + 0.25 * P[:, 1]


for a in sys.argv[1:]:
    s = sc(a)
    mx = np.maximum.reduceat(s, st)[fx]
    e = np.exp(s - mx)
    p = e / np.bincount(fx, e)[fx] * npos[fx]
    r_ = lambda m: y[m & clean].sum() / max(p[m & clean].sum(), 1e-9)
    print(
        f"== {a}: fact/expected by user quintile Q0..Q4 (cold cand | warm cand | rare-token cand) ; ctr cold",
        flush=True,
    )
    for k, v in U.items():
        q = np.minimum(
            (pd.Series(v).rank(pct=True, method="first").to_numpy() * 5).astype(int), 4
        )[fx]
        ctr = lambda m: y[m & clean].mean()
        print(
            f"  {k:8s} cold "
            + " ".join(f"{r_(cold & (q == i)):.2f}" for i in range(5))
            + " | warm "
            + " ".join(f"{r_(~cold & (q == i)):.2f}" for i in range(5))
            + " | rare "
            + " ".join(f"{r_(crare & (q == i)):.2f}" for i in range(5))
            + " | ctr cold/warm "
            + " ".join(
                f"{ctr(cold & (q == i)) * 100:.2f}/{ctr(~cold & (q == i)) * 100:.2f}"
                for i in range(5)
            ),
            flush=True,
        )
    an = (uid == 0)[fx]
    print(
        f"  anon cold {r_(cold & an):.2f} warm {r_(~cold & an):.2f} | named cold {r_(cold & ~an):.2f} warm {r_(~cold & ~an):.2f}",
        flush=True,
    )
