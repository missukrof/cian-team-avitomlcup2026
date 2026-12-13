# fresh4 H4: top-of-feed decomposition of val NDCG changes between known pairs (with known public outcome).
import sys, numpy as np

sys.path.insert(0, "work/fresh_1113/src")
from nn import ndcg_np

D = "work/fresh_1113/data"
S1 = "work/fresh_1113/subs"
S2 = "work/fresh2_1117/subs"
M = np.load(f"{D}/val/M.npy").astype(np.int64)
N = len(M)
fx = np.repeat(np.arange(N), M)
y = np.load(f"{D}/val/c_target.npy").astype(np.float64)
clean = np.load(f"{D}/feat/val_clean_feed_mask.npy")
st = np.r_[0, np.cumsum(M)[:-1]]


def first_rank(sc):
    o = np.lexsort((y, -sc, fx))
    ys = y[o]
    f = fx[o]
    r = np.arange(len(f)) - np.repeat(st, M)
    rr = np.where(ys > 0, r, 10**6)
    fr = np.full(N, 10**6)
    np.minimum.at(fr, f, rr)
    return fr + 1


L = {
    "v22b": f"{S1}/sub_v22b_val.npy",
    "f2_f3": f"{S2}/f2_f3_stack_val.npy",
    "f2_f4a": f"{S2}/f2_f4a_stack_val.npy",
    "eq46": f"{S2}/f2_eq46_stack_val.npy",
}
P = {k: np.load(v).astype(np.float64) for k, v in L.items()}
npos = np.bincount(fx, weights=y, minlength=N)
fr = {k: first_rank(v) for k, v in P.items()}
nd = {k: ndcg_np(v, y, fx) for k, v in P.items()}
c = clean & (npos > 0)
print(
    "clean feeds",
    c.sum(),
    "| clicks per feed: 1:",
    round(float((npos[c] == 1).mean()), 3),
    "2:",
    round(float((npos[c] == 2).mean()), 3),
    ">=3:",
    round(float((npos[c] >= 3).mean()), 3),
)
for k in P:
    f = fr[k][c]
    print(
        f"{k:7s} ndcg {nd[k][clean].mean():.5f} | first click rank: 1 {np.mean(f == 1):.3f} 2 {np.mean(f == 2):.3f} 3-5 {np.mean((f >= 3) & (f <= 5)):.3f} 6-10 {np.mean((f >= 6) & (f <= 10)):.3f} >10 {np.mean(f > 10):.3f} median {np.median(f):.0f}"
    )
for a, b, pub in [
    ("v22b", "f2_f3", "+0.0016 моя часть"),
    ("f2_f3", "f2_f4a", "0"),
    ("f2_f3", "eq46", "0"),
    ("f2_f4a", "eq46", "0"),
]:
    d = (nd[b] - nd[a])[clean]
    fa = fr[a][clean]
    fb = fr[b][clean]
    up = (fa > 1) & (fb == 1)
    dn = (fa == 1) & (fb > 1)
    top = (np.minimum(fa, fb) <= 3) & (fa != fb)
    tail = (np.minimum(fa, fb) > 3) & (fa != fb)
    nf = clean.sum()
    print(
        f"{a:6s}->{b:6s} pub {pub:18s} dNDCG {d.mean():+.5f} | top1 gained {up.sum()} lost {dn.sum()} net {up.sum() - dn.sum():+d} ({(up.sum() - dn.sum()) / nf * 1000:+.2f}/1000) | contrib: first-click change within top3 {d[top].sum() / nf:+.5f}, beyond top3 {d[tail].sum() / nf:+.5f}, same first rank {d[fa == fb].sum() / nf:+.5f} | changed-first-rank share {np.mean(fa != fb):.3f}"
    )
