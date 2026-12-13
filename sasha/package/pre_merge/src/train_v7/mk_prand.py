# Probability that a train feed was shown in RANDOM order (exploration traffic), from the order head of a ready net.
# The order head predicts the production position; per feed the Spearman correlation rho between its output and the logged position is taken, z = rho * sqrt(M - 1):
# for a feed shown in random order z ~ N(0, 1), for a production-ordered feed z is large.  Per feed-length bin a two-component mixture is fitted by EM
# (random component fixed at N(0, 1), production component N(mu, s) free); the posterior of the random component is the answer.  Feeds with fewer than MINM candidates get 0.
# Such feeds are about 13% of the train feeds with 50+ candidates.
# Usage: python mk_prand.py <train_ord.npy> <out_prand.npy>
import numpy as np, sys, os, time

t0 = time.time()
D = os.environ.get('CUP7_DATA', './shm/cup7/data_hA') + '/train'
MINM = 50
off = np.load(f'{D}/c_off.npy')
L = np.diff(off)
F = len(L)
N = int(off[-1])
o = np.load(sys.argv[1], mmap_mode='r')
pos = np.load(f'{D}/c_pos.npy', mmap_mode='r')
assert len(o) == N
z = np.full(F, np.nan)
for a in range(0, F, 100000):
    b = min(a + 100000, F)
    r0, r1 = int(off[a]), int(off[b])
    n = r1 - r0
    fi = np.repeat(np.arange(b - a), L[a:b])
    Lb = L[a:b].astype(np.float64)
    st = np.r_[0, np.cumsum(L[a:b])[:-1]]

    def rank(x):
        od = np.lexsort((x, fi))
        r = np.empty(n)
        r[od] = np.arange(n) - np.repeat(st, L[a:b])
        return r

    ro = rank(-np.asarray(o[r0:r1]).astype(np.float64))
    rp = rank(np.asarray(pos[r0:r1]).astype(np.float64))  # high order-head output = early position
    mo = np.bincount(fi, weights=ro, minlength=b - a) / np.maximum(Lb, 1)
    mp = np.bincount(fi, weights=rp, minlength=b - a) / np.maximum(Lb, 1)
    cov = np.bincount(fi, weights=(ro - mo[fi]) * (rp - mp[fi]), minlength=b - a)
    vo = np.bincount(fi, weights=(ro - mo[fi]) ** 2, minlength=b - a)
    vp = np.bincount(fi, weights=(rp - mp[fi]) ** 2, minlength=b - a)
    rho = cov / np.sqrt(np.maximum(vo * vp, 1e-12))
    z[a:b] = np.where(Lb >= 5, rho * np.sqrt(np.maximum(Lb - 1, 1)), np.nan)
print(
    'z computed',
    round(time.time() - t0, 1),
    '| quantiles of z for feeds with 50+ candidates (1/5/25/50/75%):',
    np.nanquantile(z[L >= 50], [0.01, 0.05, 0.25, 0.5, 0.75]).round(2).tolist(),
    flush=True,
)
p = np.zeros(F, np.float32)
edges = [50, 75, 100, 150, 200, 250, 100000]
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (L >= lo) & (L < hi) & np.isfinite(z)
    x = z[m]
    if m.sum() < 1000:
        continue
    pi, mu, s = 0.15, np.median(x) + 0.5, max(x.std(), 0.5)
    for _ in range(300):
        a_ = pi * np.exp(-0.5 * x**2)
        b_ = (1 - pi) * np.exp(-0.5 * ((x - mu) / s) ** 2) / s
        r = a_ / np.maximum(a_ + b_, 1e-300)
        pi = r.mean()
        w = 1 - r
        mu = (w * x).sum() / w.sum()
        s = max(np.sqrt((w * (x - mu) ** 2).sum() / w.sum()), 0.05)
    p[m] = r.astype(np.float32)
    print(
        f'feeds with {lo}-{hi - 1} candidates: {int(m.sum())}; share of random-order {pi:.4f}; production z ~ N({mu:.2f}, {s:.2f}); p > 0.5: {int((r > 0.5).sum())}, p > 0.9: {int((r > 0.9).sum())}',
        flush=True,
    )
os.makedirs(os.path.dirname(sys.argv[2]), exist_ok=True)
np.save(sys.argv[2], p)
np.save(sys.argv[2].replace('.npy', '_z.npy'), z.astype(np.float32))
print(
    f'saved {sys.argv[2]}: feeds with p > 0.5: {int((p > 0.5).sum())} ({(p > 0.5).sum() / max((L >= MINM).sum(), 1):.4f} of the feeds with {MINM}+ candidates); p > 0.9: {int((p > 0.9).sum())}',
    round(time.time() - t0, 1),
)
