# Blends of nets on val under re-scoring conditions (rescore_s3.sh outputs out/nn_rs_<net>_<cond>/val.npy; cond "std" = val as is).
# Score of a blend = weighted mean of the per-feed z-scores of its nets; metric = NDCG over all candidates, feeds with a click (no link rule).
# Usage:
#   python blend_cond.py eval "<cond1 cond2 ...>" net1[:w] net2[:w] ...           NDCG of the blend under every condition (+ each net alone)
#   python blend_cond.py fit <cond_fit> "<cond1 ...>" net1 net2 ...                weights by coordinate search on <cond_fit>, 5 folds by user (out-of-fold), reported under every condition
# cond names use "_" or "+" (b+pub == b_pub).
import numpy as np, sys, os

R = os.environ.get('CUP7_DATA', './shm/cup7/data_hA') + '/val'
O = './out'
off = np.load(f'{R}/c_off.npy').astype(np.int64)
y = np.load(f'{R}/c_tgt.npy').astype(np.float64)
L = np.diff(off)
F = len(L)
fi = np.repeat(np.arange(F), L)
st = off[:-1]
nclk = np.bincount(fi, weights=y, minlength=F)
ok = nclk > 0
CD = np.r_[0.0, np.cumsum(1.0 / np.log2(np.arange(int(L.max()) + 2) + 2.0))]
uid = np.load(f'{R}/user_id.npy').astype(np.int64)
ukey = np.where(uid > 0, uid, -(np.arange(F) + 1))
_, uinv = np.unique(ukey, return_inverse=True)
fold = np.random.default_rng(12345).permutation(uinv.max() + 1)[uinv] % 5


def zf(s):
    s = s.astype(np.float64)
    mu = np.bincount(fi, weights=s, minlength=F) / L
    sd = np.sqrt(np.maximum(np.bincount(fi, weights=s * s, minlength=F) / L - mu**2, 1e-12))
    return (s - mu[fi]) / sd[fi]


def per_feed(s):
    o = np.lexsort((y, -s, fi))
    rank = np.arange(len(s)) - np.repeat(st, L)
    dcg = np.bincount(fi, weights=y[o] / np.log2(rank + 2.0), minlength=F)
    r = np.full(F, np.nan)
    r[ok] = dcg[ok] / CD[nclk[ok].astype(np.int64)]
    return r


def load(net, cond):
    cond = cond.replace('+', '_')
    p = f'{O}/nn_rs_{net}_{cond}/val.npy'
    if not os.path.exists(p) and cond == 'std':
        p = f'{O}/nn_{net}/val_ema.npy'
    return zf(np.load(p)) if os.path.exists(p) else None


def score(Z, w, mask=None):
    s = sum(wi * z for wi, z in zip(w, Z))
    pf = per_feed(s)
    m = ok if mask is None else (ok & mask)
    return float(np.nanmean(pf[m]))


mode = sys.argv[1]
if mode == 'eval':
    conds = sys.argv[2].split()
    spec = [a.split(':') for a in sys.argv[3:]]
    nets = [s[0] for s in spec]
    w = [float(s[1]) if len(s) > 1 else 1.0 for s in spec]
    for c in conds:
        Z = [load(n, c) for n in nets]
        miss = [n for n, z in zip(nets, Z) if z is None]
        if miss:
            print(f'{c}: missing {miss}')
            continue
        print(
            f'{c}: blend {score(Z, w):.5f} | ' + ' '.join(f'{n} {score([z], [1.0]):.5f}' for n, z in zip(nets, Z)),
            flush=True,
        )
elif mode == 'fit':
    cfit = sys.argv[2]
    conds = sys.argv[3].split()
    nets = sys.argv[4:]
    Zf = [load(n, cfit) for n in nets]
    assert all(z is not None for z in Zf), [n for n, z in zip(nets, Zf) if z is None]
    grid = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]

    def fit(mask):
        w = [1.0] * len(nets)
        best = score(Zf, w, mask)
        for _ in range(3):
            for j in range(len(nets)):
                for g in grid:
                    w2 = list(w)
                    w2[j] = g
                    if sum(w2) == 0:
                        continue
                    v = score(Zf, w2, mask)
                    if v > best + 1e-7:
                        best, w = v, w2
        return w

    oof_eq, oof_fit, W = [], [], []
    for k in range(5):
        tr = fold != k
        te = fold == k
        w = fit(tr)
        W.append(w)
        oof_eq.append(score(Zf, [1.0] * len(nets), te))
        oof_fit.append(score(Zf, w, te))
    d = np.array(oof_fit) - np.array(oof_eq)
    print(
        f'fit on {cfit}: out-of-fold gain of fitted weights over equal weights {d.mean():+.5f} ± {d.std(ddof=1) / np.sqrt(5):.5f} (per fold {np.round(d, 5).tolist()})'
    )
    wall = fit(None)
    print('weights fitted on all of val: ' + ' '.join(f'{n}={x}' for n, x in zip(nets, wall)))
    for c in conds:
        Z = [load(n, c) for n in nets]
        if any(z is None for z in Z):
            print(f'{c}: missing {[n for n, z in zip(nets, Z) if z is None]}')
            continue
        print(
            f'{c}: equal weights {score(Z, [1.0] * len(nets)):.5f}, weights fitted on {cfit} {score(Z, wall):.5f}',
            flush=True,
        )
