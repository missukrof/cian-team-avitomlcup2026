"""How well does the auxiliary head reproduce the production order, and what do the two heads give for clicks on TRAIN feeds
the model has not seen? Model: a quick-test run trained with --train_from 0.75; scored on feeds from the slice before 0.75.
usage: python auxcheck.py <run> [n_feeds] [from_frac]"""

import sys, json
import numpy as np, torch
import cup
from cup import load_part, build, load_state, predict, ndcg_flat, zfeed

run = sys.argv[1]
NF = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
fr = float(sys.argv[3]) if len(sys.argv) > 3 else 0.74
root = './shm/cup2/data'
R = './shm/cup2/runs'
cfg = json.load(open(f'{R}/{run}/cfg.json'))
cfg['amp_dtype'] = torch.float16
cup.POSB = True
dev = torch.device('cuda')
model = build(cfg, dev, root)
load_state(model, torch.load(f'{R}/{run}/pre.pt', map_location=dev)['model'])
tr = load_part(root, 'train')
n = len(tr['feed_id'])
idx = np.arange(int(n * fr), int(n * fr) + NF)
sc, sa = predict(model, root, 'train', tr, idx, cfg, dev, want_aux=True)
off_all = tr['c_off']
M = np.diff(off_all)[idx]
rows = np.concatenate([np.arange(off_all[i], off_all[i + 1]) for i in idx])
off = np.r_[0, np.cumsum(M)]
fe = np.repeat(np.arange(len(M)), M)
s = sc[rows]
a = sa[rows]
y = np.asarray(tr['c_target'][rows]).astype(np.float32)
pos = np.asarray(tr['c_pos'][rows]).astype(np.int64)
o = np.lexsort((pos, fe))
rk = np.empty(len(pos), np.int64)
rk[o] = np.arange(len(pos)) - np.repeat(off[:-1], M)
Mc = np.repeat(M, M)
end = Mc - 1 - rk
print('feeds', len(M), 'rows', len(y), 'mean M', M.mean(), 'CTR', y.mean(), 'clicks/feed', y.sum() / len(M))


def nd(v, m=None):
    r = ndcg_flat(v.astype(np.float32), y, off)
    return float(r.mean() if m is None else r[m].mean())


def rank_in_feed(v):
    oo = np.lexsort((-v, fe))
    r = np.empty(len(v), np.int64)
    r[oo] = np.arange(len(v)) - np.repeat(off[:-1], M)
    return r


ra = rank_in_feed(a)  # 0 = predicted first by prod
za = zfeed(a, off)
zr = zfeed(-rk.astype(np.float32), off)
big = M >= 80
print(
    f'click NDCG on unseen train feeds: main {nd(s):.4f} | aux {nd(a):.4f} | minus aux {nd(-a):.4f} | TRUE prod order {nd(-rk):.4f} | '
    f'reversed true order {nd(rk):.4f} | random {nd(np.random.default_rng(0).random(len(y))):.4f}'
)
print(
    f'  the same on feeds with M>=80 ({big.mean():.2f} of feeds): main {nd(s, big):.4f} | minus aux {nd(-a, big):.4f} | TRUE order {nd(-rk, big):.4f} | '
    f'reversed {nd(rk, big):.4f}'
)
print('per-feed correlation of aux score with the true order (mean of z*z):', float(np.mean(za * zr)))
print(
    'top-1: predicted first is the true first',
    float(np.mean(rk[ra == 0] == 0)),
    '(chance',
    float(np.mean(1 / M)),
    ') | predicted last is the true last',
    float(np.mean(end[ra == Mc - 1] == 0)),
    '| true first in predicted top-5',
    float(np.mean(ra[rk == 0] < 5)),
    '| true last in predicted bottom-5',
    float(np.mean((Mc - 1 - ra)[end == 0] < 5)),
)
# is the order learnable beyond 'clicked items are late'? the same correlation on non-clicked candidates only
nc = y < 0.5
print(
    'corr on non-clicked only (pooled z):',
    float(np.mean(za[nc] * zr[nc])),
    '| on clicked',
    float(np.mean(za[~nc] * zr[~nc])),
)
print(
    'CTR by true position: first',
    float(y[rk == 0].mean()),
    'last',
    float(y[end == 0].mean()),
    'by true decile',
    [round(float(y[np.minimum(rk * 10 // Mc, 9) == k].mean()), 4) for k in range(10)],
)
print(
    'CTR by PREDICTED decile (0 = predicted top)',
    [round(float(y[np.minimum(ra * 10 // Mc, 9) == k].mean()), 4) for k in range(10)],
)
print(
    'mean true relative position (rk/M) by predicted decile',
    [round(float((rk / Mc)[np.minimum(ra * 10 // Mc, 9) == k].mean()), 3) for k in range(10)],
)
print(
    '  ... non-clicked only',
    [round(float((rk / Mc)[(np.minimum(ra * 10 // Mc, 9) == k) & nc].mean()), 3) for k in range(10)],
)
zs = zfeed(s, off)
print('corr(main z, aux z)', float(np.mean(zs * za)), '| corr(main z, true order z)', float(np.mean(zs * zr)))
for w in (0.1, 0.3, 1.0):
    print(
        f'  main + {w} * z(true prod order): {nd(zs + w * zr):.4f} | main - {w} * z(true order): {nd(zs - w * zr):.4f}'
    )


# scale of the raw aux / main scores inside a feed: unseen train feeds vs val (same model)
def wsd(v, o):
    nn = np.diff(o)
    st = o[:-1]
    m = np.add.reduceat(v.astype(np.float64), st) / nn
    q = np.add.reduceat(v.astype(np.float64) ** 2, st) / nn
    return np.sqrt(np.maximum(q - m * m, 0))


va = np.load(f'{R}/{run}/val_aux.npy')
vs = np.load(f'{R}/{run}/val_zs.npy')
vo = np.load(f'{root}/val/c_off.npy')
vy = np.load(f'{root}/val/c_target.npy')
print(
    'within-feed sd of raw aux: train',
    float(wsd(a, off).mean()),
    'val',
    float(wsd(va, vo).mean()),
    '| of raw main: train',
    float(wsd(s, off).mean()),
    'val',
    float(wsd(vs, vo).mean()),
)
print(
    'raw aux mean: train',
    float(a.mean()),
    'val',
    float(va.mean()),
    '| raw main mean: train',
    float(s.mean()),
    'val',
    float(vs.mean()),
)
vM = np.diff(vo)
for lo_, hi_ in ((5, 20), (20, 50), (50, 100), (100, 200), (200, 301)):
    mt = (M >= lo_) & (M < hi_)
    mv = (vM >= lo_) & (vM < hi_)
    print(
        f'  M in [{lo_},{hi_}): within-feed sd of aux train {wsd(a, off)[mt].mean():.4f} val {wsd(va, vo)[mv].mean():.4f} | corr(main z, aux z) train '
        f'{np.mean((zs * za)[np.repeat(mt, M)]):+.3f} val {np.mean((zfeed(vs, vo) * zfeed(va, vo))[np.repeat(mv, vM)]):+.3f}'
    )
