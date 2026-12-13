"""Item-level click statistics cleaned from the position effect, now that the kind of every train feed is known:
(1) item CTR counted only in random-order (kind B) train feeds - unbiased by the production ranking;
(2) COEC = clicks / expected clicks, expected = CTR of (kind, shown position bucket, distance to the end bucket) - all train feeds.
Marginal value on val on top of the current blend. kek, numpy only."""

import numpy as np, polars as pl, time
from cupnp import ndcg_flat
from blend import znorm

D = './tmp/cup2/data'
NI = 1 << 27
t0 = time.time()
co = np.load(f'{D}/train/c_off.npy')
n = len(co) - 1
M = np.diff(co)
item = np.load(f'{D}/train/c_item.npy', mmap_mode='r')
y = np.load(f'{D}/train/c_target.npy', mmap_mode='r')
pos = np.load(f'{D}/train/c_pos.npy', mmap_mode='r')
sd = np.load(f'{D}/train/aux_sd.npy')
isB = sd < 0.10
voff = np.load(f'{D}/val/c_off.npy')
vy = np.load(f'{D}/val/c_target.npy').astype(np.float32)
vi = np.load(f'{D}/val/c_item.npy').astype(np.int64)
vM = np.diff(voff)
nv = len(vM)
ts = np.load(f'{D}/val/ts.npy').astype(np.int64)
day = (ts + 3 * 3600) // 86400
early = day <= day.min() + 1
vk = np.load(f'{D}/val/aux_sd.npy') < 0.10
base = znorm(pl.read_parquet('./tmp/cup2/sub/v2_07_aux_blend.val.parquet')['score'].to_numpy(), voff)
nb = ndcg_flat(base, vy, voff)
print(
    f'base (v2_07): all {nb.mean():.5f} early {nb[early].mean():.5f} late {nb[~early].mean():.5f} | random-order feeds {nb[vk].mean():.5f}',
    flush=True,
)
# expected CTR tables
PB = np.array([0, 1, 2, 3, 5, 10, 20, 30, 60, 120, 301])
EB = np.array([0, 1, 2, 3, 4, 6, 10, 20, 50, 301])
npb, neb = len(PB) - 1, len(EB) - 1
cnt = np.zeros((2, npb, neb))
clk = np.zeros((2, npb, neb))
nA = np.zeros(NI, np.float32)
kA = np.zeros(NI, np.float32)
eA = np.zeros(NI, np.float32)
nB = np.zeros(NI, np.float32)
kB = np.zeros(NI, np.float32)
eB = np.zeros(NI, np.float32)
CH = 200000
cells = []
for s in range(0, n, CH):
    e = min(s + CH, n)
    a, b = int(co[s]), int(co[e])
    m = M[s:e]
    fe = np.repeat(np.arange(e - s), m)
    p = np.asarray(pos[a:b]).astype(np.int64)
    yy = np.asarray(y[a:b]).astype(np.float64)
    o = np.lexsort((p, fe))
    rk = np.empty(len(p), np.int64)
    rk[o] = np.arange(len(p)) - np.repeat(co[s:e] - a, m)
    end = np.repeat(m, m) - 1 - rk
    tb = np.repeat(isB[s:e], m).astype(np.int64)
    cell = (tb * npb + np.digitize(p, PB) - 1) * neb + np.digitize(end, EB) - 1
    cnt += np.bincount(cell, minlength=2 * npb * neb).reshape(2, npb, neb)
    clk += np.bincount(cell, yy, minlength=2 * npb * neb).reshape(2, npb, neb)
    cells.append(cell.astype(np.int16))
ectr = clk / np.maximum(cnt, 1)
print('expected CTR, prod-order feeds, rows = position bucket, cols = distance to the end bucket:')
print(np.round(ectr[0], 3))
print('expected CTR, random-order feeds:')
print(np.round(ectr[1], 3))
print('tables', time.time() - t0, flush=True)
ef = ectr.reshape(-1)
for j, s in enumerate(range(0, n, CH)):
    e = min(s + CH, n)
    a, b = int(co[s]), int(co[e])
    m = M[s:e]
    it = np.asarray(item[a:b]).astype(np.int64)
    yy = np.asarray(y[a:b]).astype(np.float64)
    ex = ef[cells[j]]
    tb = np.repeat(isB[s:e], m)
    nA += np.bincount(it, minlength=NI)
    kA += np.bincount(it, yy, minlength=NI)
    eA += np.bincount(it, ex, minlength=NI)
    nB += np.bincount(it[tb], minlength=NI)
    kB += np.bincount(it[tb], yy[tb], minlength=NI)
    eB += np.bincount(it[tb], ex[tb], minlength=NI)
print('item stats', time.time() - t0, flush=True)
p0 = float(kA.sum() / nA.sum())
p0B = float(kB.sum() / nB.sum())
print(
    f'val candidates: seen among train candidates {np.mean(nA[vi] > 0):.3f} (median shows of seen {np.median(nA[vi][nA[vi] > 0]):.0f}), seen in random-order train feeds {np.mean(nB[vi] > 0):.3f} '
    f'(median {np.median(nB[vi][nB[vi] > 0]):.0f}) | CTR of val candidates seen / not seen in train: {vy[nA[vi] > 0].mean():.4f} / {vy[nA[vi] == 0].mean():.4f}',
    flush=True,
)


def marg(name, f, mask=None):
    fz = znorm(f.astype(np.float32), voff)
    if mask is not None:
        fz = fz * mask
    al = ndcg_flat(f.astype(np.float32), vy, voff)
    out = []
    for a in (0.02, 0.05, 0.1, 0.2):
        d = ndcg_flat(base + a * fz, vy, voff) - nb
        out.append(f'a={a}: {d.mean():+.5f} (e {d[early].mean():+.5f} l {d[~early].mean():+.5f} B {d[vk].mean():+.5f})')
    print(f'{name:40s} alone {al.mean():.4f} | ' + ' '.join(out), flush=True)


marg('log1p(shows), all train', np.log1p(nA[vi]))
for al in (5, 30, 200):
    marg(f'CTR all train, smooth {al}', (kA[vi] + al * p0) / (nA[vi] + al))
    marg(f'COEC all train, smooth {al}', (kA[vi] + al * p0) / (eA[vi] + al * p0))
    marg(f'CTR random-order feeds, smooth {al}', (kB[vi] + al * p0B) / (nB[vi] + al))
    marg(f'COEC random-order feeds, smooth {al}', (kB[vi] + al * p0B) / (eB[vi] + al * p0B))
# the same only for candidates with enough evidence (others get the feed mean = 0 after z)
for thr in (20, 100):
    ok = (eA[vi] >= thr * p0).astype(np.float32)
    marg(
        f'COEC all train, smooth 30, only items with >= {thr} expected shows',
        (kA[vi] + 30 * p0) / (eA[vi] + 30 * p0),
        ok,
    )
print('done', time.time() - t0)
