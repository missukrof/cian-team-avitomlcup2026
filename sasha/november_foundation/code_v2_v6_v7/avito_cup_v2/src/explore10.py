"""Checks after K1/K3: (1) what plain seed averaging gives; (2) marginal value on top of the best models of
 - item CTR among train candidates (target encoding; all train / recent part),
 - exposure of the item among candidates of the same unlabeled part (val),
 - repeated impressions: the item was already shown to this user in train feeds.
Val only, labels of val are used only for scoring."""

import numpy as np, time
from cup import ndcg_flat, ragged_idx
from blend import znorm

D = './tmp/cup2/data'
R = './tmp/cup2/runs'
NI = 1 << 27
t0 = time.time()
off = np.load(f'{D}/val/c_off.npy')
y = np.load(f'{D}/val/c_target.npy')
n = len(off) - 1
ts = np.load(f'{D}/val/ts.npy').astype(np.int64)
cut = int(np.argmax(np.diff(ts))) + 1
late = np.arange(n) >= cut
M = np.diff(off)
print('val feeds', n, 'early', cut, 'late', n - cut, 'target values', np.unique(y)[:6], flush=True)


def nd3(s):
    nd = ndcg_flat(s, y, off)
    return nd.mean(), nd[~late].mean(), nd[late].mean()


def rep(name, s):
    a, e, l = nd3(s)
    print(f'{name:44s} all {a:.5f} early {e:.5f} late {l:.5f}', flush=True)
    return a, l


RUNS = dict(
    J3='J3_joint256_lm4cc_e4',
    K1='K1_joint_lm4cc_e4_s41',
    K3='K3_joint_lm4cc_e4_s43',
    J3c='J3c_joint_cont',
    P2c='P2c_joint_cont',
    R1='R1_dec256_lm4',
)
Z = {k: znorm(np.load(f'{R}/{r}/val_zs.npy'), off) for k, r in RUNS.items()}
for k in Z:
    rep(k, Z[k])
for combo in [
    ('J3', 'K1'),
    ('J3', 'K3'),
    ('K1', 'K3'),
    ('J3', 'K1', 'K3'),
    ('J3', 'K1', 'K3', 'P2c'),
    ('J3', 'K1', 'K3', 'P2c', 'R1'),
]:
    rep('mean ' + '+'.join(combo), sum(Z[c] for c in combo))
base = Z['J3'] + Z['K1'] + Z['K3']
b_all, b_late = rep('BASE = J3+K1+K3', base)
bz = znorm(base, off)


def marg(name, f, sign=1):
    fz = znorm(f.astype(np.float32), off) * sign
    a0, _, l0 = nd3(f * sign)
    out = []
    for a in (0.02, 0.05, 0.1, 0.2):
        aa, _, ll = nd3(bz + a * fz)
        out.append(f'a={a}: {aa - b_all:+.5f}/{ll - b_late:+.5f}')
    print(f'{name:36s} alone all {a0:.4f} late {l0:.4f} | base + a*z (all/late): ' + '  '.join(out), flush=True)


# ---------- item CTR among train candidates
ci = np.load(f'{D}/val/c_item.npy').astype(np.int64)
ci_tr = np.load(f'{D}/train/c_item.npy', mmap_mode='r')
y_tr = np.load(f'{D}/train/c_target.npy', mmap_mode='r')
off_tr = np.load(f'{D}/train/c_off.npy')
ntr = len(off_tr) - 1
p0 = float(np.asarray(y_tr[:5_000_000]).mean())
print('train feeds', ntr, 'rows', off_tr[-1], 'p0', p0, time.time() - t0, flush=True)


def stats(lo, hi):
    a, b = int(off_tr[lo]), int(off_tr[hi])
    nn = np.zeros(NI, np.float32)
    kk = np.zeros(NI, np.float32)
    for s in range(a, b, 20_000_000):
        e = min(s + 20_000_000, b)
        it = np.asarray(ci_tr[s:e]).astype(np.int64)
        t = np.asarray(y_tr[s:e]).astype(np.float64)
        nn += np.bincount(it, minlength=NI)
        kk += np.bincount(it, t, minlength=NI)
    return nn, kk


for nm, lo in [('all train', 0), ('last 25% train', int(ntr * 0.75)), ('last 10% train', int(ntr * 0.9))]:
    nn, kk = stats(lo, ntr)
    nv, kv = nn[ci], kk[ci]
    print(
        f'--- {nm}: val candidates seen {np.mean(nv > 0):.3f}, median shows of seen {np.median(nv[nv > 0]):.0f}, '
        f'mean shows {nv.mean():.1f}',
        time.time() - t0,
        flush=True,
    )
    marg(f'{nm}: log1p(shows)', np.log1p(nv))
    for al in (5, 30, 200):
        marg(f'{nm}: ctr smooth {al}', (kv + al * p0) / (nv + al))
    marg(f'{nm}: log1p(clicks)', np.log1p(kv))
    del nn, kk

# ---------- exposure inside the same unlabeled part
cnt = np.bincount(ci, minlength=NI)[ci] - 1
marg('val exposure log1p(cnt-1)', np.log1p(cnt))
fe = np.repeat(np.arange(n), M)
for nm, m in [('early day', ~late), ('late day', late)]:
    c = np.bincount(ci[m[fe]], minlength=NI)[ci]
    marg(f'exposure on {nm} only', np.log1p(c))
ct = np.bincount(np.load(f'{D}/test/c_item.npy').astype(np.int64), minlength=NI)[ci]
marg('exposure in test', np.log1p(ct))
print('val candidates also among test candidates', np.mean(ct > 0), flush=True)

# ---------- repeated impressions for users that have feeds in train
uv = np.load(f'{D}/val/user_id.npy').astype(np.int64)
utr = np.load(f'{D}/train/user_id.npy').astype(np.int64)
vu = np.unique(uv[uv != 0])
ftr = np.flatnonzero(np.isin(utr, vu))
print(
    'val users',
    len(vu),
    'their train feeds',
    len(ftr),
    'val feeds with train feeds',
    np.mean(np.isin(uv, utr[ftr]) & (uv != 0)),
    flush=True,
)
Mtr = np.diff(off_tr)
ridx = ragged_idx(off_tr[ftr], Mtr[ftr])
it = np.asarray(ci_tr[ridx]).astype(np.int64) if len(ridx) < 400_000_000 else None
tt = np.asarray(y_tr[ridx]).astype(np.float32)
uk = np.repeat(np.searchsorted(vu, utr[ftr]), Mtr[ftr]).astype(np.int64)
key = (uk << 27) | it
o = np.argsort(key, kind='stable')
key = key[o]
tt = tt[o]
first = np.r_[True, key[1:] != key[:-1]]
fi = np.flatnonzero(first)
ukey = key[first]
shows = np.diff(np.r_[fi, len(key)])
clicks = np.add.reduceat(tt, fi)
uidx = np.searchsorted(vu, uv)
uidx[(uv == 0) | (uidx >= len(vu))] = 0
vkey = (np.repeat(uidx, M).astype(np.int64) << 27) | ci
p = np.minimum(np.searchsorted(ukey, vkey), len(ukey) - 1)
hit = (ukey[p] == vkey) & np.repeat(uv != 0, M)
sh = np.where(hit, shows[p], 0)
cl = np.where(hit, clicks[p], 0)
print(
    'candidates shown before to the same user:',
    hit.mean(),
    '| clicked before:',
    (cl > 0).mean(),
    '| CTR of repeats',
    y[hit].mean(),
    'vs others',
    y[~hit].mean(),
    '| CTR by shows 1,2,3+:',
    [float(y[sh == k].mean()) for k in (1, 2)],
    float(y[sh >= 3].mean()),
    flush=True,
)
marg('shown before (count)', np.log1p(sh), sign=-1)
marg('shown before (count), +', np.log1p(sh))
# rank inside feed of the repeat flag relative to the model score: are repeats over-ranked by the model?
print('mean base z of repeats', bz[hit].mean(), 'target lift', y[hit].mean() / y.mean(), flush=True)
np.save('./tmp/cup2/covis/val_shown_before.npy', sh.astype(np.float32))
print('done', time.time() - t0)
