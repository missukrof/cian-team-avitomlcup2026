import os
import json, os, sys, time
from pathlib import Path
import numpy as np, torch

H = Path(os.environ.get('WORK_ROOT', '.'))
DATA = H / 'files/competition'
STORE = H / 'e4age_2026-11-20/store'
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
K1 = int(os.environ.get('K1', 128))
K2 = int(os.environ.get('K2', 128))
W = int(os.environ.get('W', 5))
K = K1 * K2
rng = np.random.default_rng(0)
t0 = time.time()


def P(*a):
    s = f'[{time.time() - t0:6.0f}s] ' + ' '.join(str(x) for x in a)
    print(s, flush=True)
    open(OUT / 'p1.log', 'a').write(s + '\n')


def table(part):
    m = json.loads((DATA / part / 'item_embeddings/data.meta').read_text())
    return np.memmap(DATA / part / 'item_embeddings/data.memmap', dtype=np.int8, mode='r', shape=tuple(m['shape']))


def unit(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)


def assign(X, C):
    out = np.empty(len(X), np.int32)
    cn = 0.5 * (C * C).sum(1)
    for i in range(0, len(X), 262144):
        out[i : i + 262144] = (X[i : i + 262144] @ C.T - cn).argmax(1)
    return out


def kmeans(X, k, iters=20):
    C = X[rng.choice(len(X), k, replace=False)].copy()
    for _ in range(iters):
        idx = assign(X, C)
        n = np.bincount(idx, minlength=k).astype(np.float32)
        S = np.stack([np.bincount(idx, weights=X[:, d], minlength=k) for d in range(X.shape[1])], 1).astype(np.float32)
        C = np.where(n[:, None] > 0, S / np.maximum(n[:, None], 1), C)
    return C


def codes_of(tab, C1, C2):
    out = np.empty(len(tab), np.int32)
    for i in range(0, len(tab), 2_000_000):
        x = unit(tab[i : i + 2_000_000])
        a = assign(x, C1)
        b = assign(x - C1[a], C2)
        out[i : i + 2_000_000] = a * K2 + b
    return out


Ttr, Tva = table('train'), table('val')
si = np.sort(rng.choice(len(Ttr), 1_500_000, replace=False))
Xs = unit(Ttr[si])
P('sample', Xs.shape)
C1 = kmeans(Xs, K1)
a1 = assign(Xs, C1)
C2 = kmeans(Xs - C1[a1], K2)
P('k-means done', K1, K2)
code_tr = codes_of(Ttr, C1, C2)
code_va = codes_of(Tva, C1, C2)
occ = np.bincount(code_tr, minlength=K)
P(
    'codes: train table',
    len(code_tr),
    'cells used',
    int((occ > 0).sum()),
    'of',
    K,
    '| median cell',
    int(np.median(occ[occ > 0])),
    'max',
    int(occ.max()),
)
np.savez(OUT / 'centroids.npz', C1=C1, C2=C2)


F = {k: [] for k in ['user_id', 'ts', 'L']}
HI = {k: [] for k in ['eidx', 'typ', 'src']}
ITEMS = []
for t in range(0, 512, 32):
    d = STORE / f'train_{t}_{t + 32}'
    f = np.load(d / 'feeds.npz')
    h = np.load(d / 'hist.npz')
    c = np.load(d / 'cand.npz')
    F['user_id'].append(f['user_id'])
    F['ts'].append(f['ts'])
    F['L'].append(np.diff(f['h_off']))
    for k in HI:
        HI[k].append(h[k])
    ITEMS.append(np.unique(c['item']))
    if t == 0:
        P(
            'store dtypes',
            {k: str(h[k].dtype) for k in h.files},
            {k: str(f[k].dtype) for k in f.files},
            {k: str(c[k].dtype) for k in c.files},
        )
uid = np.concatenate(F['user_id']).astype(np.int64)
ts = np.concatenate(F['ts']).astype(np.int64)
L = np.concatenate(F['L']).astype(np.int64)
hoff = np.r_[0, np.cumsum(L)]
heidx = np.concatenate(HI['eidx'])
htyp = np.concatenate(HI['typ'])
hsrc = np.concatenate(HI['src'])
del HI
train_items = np.unique(np.concatenate(ITEMS))
del ITEMS
day = (ts + 10800) // 86400
P(
    'train feeds',
    len(uid),
    'events',
    len(heidx),
    'days',
    int(day.min()),
    int(day.max()),
    'distinct candidate items',
    len(train_items),
)
hcode = np.where(heidx >= 0, code_tr[np.maximum(heidx, 0)], -1).astype(np.int32)
fe = (htyp == 1) & (hsrc == 1)
P(
    'share of history events = card view from the main-page feed: %.3f' % fe.mean(),
    '| events without a vector: %.3f' % (hcode < 0).mean(),
)


def corpus(cut_day):
    ok = np.flatnonzero(day <= cut_day)
    u, t_ = uid[ok], ts[ok]
    o = np.lexsort((t_, u))
    last = np.r_[u[o][1:] != u[o][:-1], True]
    sel = np.sort(np.concatenate([ok[o][last & (u[o] != 0)], ok[u == 0]]))
    n = L[sel]
    tot = int(n.sum())
    pos = np.repeat(hoff[sel], n) + (np.arange(tot) - np.repeat(np.r_[0, np.cumsum(n)[:-1]], n))
    seg = np.repeat(np.arange(len(sel)), n)
    c = hcode[pos]
    e = heidx[pos]
    tg = fe[pos]
    T = np.zeros(K * K, np.int64)
    for dl in range(1, W + 1):
        m = (seg[:-dl] == seg[dl:]) & tg[:-dl] & (c[:-dl] >= 0) & (c[dl:] >= 0) & (e[:-dl] != e[dl:])
        T += np.bincount(c[dl:][m].astype(np.int64) * K + c[:-dl][m], minlength=K * K)
    T = T.reshape(K, K).astype(np.float32)
    uni = np.bincount(c[tg & (c >= 0)], minlength=K).astype(np.float32)
    P(
        f'corpus up to day {cut_day}: users {len(sel)}, events {tot}, transitions {T.sum():.0f}, non-empty cells {(T > 0).mean():.4f}'
    )
    R = T.sum(1, keepdims=True)
    Cc = T.sum(0, keepdims=True)
    E = R * Cc / max(T.sum(), 1.0)
    return np.log((T + 5.0) / (E + 5.0)).astype(np.float32), np.log1p(uni)


vf = np.load(STORE / 'val/feeds.npz')
vc = np.load(STORE / 'val/cand.npz')
vh = np.load(STORE / 'val/hist.npz')
c_off, h_off = vf['c_off'].astype(np.int64), vf['h_off'].astype(np.int64)
nf = len(c_off) - 1
M = np.diff(c_off)
row_feed = np.repeat(np.arange(nf), M)
y = vc['tgt'].astype(np.float32)
ccode = np.where(vc['eidx'] >= 0, code_va[np.maximum(vc['eidx'], 0)], -1)
cold = ~np.isin(vc['item'], train_items)
P('val: feeds', nf, 'rows', len(y), 'cold rows %.3f' % cold.mean(), 'positives cold %.3f' % cold[y > 0].mean())
J = 32
hl = np.minimum(np.diff(h_off), J)
hpos = h_off[:-1, None] + np.arange(J)[None, :]
hval = np.arange(J)[None, :] < hl[:, None]
hpos = np.where(hval, hpos, 0)
he = np.where(hval, vh['eidx'][hpos], -1)
hcv = np.where(he >= 0, code_va[np.maximum(he, 0)], -1)
ce = unit(Tva[np.maximum(vc['eidx'], 0)]) * (vc['eidx'] >= 0)[:, None]
ue = unit(vf['uemb'])
hu = np.zeros((nf, J, 128), np.float32)
hu[he >= 0] = unit(Tva[he[he >= 0]])
cosh = np.empty((len(y), J), np.float32)
for i in range(0, len(y), 65536):
    cosh[i : i + 65536] = np.einsum('rd,rjd->rj', ce[i : i + 65536], hu[row_feed[i : i + 65536]])
cosh[hcv[row_feed] < 0] = -1.5
feats = {
    'cos_user': (ce * ue[row_feed]).sum(1),
    'cos_max32': cosh.max(1),
    'cos_max8': cosh[:, :8].max(1),
    'cos_top3': np.sort(cosh, 1)[:, -3:].mean(1),
    'cos_new5': np.where(hcv[row_feed][:, :5] >= 0, cosh[:, :5], 0).sum(1)
    / np.maximum((hcv[row_feed][:, :5] >= 0).sum(1), 1),
    'same_cell': (hcv[row_feed] == ccode[:, None]).sum(1).astype(np.float32),
}
for i in range(5):
    feats[f'f{i + 1}'] = vc['f'][:, i].astype(np.float32)
g = 0.9 ** np.arange(J)
for name, cut in [('full', 20715), ('k7', 20708)]:
    PMI, uni = corpus(cut)
    hc = hcv[row_feed]
    v = (hc >= 0) & (ccode[:, None] >= 0)
    pm = np.where(v, PMI[np.maximum(hc, 0), np.maximum(ccode, 0)[:, None]], 0.0)
    feats[f'pmi_sum_{name}'] = (pm * g).sum(1) / np.maximum((v * g).sum(1), 1e-6)
    feats[f'pmi_max8_{name}'] = np.where(v[:, :8], pm[:, :8], -9).max(1)
    feats[f'pmi_max32_{name}'] = np.where(v, pm, -9).max(1)
    feats[f'pmi_mean_{name}'] = pm.sum(1) / np.maximum(v.sum(1), 1)
    feats[f'pmi_top3_{name}'] = np.sort(np.where(v, pm, -9), 1)[:, -3:].mean(1)
    feats[f'uni_{name}'] = np.where(ccode >= 0, uni[np.maximum(ccode, 0)], 0.0)
    del PMI
feats = {k: np.nan_to_num(np.asarray(v_, np.float32)) for k, v_ in feats.items()}


vu = vf['user_id'].astype(np.int64)
vts = vf['ts'].astype(np.int64)
o = np.lexsort((vts, vu))
lastf = np.zeros(nf, bool)
lastf[o[np.r_[vu[o][1:] != vu[o][:-1], True]]] = True
scored = lastf | (vu == 0)
disc = 1.0 / np.log2(np.arange(2, 400))


def ndcg(s, feeds=None):
    out = np.ones(nf)
    for i in np.flatnonzero(scored) if feeds is None else feeds:
        a, b = c_off[i], c_off[i + 1]
        yy = y[a:b]
        k = int(yy.sum())
        if k:
            out[i] = (yy[np.argsort(-s[a:b], kind='stable')] * disc[: b - a]).sum() / disc[:k].sum()
    return out


P('scored feeds', int(scored.sum()))
base = {}
for k, v_ in feats.items():
    base[k] = ndcg(v_)[scored].mean()
P('single features, NDCG on scored feeds:', json.dumps({k: round(float(v_), 4) for k, v_ in base.items()}))


def zin(x):
    s1 = np.bincount(row_feed, weights=x, minlength=nf) / M
    s2 = np.bincount(row_feed, weights=x * x, minlength=nf) / M
    return ((x - s1[row_feed]) / np.sqrt(np.maximum(s2 - s1 * s1, 1e-8))[row_feed]).astype(np.float32)


def probe(cols, tag):
    X = torch.from_numpy(np.stack([zin(feats[c]) for c in cols] + [zin(feats[c]) ** 2 for c in cols], 1))
    yt = torch.from_numpy(y)
    rf = torch.from_numpy(row_feed)
    fold = vu * 2654435761 % 2 == 0
    fold[vu == 0] = (np.arange(nf) % 2 == 0)[vu == 0]
    s = np.zeros(len(y), np.float32)
    npos = torch.zeros(nf).index_add_(0, rf, yt)
    for k in (0, 1):
        tr = torch.from_numpy((fold != bool(k)) & scored)[rf]
        w = torch.zeros(X.shape[1], requires_grad=True)
        opt = torch.optim.LBFGS([w], lr=0.5, max_iter=200, history_size=20)
        Xt, yt_, rt = X[tr], yt[tr], rf[tr]

        def closure():
            opt.zero_grad()
            z = Xt @ w
            mx = torch.full((nf,), -1e9).scatter_reduce(0, rt, z, 'amax')
            lse = mx + torch.log(torch.zeros(nf).index_add_(0, rt, torch.exp(z - mx[rt])) + 1e-30)
            l = (
                -((z - lse[rt]) * yt_ / npos[rt].clamp_min(1)).sum() / max(int((npos[torch.unique(rt)] > 0).sum()), 1)
                + 1e-4 * (w * w).sum()
            )
            l.backward()
            return l

        opt.step(closure)
        te = torch.from_numpy(fold == bool(k))[rf]
        s[te.numpy()] = (X[te] @ w).detach().numpy()
    return s


SIM = ['cos_user', 'cos_max32', 'cos_max8', 'cos_top3', 'cos_new5', 'same_cell', 'f1', 'f2', 'f3', 'f4', 'f5']
pos_cold = np.bincount(row_feed, weights=(y > 0) & cold, minlength=nf)
npos_f = np.bincount(row_feed, weights=y, minlength=nf)
allcold = np.flatnonzero(scored & (npos_f > 0) & (pos_cold == npos_f))
allwarm = np.flatnonzero(scored & (npos_f > 0) & (pos_cold == 0))
vday = (vts + 10800) // 86400
res = {}
keep = {}
for tag, cols in [
    ('sim', SIM),
    ('sim+full', SIM + [c for c in feats if c.endswith('_full')]),
    ('sim+k7', SIM + [c for c in feats if c.endswith('_k7')]),
    ('sim+full_nouni', SIM + [c for c in feats if c.endswith('_full') and not c.startswith('uni')]),
]:
    s = probe(cols, tag)
    n_ = ndcg(s)
    keep[tag] = s
    res[tag] = dict(
        all=float(n_[scored].mean()),
        cold_pos=float(n_[allcold].mean()),
        warm_pos=float(n_[allwarm].mean()),
        folds=[float(n_[scored & ((vu * 2654435761 % 2 == 0) == bool(k))].mean()) for k in (0, 1)],
        days=[float(n_[scored & (vday == d_)].mean()) for d_ in np.unique(vday)],
        per_feed=n_,
    )
    P(
        f'probe {tag:16s} all {res[tag]["all"]:.5f} | all-cold-positive feeds ({len(allcold)}) {res[tag]["cold_pos"]:.5f} | all-warm ({len(allwarm)}) {res[tag]["warm_pos"]:.5f} | folds {res[tag]["folds"]} | days {res[tag]["days"]}'
    )
for tag in ['sim+full', 'sim+k7', 'sim+full_nouni']:
    d = (res[tag]['per_feed'] - res['sim']['per_feed'])[scored]
    dc = (res[tag]['per_feed'] - res['sim']['per_feed'])[allcold]
    P(
        f'gain {tag} - sim: {d.mean():+.5f} +- {d.std() / np.sqrt(len(d)):.5f} | all-cold-positive feeds {dc.mean():+.5f} +- {dc.std() / np.sqrt(len(dc)):.5f}'
    )
np.savez_compressed(
    OUT / 'p1_val.npz',
    feed_id=np.repeat(vf['feed_id'], M),
    item_id=vc['item'],
    cold=cold,
    **{k: v_.astype(np.float16) for k, v_ in feats.items() if k.startswith(('pmi', 'uni'))},
    probe_sim=keep['sim'].astype(np.float32),
    probe_full=keep['sim+full'].astype(np.float32),
    probe_k7=keep['sim+k7'].astype(np.float32),
)
P('saved', OUT / 'p1_val.npz')
