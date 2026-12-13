"""v6 p11: чем верх выдачи прода отличается от низа по близости к истории человека (train, длинные ленты).
По рангу прода: средний макс. косинус к истории, к 10 последним событиям, доля категории кандидата в истории, CTR (до последнего клика).
python p11_prod_top_sim.py"""

import os, sys, numpy as np, resource

resource.setrlimit(resource.RLIMIT_AS, (40 << 30, 40 << 30))
sys.path.insert(0, './tmp/v6_kek/cup3src')
from lib import load

P = lambda *a: print(*a, flush=True)
N_EMB = 81557944 + 2516711 + 4710948
D = os.path.expanduser('./cup3/data')
E = np.memmap(f'{D}/emb_all.i8', np.int8, 'r', shape=(N_EMB, 128))
d = load('train', ['c_len', 'c_y', 'c_pos', 'c_eidx', 'c_cat', 'h_len', 'h_eidx', 'h_cat'])
co, ho = d['c_off'], d['h_off']
cl = np.asarray(d['c_len'])
hl = np.asarray(d['h_len'])
nrm = lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)
bk = [0, 1, 3, 6, 10, 20, 35, 60, 100, 160, 400]
for nm, lo, hi in (('ленты длиной 100–300', 100, 300), ('ленты длиной 20–40', 20, 40)):
    rng = np.random.default_rng(1)
    fs = rng.choice(np.flatnonzero((cl >= lo) & (cl < hi) & (hl >= 20)), 12000, replace=False)
    acc = np.zeros((len(bk) - 1, 6))
    cnt = np.zeros(len(bk) - 1)
    cntb = np.zeros(len(bk) - 1)
    for f in fs:
        s, t = co[f], co[f + 1]
        a, b = ho[f], ho[f + 1]
        pos = np.asarray(d['c_pos'][s:t]).astype(np.int64)
        r = np.argsort(np.argsort(pos))
        y = np.asarray(d['c_y'][s:t]) > 0
        lc = r[y].max()
        ce = np.asarray(d['c_eidx'][s:t]).astype(np.int64)
        he = np.asarray(d['h_eidx'][a:b]).astype(np.int64)
        g = he >= 0
        if g.sum() < 5:
            continue
        S = nrm(np.asarray(E[np.maximum(ce, 0)]).astype(np.float32)) @ nrm(np.asarray(E[he[g]]).astype(np.float32)).T
        sm = S.max(1)
        s10 = S[:, :10].max(1)
        cs = (
            np.asarray(d['c_cat'][s:t]).astype(np.int64)[:, None]
            == np.asarray(d['h_cat'][a:b]).astype(np.int64)[None, :]
        ).mean(1)
        bb = np.digitize(r, bk) - 1
        ok = ce >= 0
        bef = r < lc
        np.add.at(acc[:, 0], bb[ok], sm[ok])
        np.add.at(acc[:, 1], bb[ok], s10[ok])
        np.add.at(acc[:, 2], bb[ok], cs[ok])
        np.add.at(cnt, bb[ok], 1)
        np.add.at(acc[:, 3], bb[ok & bef], y[ok & bef])
        np.add.at(cntb, bb[ok & bef], 1)
        np.add.at(acc[:, 4], bb[ok & bef & ~y], sm[ok & bef & ~y])
        np.add.at(acc[:, 5], bb[ok & bef & ~y], 1)
    P(
        f'== {nm}: ранг | макс. косинус к истории | к 10 последним | доля категории в истории | CTR до последнего клика | косинус некликнутых до последнего клика'
    )
    for j in range(len(bk) - 1):
        if cnt[j] > 0:
            P(
                f'   {bk[j]:>3}-{bk[j + 1] - 1:<3}: {acc[j, 0] / cnt[j]:.4f} | {acc[j, 1] / cnt[j]:.4f} | {acc[j, 2] / cnt[j]:.4f} | {acc[j, 3] / max(cntb[j], 1):.4f} | {acc[j, 4] / max(acc[j, 5], 1):.4f}'
            )
# для сравнения — val: средние по кандидатам
dv = load('val', ['c_len', 'c_eidx', 'c_cat', 'h_len', 'h_eidx', 'h_cat', 'c_y'])
cov, hov = dv['c_off'], dv['h_off']
a0 = np.zeros(3)
n0 = 0
a1 = np.zeros(3)
n1 = 0
for f in np.random.default_rng(2).choice(len(dv['c_len']), 4000, replace=False):
    s, t = cov[f], cov[f + 1]
    a, b = hov[f], hov[f + 1]
    he = np.asarray(dv['h_eidx'][a:b]).astype(np.int64)
    g = he >= 0
    if g.sum() < 5:
        continue
    ce = np.asarray(dv['c_eidx'][s:t]).astype(np.int64)
    y = np.asarray(dv['c_y'][s:t]) > 0
    S = nrm(np.asarray(E[np.maximum(ce, 0)]).astype(np.float32)) @ nrm(np.asarray(E[he[g]]).astype(np.float32)).T
    cs = (
        np.asarray(dv['c_cat'][s:t]).astype(np.int64)[:, None] == np.asarray(dv['h_cat'][a:b]).astype(np.int64)[None, :]
    ).mean(1)
    v = np.stack([S.max(1), S[:, :10].max(1), cs], 1)
    a0 += v[~y].sum(0)
    n0 += (~y).sum()
    a1 += v[y].sum(0)
    n1 += y.sum()
P('== val: некликнутые', [round(float(x), 4) for x in a0 / n0], '| кликнутые', [round(float(x), 4) for x in a1 / n1])
P('DONE')
