"""v6 p9: где стак K3 теряет NDCG на val. Сегменты лент и свойства кликнутого кандидата.
python p9_error_map.py"""

import os, sys, numpy as np, resource

resource.setrlimit(resource.RLIMIT_AS, (50 << 30, 50 << 30))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v6lib import *  # noqa

P = lambda *a: print(*a, flush=True)
N_EMB = 81557944 + 2516711 + 4710948
E = np.memmap(f'{D}/emb_all.i8', np.int8, 'r', shape=(N_EMB, 128))
B = K3()
V = B.V
R = V.raw
sc = B.base_all + B.rule + B.eps
nd = B.n_all
# ранг кандидата в ленте по K3 (0 — верх)
o = np.lexsort((-sc, V.gi))
rk = np.empty(V.n, np.int64)
rk[o] = np.arange(V.n) - np.repeat(V.starts, V.sizes)
# данные cup3 -> строки кэша
cl = np.asarray(LD('val', 'c_len')).astype(np.int64)
off = np.concatenate([[0], np.cumsum(cl)])
hl = np.asarray(LD('val', 'h_len')).astype(np.int64)
hoff = np.concatenate([[0], np.cumsum(hl)])
fidv = np.asarray(LD('val', 'feed_id')).astype(np.int64)
ci = np.asarray(LD('val', 'c_item')).astype(np.int64)
ce = np.asarray(LD('val', 'c_eidx')).astype(np.int64)
cc = np.asarray(LD('val', 'c_cat')).astype(np.int64)
he = LD('val', 'h_eidx')
hc = LD('val', 'h_cat')
het = LD('val', 'h_et')
nrm = lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)
smax = np.zeros(len(ci), np.float32)
s10 = np.zeros(len(ci), np.float32)
incat = np.zeros(len(ci), bool)
catsh = np.zeros(len(ci), np.float32)
for i in range(len(cl)):
    s, t = off[i], off[i + 1]
    a, b = hoff[i], hoff[i + 1]
    if b == a:
        continue
    hh = np.asarray(he[a:b]).astype(np.int64)
    g = hh >= 0
    hcat = np.asarray(hc[a:b]).astype(np.int64)
    incat[s:t] = np.isin(cc[s:t], hcat)
    catsh[s:t] = (cc[s:t, None] == hcat[None, :]).mean(1)
    if g.sum() == 0:
        continue
    S = nrm(np.asarray(E[np.maximum(ce[s:t], 0)]).astype(np.float32)) @ nrm(np.asarray(E[hh[g]]).astype(np.float32)).T
    smax[s:t] = S.max(1)
    gi10 = np.flatnonzero(g)[:10]
    s10[s:t] = S[:, : len(gi10)].max(1)
key = np.repeat(fidv, cl) * (1 << 32) + ci
ko = np.argsort(key)
kc = B.feed * (1 << 32) + B.item
ix = ko[np.searchsorted(key[ko], kc)]
assert np.array_equal(key[ix], kc)
smax, s10, incat, catsh = smax[ix], s10[ix], incat[ix], catsh[ix]
y = V.y > 0
M = V.sizes[V.gi]
rel = rk / np.maximum(M - 1, 1)
gain = 1.0 / np.log2(2.0 + rk)  # вклад клика в DCG
P(
    f'K3 val {nd.mean():.4f}; кликов {int(y.sum())}; средний вклад клика 1/log2(2+ранг) {gain[y].mean():.4f}; медиана ранга клика {np.median(rk[y]):.0f}, относительного {np.median(rel[y]):.3f}'
)
P('A. ленты по сегментам: доля лент, NDCG K3, доля суммарной потери (1 − NDCG)')
loss = 1 - nd


def seg(nm, lab, names):
    P(
        f'  {nm}: '
        + ' | '.join(
            f'{names[j]}: {np.mean(lab == j):.3f}, {nd[lab == j].mean():.4f}, потеря {loss[lab == j].sum() / loss.sum():.3f}'
            for j in range(len(names))
        )
    )


seg('длина ленты', np.digitize(V.sizes, [20, 40, 80, 160]), ['<20', '20-40', '40-80', '80-160', '160+'])
seg('кликов', np.minimum(V.nclk.astype(int), 3) - 1, ['1', '2', '3+'])
seg('история', np.digitize(V.H, [1, 20, 100, 256]), ['0', '1-19', '20-99', '100-255', '256'])
seg('аноним', (V.user == 0).astype(int), ['нет', 'да'])
cold_sh = fsum(V, R['cold'].astype(float)) / V.sizes
seg('доля холодных', np.digitize(cold_sh, [0.15, 0.3, 0.5]), ['<15%', '15-30%', '30-50%', '50%+'])
P(
    'B. клики по свойствам кликнутого: доля кликов, CTR сегмента среди кандидатов, средний вклад 1/log2(2+ранг), медиана относительного ранга по K3'
)


def cseg(nm, lab, names):
    P(
        f'  {nm}: '
        + ' | '.join(
            f'{names[j]}: {np.mean(lab[y] == j):.3f}, CTR {y[lab == j].mean():.4f}, вклад {gain[y & (lab == j)].mean():.3f}, ранг {np.median(rel[y & (lab == j)]):.3f}'
            for j in range(len(names))
        )
    )


cseg('категория клика в истории', incat.astype(int), ['нет', 'да'])
cseg('доля категории в истории', np.digitize(catsh, [1e-9, 0.05, 0.2, 0.5]), ['0', '<5%', '5-20%', '20-50%', '50%+'])
cseg(
    'макс. косинус к истории',
    np.digitize(smax, [0.3, 0.5, 0.7, 0.85, 0.95]),
    ['<0.3', '0.3-0.5', '0.5-0.7', '0.7-0.85', '0.85-0.95', '0.95+'],
)
cseg(
    'макс. косинус к 10 последним',
    np.digitize(s10, [0.3, 0.5, 0.7, 0.85, 0.95]),
    ['<0.3', '0.3-0.5', '0.5-0.7', '0.7-0.85', '0.85-0.95', '0.95+'],
)
cseg('холодный товар', R['cold'].astype(int), ['нет', 'да'])
cseg(
    'f5 (CTR товара), квинтиль в ленте',
    np.minimum((ranks(V, R['f5'].astype(np.float64)) * 5).astype(int), 4),
    ['1', '2', '3', '4', '5'],
)
cseg(
    'f1, квинтиль в ленте',
    np.minimum((ranks(V, R['f1'].astype(np.float64)) * 5).astype(int), 4),
    ['1', '2', '3', '4', '5'],
)
# потенциал: если бы клики сегмента ранжировались как лучшие сегменты
tot = gain[y].sum()
P('C. доля суммарного вклада кликов и «потолок» сегмента:')
for nm, m in (
    ('категории нет в истории', ~incat),
    ('косинус к истории < 0.5', smax < 0.5),
    ('косинус 0.5-0.7', (smax >= 0.5) & (smax < 0.7)),
    ('косинус >= 0.85', smax >= 0.85),
):
    P(
        f'  {nm}: кликов {np.mean(m[y]):.3f}, вклад сейчас {gain[y & m].sum() / tot:.3f}; если поднять их средний вклад до среднего по остальным ({gain[y & ~m].mean():.3f}): NDCG ≈ +{(gain[y & ~m].mean() - gain[y & m].mean()) * (y & m).sum() / V.nF / 1.3:.4f}'
    )
P('DONE')
