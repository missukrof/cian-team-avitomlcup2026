"""v6 p4 (H3): дрейф эмбеддинга товара между таблицами частей как признак (утечка взаимодействий, если эмбеддинг поведенческий).
Для кандидата val: эмбеддинг из таблицы val, из таблицы train (тот же item_id в кандидатах/историях train), из таблицы test.
Признаки: косинус между таблицами; сдвиг близости к эмбеддингу пользователя ленты. Добавкой к K3.
python p4_emb_drift.py"""

import os, sys, numpy as np, resource

resource.setrlimit(resource.RLIMIT_AS, (50 << 30, 50 << 30))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v6lib import *  # noqa

P = lambda *a: print(*a, flush=True)
N_TR, N_VA, N_TE = 81557944, 2516711, 4710948
E = np.memmap(f'{D}/emb_all.i8', np.int8, 'r', shape=(N_TR + N_VA + N_TE, 128))
B = K3()
V = B.V
cl = np.asarray(LD('val', 'c_len')).astype(np.int64)
fidv = np.repeat(np.asarray(LD('val', 'feed_id')).astype(np.int64), cl)
ci = np.asarray(LD('val', 'c_item')).astype(np.int64)
ce = np.asarray(LD('val', 'c_eidx')).astype(np.int64)
P('val c_eidx диапазон', int(ce[ce >= 0].min()), int(ce.max()), '(таблица val: с', N_TR, 'по', N_TR + N_VA, ')')
ue = np.repeat(np.asarray(LD('val', 'uemb')).astype(np.float32), cl, axis=0)
vu = np.unique(ci)


def table(part):
    """эмбеддинг (глобальный индекс) товара val в таблице другой части: по кандидатам и историям части"""
    out = np.full(len(vu), -1, np.int64)
    for ki, ke in (('h_item', 'h_eidx'), ('c_item', 'c_eidx')):
        a = LD(part, ki)
        e = LD(part, ke)
        for s in range(0, len(a), 50_000_000):
            x = np.asarray(a[s : s + 50_000_000]).astype(np.int64)
            j = np.searchsorted(vu, x)
            j[j >= len(vu)] = 0
            m = vu[j] == x
            ee = np.asarray(e[s : s + 50_000_000])[m].astype(np.int64)
            jj = j[m]
            g = ee >= 0
            out[jj[g]] = ee[g]
    return out


nrm = lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)
jv = np.searchsorted(vu, ci)
# выравнивание на строки кэша
key = fidv * (1 << 32) + ci
assert len(np.unique(key)) == len(key)
ko = np.argsort(key)
kc = B.feed * (1 << 32) + B.item
ix = ko[np.searchsorted(key[ko], kc)]
assert np.array_equal(key[ix], kc)
zb = zfeed(V, B.base_all)
ev = nrm(np.asarray(E[np.maximum(ce, 0)]).astype(np.float32))
un = nrm(ue)
su_v = (ev * un).sum(1)
for part in ('train', 'test'):
    t = table(part)[jv]
    ok = (t >= 0) & (ce >= 0)
    eo = nrm(np.asarray(E[np.maximum(t, 0)]).astype(np.float32))
    dcos = (ev * eo).sum(1)
    su_o = (eo * un).sum(1)
    P(
        f'== таблица {part}: покрытие кандидатов val {ok.mean():.4f}; косинус val~{part}: квантили 1/10/50/90 % '
        + ' '.join(f'{np.quantile(dcos[ok], q):.4f}' for q in (0.01, 0.1, 0.5, 0.9)),
        '| точное совпадение',
        round(float((np.abs(dcos[ok] - 1) < 1e-6).mean()), 4),
    )
    sign = 1.0 if part == 'train' else -1.0  # сдвиг «к более поздней таблице»
    feats = {'dcos': dcos, 'dsu': sign * (su_v - su_o), 'su_late': su_v if part == 'train' else su_o}
    d = ev - eo if part == 'train' else eo - ev
    feats['proj_u'] = (nrm(d) * un).sum(1)
    for k, x in feats.items():
        xr = x[ix].astype(np.float64)
        okr = ok[ix]
        z = zcov(V, xr, okr)
        cy = float(np.corrcoef(z[okr], V.y[okr])[0, 1])
        cb = float(np.corrcoef(z[okr], zb[okr])[0, 1])
        q = np.quantile(z[okr], [0.1, 0.3, 0.7, 0.9])
        bq = np.digitize(z, q)
        P(
            f'-- {part}.{k}: корр. с кликом {cy:+.4f}, с K3 {cb:+.3f}; CTR по квинтилям z '
            + ' '.join(f'{V.y[okr & (bq == i)].mean():.4f}' for i in range(5))
        )
        B.show(f'{part}.{k}', z, betas=(-0.2, -0.1, 0.1, 0.2))
P('DONE')
