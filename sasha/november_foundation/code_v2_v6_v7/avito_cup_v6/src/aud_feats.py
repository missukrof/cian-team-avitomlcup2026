"""v6: «аудитория товара» — межленточные признаки кандидата по историям всех частей, без утечки своих событий.
Протокол как у pop.py версии 2: одна история на человека (из его последней ленты), люди делятся на половины по хешу user_id,
лента берёт таблицы чужой половины. Для товара считаем средние по людям, у которых он есть в истории:
  A_u  — средний эмбеддинг пользователя;   A_h — средний центроид истории;   A_u2 — то же, что A_u, но только события типов >= 2.
Признаки кандидата (3 столбца, 0 = у товара нет аудитории, иначе 3·(1 + cos) в [0, 6]):
  aud_u  = cos(A_u[товар], эмбеддинг пользователя ленты)
  aud_h  = cos(A_h[товар], центроид истории ленты)
  aud_u2 = cos(A_u2[товар], эмбеддинг пользователя ленты)
Выход: <папка>/{train,val,test}_cv.npy (float16, N×3) — подключается как дополнительные столбцы к счётчикам (--pop 9).
python aud_feats.py <папка>"""

import os, sys, time, resource, numpy as np, scipy.sparse as sp

resource.setrlimit(resource.RLIMIT_AS, (105 << 30, 105 << 30))
sys.path.insert(0, './tmp/v6_kek/cup3src')
from lib import load, emb_table

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
P = lambda *a: print(*a, f'[{time.time() - t0:.0f}s]', flush=True)
parts = ['train', 'val', 'test']
ds = [
    load(
        p,
        ['h_item', 'h_et', 'h_eidx', 'h_len', 'c_item', 'c_len', 'user_id', 'ts', 'uemb']
        + (['c_y'] if p == 'val' else []),
    )
    for p in parts
]
cat = lambda k: np.concatenate([np.asarray(d[k]) for d in ds])
half = lambda u: ((u.astype(np.int64) * 2654435761) >> 13) & 1
u = cat('user_id').astype(np.int64)
ts = cat('ts').astype(np.int64)
hf = half(u)
nf = len(u)
hl = cat('h_len').astype(np.int64)
ho = np.r_[0, np.cumsum(hl)]
cl = cat('c_len').astype(np.int64)
co = np.r_[0, np.cumsum(cl)]
nrm = lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)
UE = nrm(cat('uemb').astype(np.float32))
he = cat('h_eidx')
hi = cat('h_item')
het = cat('h_et')
P('загружено: лент', nf, 'событий', len(hi))
# центроид истории каждой ленты
E = emb_table()
HC = np.zeros((nf, 128), np.float32)
step = 15000
for a in range(0, nf, step):
    b = min(a + step, nf)
    s, t = ho[a], ho[b]
    if t == s:
        continue
    e = np.asarray(he[s:t]).astype(np.int64)
    ok = e >= 0
    x = nrm(np.asarray(E[np.maximum(e, 0)]).astype(np.float32)) * ok[:, None]
    L = hl[a:b]
    nz = L > 0
    st = (ho[a:b] - s)[nz]
    HC[a:b][nz] = np.add.reduceat(x, st, axis=0)
    if (a // step) % 40 == 0:
        P('  центроиды', a, 'из', nf)
HC = nrm(HC)
P('центроиды историй готовы')
# одна история на человека — из его последней ленты
o = np.lexsort((ts, u))
last = np.r_[u[o][1:] != u[o][:-1], True]
sel = np.sort(o[last])
ns = len(sel)
L = hl[sel]
tot = int(L.sum())
idx = np.repeat(ho[sel] - np.r_[0, np.cumsum(L)[:-1]], L) + np.arange(tot)
x = hi[idx].astype(np.int64)
et = het[idx]
s = np.repeat(np.arange(ns, dtype=np.int32), L)
sh = np.repeat(hf[sel], L).astype(np.int8)
del idx
P('истории собраны: людей', ns, 'событий', tot)
ci = cat('c_item').astype(np.int64)
cu = np.unique(ci)
cidx = np.searchsorted(cu, ci).astype(np.int32)
nc = len(ci)
j = np.searchsorted(cu, x)
j[j >= len(cu)] = 0
valid = (cu[j] == x) & (x > 0)
j = j.astype(np.int32)
del x
P('товаров-кандидатов', len(cu), 'событий по ним', int(valid.sum()))
cf = np.repeat(np.arange(nf, dtype=np.int32), cl)
ch = np.repeat(hf, cl).astype(np.int8)
F = np.zeros((nc, 3), np.float16)
U1, U2 = UE[sel], HC[sel]


def fill(col, M, Uv, Fv, X):
    """столбец col для кандидатов лент половины 1-X по таблице половины X"""
    A = np.asarray(M @ Uv, dtype=np.float32)
    cnt = np.asarray(M.getnnz(axis=1)).ravel()
    P(f'  таблица: столбец {col}, половина {X}, товаров с аудиторией {int((cnt > 0).sum())}')
    for a in range(0, nc, 3_000_000):
        b = min(a + 3_000_000, nc)
        m = np.flatnonzero(ch[a:b] == 1 - X) + a
        if len(m) == 0:
            continue
        it = cidx[m]
        v = A[it]
        n = np.linalg.norm(v, axis=1)
        cs = (v * Fv[cf[m]]).sum(1) / np.maximum(n, 1e-6)
        F[m, col] = np.where(cnt[it] > 0, 3.0 * (1.0 + cs), 0.0).astype(np.float16)
    del A


for X in (0, 1):
    mh = valid & (sh == X)
    M = sp.csr_matrix((np.ones(int(mh.sum()), np.float32), (j[mh], s[mh])), shape=(len(cu), ns))
    M.sum_duplicates()
    M.data[:] = 1.0
    P('половина', X, 'пар товар-человек', M.nnz)
    fill(0, M, U1, UE, X)
    fill(1, M, U2, HC, X)
    m2 = mh & (et >= 2)
    M = sp.csr_matrix((np.ones(int(m2.sum()), np.float32), (j[m2], s[m2])), shape=(len(cu), ns))
    M.sum_duplicates()
    M.data[:] = 1.0
    fill(2, M, U1, UE, X)
    del M
    P('половина', X, 'готова')
a = 0
for p, d in zip(parts, ds):
    n = int(np.asarray(d['c_len']).astype(np.int64).sum())
    np.save(f'{OUT}/{p}_cv.npy', F[a : a + n])
    P(
        p,
        'записано',
        n,
        'доля без аудитории по столбцам',
        [round(float((F[a : a + n, k] == 0).mean()), 3) for k in range(3)],
    )
    a += n
# проверка сигнала на val: корреляция с кликом внутри ленты
n0 = int(np.asarray(ds[0]['c_len']).astype(np.int64).sum())
nv = int(np.asarray(ds[1]['c_len']).astype(np.int64).sum())
yv = np.asarray(ds[1]['c_y']).astype(np.float64)
fv = np.repeat(np.arange(len(ds[1]['c_len'])), np.asarray(ds[1]['c_len']).astype(np.int64))
Fv = F[n0 : n0 + nv].astype(np.float64)


def infeed(xx, yy, msk):
    g = fv[msk]
    nn = np.maximum(np.bincount(g), 1)
    xc = xx[msk] - (np.bincount(g, weights=xx[msk]) / nn)[g]
    yc = yy[msk] - (np.bincount(g, weights=yy[msk]) / nn)[g]
    return float((xc * yc).sum() / np.sqrt((xc * xc).sum() * (yc * yc).sum() + 1e-12))


for k, nm in enumerate(('aud_u', 'aud_h', 'aud_u2')):
    ok = Fv[:, k] > 0
    P(
        f'val {nm}: покрытие {ok.mean():.3f}; корреляция с кликом внутри ленты (покрытые) {infeed(Fv[:, k], yv, ok):+.4f}; CTR покрытых {yv[ok].mean():.4f}, непокрытых {yv[~ok].mean():.4f}'
    )
P('DONE')
