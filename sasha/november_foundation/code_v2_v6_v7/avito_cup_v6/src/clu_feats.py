"""v6: счётчики по группам похожих товаров (группа = ближайший центр k-средних по эмбеддингу), протокол как у счётчиков товара версии 1:
только train, люди делятся на половины по хешу user_id, лента train берёт таблицы чужой половины, val/test — два набора (A и B).
4 признака кандидата: log1p(показы группы на товар), log1p(100·CTR группы), log1p(события историй на товар), log1p(«сильные» события типов >= 2 на товар).
Выход: <папка>/train_cv.npy, {val,test}_cv{A,B}.npy (float16, N×4) — дополнительные столбцы к счётчикам товара (--pop 10).
python clu_feats.py <assign.npy> <папка выхода>"""

import os, sys, time, numpy as np

sys.path.insert(0, os.environ.get('CUP3_SRC', os.path.dirname(os.path.abspath(__file__))))
from lib import load

A = np.load(sys.argv[1])
OUT = sys.argv[2]
os.makedirs(OUT, exist_ok=True)
K = int(A.max()) + 1
t0 = time.time()
P = lambda *a: print(*a, f'[{time.time() - t0:.0f}s]', flush=True)
half = lambda u: ((u.astype(np.int64) * 2654435761) >> 13) & 1
N_TR = 81557944
d = load('train', ['c_eidx', 'c_y', 'c_len', 'user_id', 'ts', 'h_eidx', 'h_et', 'h_len'])
u = np.asarray(d['user_id']).astype(np.int64)
ts = np.asarray(d['ts']).astype(np.int64)
hf = half(u)
cl = np.asarray(d['c_len']).astype(np.int64)
hl = np.asarray(d['h_len']).astype(np.int64)
ho = np.r_[0, np.cumsum(hl)]
ce = np.asarray(d['c_eidx']).astype(np.int64)
cc = np.where(ce >= 0, A[np.maximum(ce, 0)], -1)
y = np.asarray(d['c_y']).astype(np.float64)
ch = np.repeat(hf, cl)
size = np.maximum(np.bincount(A[:N_TR], minlength=K), 1).astype(np.float64)
o = np.lexsort((ts, u))
last = np.r_[u[o][1:] != u[o][:-1], True]
sel = np.sort(o[last])
L = hl[sel]
tot = int(L.sum())
idx = np.repeat(ho[sel] - np.r_[0, np.cumsum(L)[:-1]], L) + np.arange(tot)
he = np.asarray(d['h_eidx'])[idx].astype(np.int64)
het = np.asarray(d['h_et'])[idx]
sh = np.repeat(hf[sel], L)
hc = np.where(he >= 0, A[np.maximum(he, 0)], -1)
del idx, he
P('train загружен: кандидатов', len(cc), 'событий историй', tot)
T = []
for X in (0, 1):
    m = (ch == X) & (cc >= 0)
    shows = np.bincount(cc[m], minlength=K).astype(np.float64)
    clk = np.bincount(cc[m], weights=y[m], minlength=K)
    mh = (sh == X) & (hc >= 0)
    hist = np.bincount(hc[mh], minlength=K).astype(np.float64)
    strong = np.bincount(hc[mh & (het >= 2)], minlength=K).astype(np.float64)
    T.append(
        np.stack(
            [
                np.log1p(shows / size),
                np.log1p(100.0 * (clk + 0.5) / (shows + 25.0)),
                np.log1p(hist / size),
                np.log1p(strong / size),
            ],
            1,
        ).astype(np.float32)
    )
    P('таблица половины', 'AB'[X], 'средние', [round(float(v), 3) for v in T[-1].mean(0)])


def feats(c, tab):
    return np.where((c >= 0)[:, None], tab[np.maximum(c, 0)], 0.0).astype(np.float16)


F = np.zeros((len(cc), 4), np.float16)
for X in (0, 1):
    m = ch == X
    F[m] = feats(cc[m], T[1 - X])
np.save(f'{OUT}/train_cv.npy', F)
P('train записан', F.shape)
for p in ('val', 'test'):
    dv = load(p, ['c_eidx'] + (['c_y', 'c_len'] if p == 'val' else []))
    cv = np.asarray(dv['c_eidx']).astype(np.int64)
    c = np.where(cv >= 0, A[np.maximum(cv, 0)], -1)
    for X in (0, 1):
        np.save(f'{OUT}/{p}_cv{"AB"[X]}.npy', feats(c, T[X]))
    P(p, 'записан', len(c))
    if p == 'val':
        yv = np.asarray(dv['c_y']).astype(np.float64)
        fv = np.repeat(np.arange(len(dv['c_len'])), np.asarray(dv['c_len']).astype(np.int64))
        Fv = ((T[0] + T[1]) / 2)[np.maximum(c, 0)].astype(np.float64)
        nn = np.maximum(np.bincount(fv), 1)
        for k, nm in enumerate(('показы группы', 'CTR группы', 'истории группы', 'сильные события группы')):
            xc = Fv[:, k] - (np.bincount(fv, weights=Fv[:, k]) / nn)[fv]
            yc = yv - (np.bincount(fv, weights=yv) / nn)[fv]
            P(
                f'  val {nm}: корреляция с кликом внутри ленты {float((xc * yc).sum() / np.sqrt((xc * xc).sum() * (yc * yc).sum())):+.4f}'
            )
P('DONE')
