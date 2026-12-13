"""v6: счётчики товара «с отставанием по времени» — те же 6 столбцов, что у версии 1 (показы, клики, события историй: все / тип 1 / типы 2–4 / типы 5+),
но вместо деления людей на половины лента train получает статистику только по дням, отстоящим от её дня не меньше чем на g суток (g = 3, 4 или 5,
случайно на ленту): total − окно вокруг дня ленты, с поправкой на число использованных дней. Так train видит счётчики такими же «несвежими»,
какими они приходят на val (3–5 суток после конца train) и test (7–10 суток). Для val/test — статистика по всему train.
Выход: <папка>/{train,val,test}_cnt.npy (float16, N×6, log1p).   python pop_lag.py <папка>"""

import os, sys, time, resource, numpy as np

resource.setrlimit(resource.RLIMIT_AS, (110 << 30, 110 << 30))
sys.path.insert(0, './tmp/v6_kek/cup3src')
from lib import load

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
P = lambda *a: print(*a, f'[{time.time() - t0:.0f}s]', flush=True)
d = load('train', ['c_item', 'c_y', 'c_len', 'ts', 'user_id', 'h_item', 'h_et', 'h_len'])
dv, dt = load('val', ['c_item', 'c_len', 'c_y']), load('test', ['c_item'])
ci = np.asarray(d['c_item']).astype(np.int64)
y = np.asarray(d['c_y']).astype(np.float32)
cl = np.asarray(d['c_len']).astype(np.int64)
n = len(cl)
ts = np.asarray(d['ts']).astype(np.int64)
u = np.asarray(d['user_id']).astype(np.int64)
hl = np.asarray(d['h_len']).astype(np.int64)
ho = np.r_[0, np.cumsum(hl)]
day = (ts + 3 * 3600) // 86400
days = np.unique(day)
nd = len(days)
di = np.searchsorted(days, day)
act = np.bincount(di, minlength=nd) > 5000
P('дней', nd, 'активных', int(act.sum()), 'лент по дням', np.bincount(di, minlength=nd).tolist())
civ, cit = np.asarray(dv['c_item']).astype(np.int64), np.asarray(dt['c_item']).astype(np.int64)
U = np.unique(np.concatenate([np.unique(ci), np.unique(civ), np.unique(cit)]))
m = len(U)
P('товаров-кандидатов всех частей', m)
cix = np.searchsorted(U, ci).astype(np.int32)
cd = np.repeat(di, cl).astype(np.int16)
D = np.zeros((nd, m, 6), np.float32)
for k in range(nd):
    mk = cd == k
    D[k, :, 0] = np.bincount(cix[mk], minlength=m)
    D[k, :, 1] = np.bincount(cix[mk], weights=y[mk], minlength=m)
P('показы и клики по дням готовы')
# события историй: одна история на человека (его последняя лента train), день — день этой ленты
o = np.lexsort((ts, u))
last = np.r_[u[o][1:] != u[o][:-1], True]
sel = np.sort(o[last])
L = hl[sel]
tot = int(L.sum())
idx = np.repeat(ho[sel] - np.r_[0, np.cumsum(L)[:-1]], L) + np.arange(tot)
x = np.asarray(d['h_item'])[idx].astype(np.int64)
et = np.asarray(d['h_et'])[idx]
hd = np.repeat(di[sel], L).astype(np.int16)
del idx
j = np.searchsorted(U, x)
j[j >= m] = 0
ok = (U[j] == x) & (x > 0)
j = j.astype(np.int32)
del x
for k in range(nd):
    mk = ok & (hd == k)
    for c, mm in ((2, mk), (3, mk & (et == 1)), (4, mk & (et >= 2) & (et <= 4)), (5, mk & (et >= 5))):
        D[k, :, c] = np.bincount(j[mm], minlength=m)
TOT = D.sum(0)
P('события историй по дням готовы; всего показов', float(TOT[:, 0].sum()), 'кликов', float(TOT[:, 1].sum()))
# сверка с версией 1 по смыслу: доля кандидатов train с ненулевыми показами в полной таблице
rng = np.random.default_rng(7)
g = rng.integers(3, 6, n).astype(np.int16)  # отставание 3, 4 или 5 суток
F = np.zeros((len(ci), 6), np.float16)
cg = np.repeat(g, cl)
nact = int(act.sum())
for k in range(nd):
    for gg in (3, 4, 5):
        mk = (cd == k) & (cg == gg)
        if not mk.any():
            continue
        win = [q for q in range(nd) if abs(int(days[q]) - int(days[k])) < gg]  # дни внутри окна — по календарю
        used = nact - int(sum(act[q] for q in win))
        if used <= 0:
            continue
        T = (TOT - D[win].sum(0)) * (nact / used)
        F[mk] = np.log1p(np.maximum(T[cix[mk]], 0)).astype(np.float16)
    P('день', int(days[k]), 'готов')
np.save(f'{OUT}/train_cnt.npy', F)
P('train записан; доля нулей показов', round(float((F[:, 0] == 0).mean()), 3))
for nm, c in (('val', civ), ('test', cit)):
    Fv = np.log1p(TOT[np.searchsorted(U, c)]).astype(np.float16)
    np.save(f'{OUT}/{nm}_cnt.npy', Fv)
    P(nm, 'записан; доля нулей показов', round(float((Fv[:, 0] == 0).mean()), 3))
    if nm == 'val':
        yv = np.asarray(dv['c_y']).astype(np.float64)
        fv = np.repeat(np.arange(len(dv['c_len'])), np.asarray(dv['c_len']).astype(np.int64))
        nn = np.maximum(np.bincount(fv), 1)
        for k_, t_ in enumerate(('показы', 'клики', 'истории все', 'тип 1', 'типы 2–4', 'типы 5+')):
            xx = Fv[:, k_].astype(np.float64)
            xc = xx - (np.bincount(fv, weights=xx) / nn)[fv]
            yc = yv - (np.bincount(fv, weights=yv) / nn)[fv]
            P(
                f'  val {t_}: корреляция с кликом внутри ленты {float((xc * yc).sum() / np.sqrt((xc * xc).sum() * (yc * yc).sum())):+.4f}'
            )
P(
    'средние по столбцам: train',
    [round(float(v), 3) for v in F[::50].astype(np.float32).mean(0)],
    'val',
    [round(float(v), 3) for v in np.load(f'{OUT}/val_cnt.npy').astype(np.float32).mean(0)],
)
P('DONE')
