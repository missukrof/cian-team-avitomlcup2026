"""v6 22.11 p113: сдвиг входа X2 между test и блоком 17–19.09 train при одном и том же времени до конца периода.
Строки группируются по времени до конца периода своей ленты (часы). Для каждой группы — средние по строкам: доля покрытых, счётчики показов
(n_fut — будущие, n_past1d — за прошлые сутки, по горизонтам 0–30 мин, 30 мин – 6 ч, 6 ч – 1 сут, 1–4 сут) в исходных единицах log1p (из кодировки int8: z = x / 25, значение = z · sd + mu).
Блок train — отложенные ленты 3,0–3,15 млн с временем >= 17.09 (X2 считаны по пулу 2,8 % лент, как для всего train). python p113_x2_shift.py"""

import os, json, numpy as np

D = os.path.expanduser('./cup3/data')
X2 = './tmp/v6_kek/x2'
P = lambda *a: print(*a, flush=True)
st = json.load(open(f'{X2}/stats.json'))
cols = st['cols']
mu = np.array(st['mu'])
sd = np.array(st['sd'])
SH = ['n_fut', 'n_past1d', 'n_0_30m', 'n_30m_6h', 'n_6h_1d', 'n_1d_4d']
ix = [cols.index(c) for c in SH]
B = [0, 6, 12, 24, 48, 72, 97]


def rows_of(ts, cl, x, name):
    end = ts.max()
    h = np.repeat((end - ts) / 3600.0, cl)
    cov = x[:, 36] > 0
    out = {}
    for a, b in zip(B[:-1], B[1:]):
        m = (h >= a) & (h < b)
        if m.sum() < 1000:
            continue
        v = [float(x[m, j].astype(np.float64).mean() / 25.0 * sd[j] + mu[j]) for j in ix]
        out[(a, b)] = (int(m.sum()), float(cov[m].mean()), v)
    return out


ts = np.load(f'{D}/test/ts.npy').astype(np.int64)
cl = np.load(f'{D}/test/c_len.npy').astype(np.int64)
xt = np.asarray(np.load(f'{X2}/test_x2_i8.npy', mmap_mode='r'))
T = rows_of(ts, cl, xt, 'test')
tsa = np.load(f'{D}/train/ts.npy').astype(np.int64)
cla = np.load(f'{D}/train/c_len.npy').astype(np.int64)
offa = np.concatenate([[0], np.cumsum(cla)])
LO, HI = 3000000, 3150000
m = np.flatnonzero(tsa[LO:HI] >= 1789592448) + LO
Xa = np.load(f'{X2}/train_x2_all_i8.npy', mmap_mode='r')
xb = np.concatenate([np.asarray(Xa[offa[j] : offa[j + 1]]) for j in m])
R = rows_of(tsa[m], cla[m], xb, 'блок')
P(
    'часы до конца периода | строк test / блок | покрыто строк test / блок (отношение) | '
    + ' | '.join(f'{c} test / блок (отн.)' for c in SH)
)
for k in sorted(set(T) & set(R)):
    t, r = T[k], R[k]
    P(
        f'{k[0]:3d}–{k[1]:<3d} | {t[0]:8d} / {r[0]:8d} | {t[1]:.3f} / {r[1]:.3f} ({t[1] / r[1]:.2f}) | '
        + ' | '.join(f'{a:.4f} / {b_:.4f} ({a / b_ if b_ > 1e-6 else float("nan"):.2f})' for a, b_ in zip(t[2], r[2]))
    )
# то же по месту кандидата в ленте (ленты train обрезаны после последнего клика, ленты test — нет): строки с 24–72 ч до конца периода
PB = [0, 10, 30, 60, 100, 301]


def by_pos(ts, cl, x):
    end = ts.max()
    h = np.repeat((end - ts) / 3600.0, cl)
    off = np.concatenate([[0], np.cumsum(cl)])
    pos = np.arange(len(h)) - np.repeat(off[:-1], cl)
    L = np.repeat(cl, cl)
    cov = x[:, 36] > 0
    out = {}
    for a, b in zip(PB[:-1], PB[1:]):
        m = (h >= 24) & (h < 72) & (pos >= a) & (pos < b)
        out[(a, b)] = (
            int(m.sum()),
            float(cov[m].mean()),
            [float(x[m, j].astype(np.float64).mean() / 25.0 * sd[j] + mu[j]) for j in ix[:2]],
        )
    mt = (h >= 24) & (h < 72) & (pos >= L - 3)
    out['последние 3 в ленте'] = (
        int(mt.sum()),
        float(cov[mt].mean()),
        [float(x[mt, j].astype(np.float64).mean() / 25.0 * sd[j] + mu[j]) for j in ix[:2]],
    )
    return out


TP = by_pos(ts, cl, xt)
RP = by_pos(tsa[m], cla[m], xb)
P(
    '\nпо месту в ленте (строки с 24–72 ч до конца периода): место | строк test / блок | покрыто test / блок (отн.) | n_fut test / блок (отн.) | n_past1d test / блок (отн.)'
)
for k in TP:
    t, r = TP[k], RP[k]
    nm = k if isinstance(k, str) else f'{k[0]}–{k[1] - 1}'
    P(
        f'  {nm:<20} | {t[0]:8d} / {r[0]:8d} | {t[1]:.3f} / {r[1]:.3f} ({t[1] / r[1]:.2f}) | '
        + ' | '.join(f'{a:.4f} / {b_:.4f} ({a / b_:.2f})' for a, b_ in zip(t[2], r[2]))
    )
P('P113_DONE')
