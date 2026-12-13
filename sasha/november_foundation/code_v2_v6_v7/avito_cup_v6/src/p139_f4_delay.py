"""v6 24.11 p139 (kek): выдаёт ли признак f4 (возраст объявления, точность — секунды; у соседней сессии медианная ошибка разности времён 3,84 с) момент,
когда кандидат был подгружен в ленту. Если f4 считается не один раз на всю ленту, а при подгрузке страницы, то у кандидатов, показанных позже, возраст «старше»
на время пролистывания — и по сдвигу можно восстановить порядок страниц, а в полных лентах val и test отличить последнюю (непросмотренную) страницу.
Проверка на train, где место кандидата известно (блок 17–19.09): для строки с объявлением, у которого есть показы до и после неё (в пределах W часов),
ожидаемый f4 на момент ленты — линейная интерполяция по соседним показам; сдвиг δ = (f4 − ожидание) / наклон, в секундах.
Смотрим: δ по месту в ленте (корзины), ранговая корреляция δ с местом внутри ленты, AUC «кандидат в последних 23 % мест» по δ.
python p139_f4_delay.py [W часов = 6]"""

import sys, os, time, numpy as np

t0 = time.time()
P = lambda *a: print(*a, flush=True)
W = float(sys.argv[1]) * 3600 if len(sys.argv) > 1 else 6 * 3600.0
D = os.path.expanduser('./cup3/data/train')
cl = np.load(f'{D}/c_len.npy').astype(np.int64)
ts = np.load(f'{D}/ts.npy').astype(np.int64)
nf = len(cl)
day = (ts + 10800) // 86400
d0 = int(day.min())
selF = (day - d0) >= 11
P(f'лент train {nf}, в блоке 17–19.09: {int(selF.sum())}; ts: {int(ts.min())}…{int(ts.max())}')
m = np.repeat(selF, cl)
fidx = np.repeat(np.arange(nf), cl)[m]
item = np.load(f'{D}/c_item.npy', mmap_mode='r')[m].astype(np.int64)
P(f'строк блока {len(item)} [{time.time() - t0:.0f} с]')
f4 = np.load(f'{D}/c_f.npy', mmap_mode='r')[:, 3][m].astype(np.float64)
pos = np.load(f'{D}/c_pos.npy', mmap_mode='r')[m].astype(np.float64)
y = np.load(f'{D}/c_y.npy', mmap_mode='r')[m].astype(np.float64)
tr = ts[fidx].astype(np.float64)
n = len(item)
P(
    f'f4: min {f4.min():.6f} max {f4.max():.6f}, различных значений в 1 млн строк {len(np.unique(f4[:1000000]))} [{time.time() - t0:.0f} с]'
)
o = np.lexsort((tr, item))
it = item[o]
t = tr[o]
x = f4[o]
same = it[1:] == it[:-1]
dt = (t[1:] - t[:-1])[same]
dx = (x[1:] - x[:-1])[same]
P(
    f'пар соседних показов одного объявления {int(same.sum())}; с Δt > 0: {float((dt > 0).mean()):.3f}; среди них f4 вырос: {float((dx[dt > 0] > 0).mean()):.4f}, не изменился: {float((dx[dt > 0] == 0).mean()):.4f}, упал: {float((dx[dt > 0] < 0).mean()):.4f}'
)
z = dt == 0
P(
    f'пары с Δt = 0 (одна секунда, разные ленты): {int(z.sum())}; f4 совпал точно у {float((dx[z] == 0).mean()):.4f}; |Δf4| медиана {np.median(np.abs(dx[z])):.3e}, p90 {np.quantile(np.abs(dx[z]), 0.9):.3e}'
)
# внутренняя строка тройки: показы того же объявления до и после
k = np.arange(1, n - 1)
ok = (
    (it[k - 1] == it[k])
    & (it[k + 1] == it[k])
    & (t[k - 1] < t[k])
    & (t[k] < t[k + 1])
    & (t[k + 1] - t[k - 1] <= W)
    & (x[k + 1] > x[k - 1])
)
k = k[ok]
sl = (x[k + 1] - x[k - 1]) / (t[k + 1] - t[k - 1])
exp_ = x[k - 1] + sl * (t[k] - t[k - 1])
dl = (x[k] - exp_) / sl  # секунды: > 0 — признак посчитан позже момента ленты
P(f'строк с соседями в окне {W / 3600:.0f} ч: {len(k)} ({len(k) / n:.3f} блока) [{time.time() - t0:.0f} с]')
q = np.quantile(dl, [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99])
P('сдвиг δ, с: квантили 1 / 10 / 25 / 50 / 75 / 90 / 99 %: ' + ' / '.join(f'{v:+.1f}' for v in q))
rows = o[k]
pz = pos[rows]
fz = fidx[rows]
yz = y[rows]
dlc = np.clip(dl, -3600, 3600)
# длина ленты и относительное место
mx = np.zeros(nf)
np.maximum.at(mx, fidx, pos)
rel = pz / np.maximum(mx[fz], 1.0)
P('δ по месту в ленте: корзина мест | строк | медиана δ, с | среднее (обрезано ±1 ч) | доля δ > 30 с | доля δ > 120 с')
for a, b in ((0, 5), (5, 10), (10, 20), (20, 30), (30, 45), (45, 60), (60, 90), (90, 130), (130, 200), (200, 300)):
    s = (pz >= a) & (pz < b)
    if s.sum() < 1000:
        continue
    P(
        f'  {a:>3}–{b:<3}: {int(s.sum()):>9} | {np.median(dl[s]):+8.2f} | {dlc[s].mean():+8.2f} | {float((dl[s] > 30).mean()):.3f} | {float((dl[s] > 120).mean()):.3f}'
    )
P('δ по относительному месту (место / наибольшее место ленты): дециль | медиана δ | среднее | доля δ > 30 с | CTR')
for d in range(10):
    s = (rel >= d / 10) & (rel < (d + 1) / 10 if d < 9 else rel <= 1.0)
    P(
        f'  {d}: {np.median(dl[s]):+8.2f} | {dlc[s].mean():+8.2f} | {float((dl[s] > 30).mean()):.3f} | {yz[s].mean():.4f}'
    )
# ранговая корреляция δ с местом внутри ленты (ленты с >= 8 оценёнными строками)
oo = np.lexsort((pz, fz))
f2 = fz[oo]
st = np.flatnonzero(np.concatenate([[True], f2[1:] != f2[:-1]]))
cnt = np.diff(np.concatenate([st, [len(f2)]]))
big = cnt >= 8


def rank_in(v):
    a = v[oo]
    r = np.empty(len(a))
    o2 = np.lexsort((a, f2))
    r[o2] = np.arange(len(a)) - np.repeat(st, cnt)
    return r


rp = np.arange(len(f2)) - np.repeat(st, cnt)
rd = rank_in(dl)
gid = np.repeat(np.arange(len(st)), cnt)


def corr_g(a, b):
    ma = np.add.reduceat(a, st) / cnt
    mb = np.add.reduceat(b, st) / cnt
    da = a - ma[gid]
    db = b - mb[gid]
    den = np.sqrt(np.add.reduceat(da * da, st) * np.add.reduceat(db * db, st))
    return np.where(den > 0, np.add.reduceat(da * db, st) / np.maximum(den, 1e-12), np.nan)


c = corr_g(rp.astype(np.float64), rd)
P(
    f'ранговая корреляция δ с местом внутри ленты: лент {int(big.sum())}, средняя {np.nanmean(c[big]):+.4f}, медиана {np.nanmedian(c[big]):+.4f}; доля лент с корреляцией > 0,5: {float((c[big] > 0.5).mean()):.3f}'
)
# AUC «кандидат в последних 23 % мест ленты» по δ (по всем оценённым строкам лент длиной >= 30)
s = mx[fz] >= 30
lab = (rel[s] >= 0.77).astype(np.int64)
v = dl[s]
r = np.argsort(np.argsort(v))
n1 = lab.sum()
n0 = len(lab) - n1
P(
    f'AUC «последние 23 % мест» по δ (строки лент >= 30 мест, без нормировки внутри ленты): {(r[lab == 1].sum() - n1 * (n1 - 1) / 2) / (n1 * n0):.4f}; строк {len(lab)}'
)
vv = rd[np.argsort(oo)] / np.maximum(np.repeat(cnt, cnt)[np.argsort(oo)] - 1, 1)
s2 = s & (np.repeat(cnt, cnt)[np.argsort(oo)] >= 8)
lab = (rel[s2] >= 0.77).astype(np.int64)
v = vv[s2]
r = np.argsort(np.argsort(v))
n1 = lab.sum()
n0 = len(lab) - n1
P(
    f'то же по рангу δ внутри ленты (ленты с >= 8 оценёнными строками): {(r[lab == 1].sum() - n1 * (n1 - 1) / 2) / (n1 * n0):.4f}; строк {len(lab)}'
)
# пример: три ленты с наибольшим числом оценённых строк — место и δ
ex = np.argsort(-cnt)[:3]
for e in ex:
    a = st[e]
    b = a + cnt[e]
    P(
        f'пример, лента {int(f2[a])}: (место: δ с) '
        + ' '.join(f'{int(p)}:{d:+.0f}' for p, d in zip(pz[oo][a:b][:40], dl[oo][a:b][:40]))
    )
P(f'P139_DONE [{time.time() - t0:.0f} с]')
