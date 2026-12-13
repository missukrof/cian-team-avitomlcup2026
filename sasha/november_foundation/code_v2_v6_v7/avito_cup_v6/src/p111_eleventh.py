"""v6 22.11 p111: что добавляет большой группе с X2 одиннадцатая сеть другого вида. Отложенные ленты train 3,0–3,15 млн (150 тыс.).
Группа — все честные сети с X2 (как в p110). Кандидаты: сеть соседней сессии R2 (журнал + X2 + pop14), мои сети с pop14 (тот же перекос от будущих совместных просмотров,
но без журнала — контроль), сети слабых рецептов (обычная «ещё одна сеть»). Смесь (1 − a) · группа + a · сеть, a = 1/11 (равный вес), 0,2 и 0,3 — к одной группе.
У pop14 на отложенных лентах утечка будущих совместных просмотров (p98: +24 у лент 06–08.09 → ≈ +4 у последних дней train), поэтому главный столбец — блок 17–19.09.
Столбцы: все | поздние 70 % | блок 17–19.09 | блок 17–19.09, поздние 70 % | покрытие < 20 %.
python p111_eleventh.py"""

import sys, os, glob, re, time, itertools, numpy as np

t0 = time.time()
P = lambda *a: print(*a, flush=True)
RUNS = os.path.expandvars('$SASHA_STORE/avito_cup_v6/runs')
D = os.path.expanduser('./cup3/data/train')
LO = 3000000
cl_all = np.load(f'{D}/c_len.npy').astype(np.int64)
off_all = np.concatenate([[0], np.cumsum(cl_all)])
ts_all = np.load(f'{D}/ts.npy').astype(np.int64)
a = int(off_all[LO])
hi = LO + 150000
b = int(off_all[hi])
nrows = b - a
nf = hi - LO
cl = cl_all[LO:hi]
off = np.concatenate([[0], np.cumsum(cl)])
fid = np.repeat(np.arange(nf), cl)
ts = ts_all[LO:hi]
y = np.asarray(np.load(f'{D}/c_y.npy', mmap_mode='r')[a:b]).astype(np.float64)
X = np.load('./tmp/v6_kek/x2/train_x2_all_i8.npy', mmap_mode='r')
cov = np.asarray(X[a:b, 36]) > 0
fsum = lambda v: np.add.reduceat(v, off[:-1])
fc = fsum(cov.astype(np.float64)) / cl
day_all = (ts_all + 3 * 3600) // 86400
d0 = int(day_all.min())
day = (ts + 3 * 3600) // 86400 - d0
bstart = np.where(day <= 3, 0, np.where(day <= 8, 4, 11))
blen = np.where(day <= 3, 4, np.where(day <= 8, 5, 3))
pos = ((ts + 3 * 3600) - (d0 + bstart) * 86400) / (blen * 86400.0)
SEG = [
    ('все', np.ones(nf, bool)),
    ('поздние 70 %', pos >= 0.30),
    ('блок 17–19.09', day >= 11),
    ('блок 17–19.09, поздние 70 %', (day >= 11) & (pos >= 0.30)),
    ('покрытие < 20 %', fc < 0.2),
]


def zf(s):
    m = fsum(s) / cl
    v = fsum(s * s) / cl - m * m
    sd = np.sqrt(np.maximum(v, 1e-12))
    return (s - m[fid]) / sd[fid]


rng = np.random.default_rng(0)
tie7 = rng.random(nrows) * 1e-7
disc_cum = np.concatenate([[0], np.cumsum(1.0 / np.log2(np.arange(int(cl.max())) + 2.0))])
npos = fsum(y).astype(np.int64)
idcg = disc_cum[npos]
rank0 = np.arange(nrows) - np.repeat(off[:-1], cl)
disc = 1.0 / np.log2(rank0 + 2.0)
fkey = fid.astype(np.float64) * 256.0


def nd(score):
    o = np.argsort(fkey - np.clip(score, -100.0, 100.0) + tie7, kind='stable')
    dcg = np.add.reduceat(y[o] * disc, off[:-1])
    return np.where(idcg > 0, dcg / np.maximum(idcg, 1e-12), 0.0)


lev = lambda x: ' | '.join(f'{x[m].mean():.5f}' for _, m in SEG)
dif = lambda x, r: ' | '.join(
    '{0:+6.1f}±{1:3.1f}'.format((x - r)[m].mean() * 1e4, (x - r)[m].std(ddof=1) / np.sqrt(m.sum()) * 1e4)
    for _, m in SEG
)
PAT = re.compile(r'^v6k_(x2|nox2)_(?:(.+)_)?pd045_drop00_h_s(\d+)$')
BAD = re.compile(r'pop14|d384|xd0|le3|pd03|aux')
G = []
Z = {}
C = []
for f in sorted(glob.glob(f'{RUNS}/*/hold.npy')):
    n = os.path.basename(os.path.dirname(f))
    v = np.load(f, mmap_mode='r')
    if v.size != nrows:
        continue
    v = np.asarray(v).astype(np.float64).ravel()
    if not np.isfinite(v).all():
        continue
    m = PAT.match(n)
    if m and m.group(1) == 'x2' and not BAD.search(m.group(2) or ''):
        G.append(n)
        Z[n] = zf(v)
    elif 'nox2' not in n:
        C.append(n)
        Z[n] = zf(v)
P('столбцы: ' + ' | '.join(nm for nm, _ in SEG))
P('лент: ' + ' | '.join(str(int(m.sum())) for _, m in SEG))
P(f'группа ({len(G)}): ' + ' '.join(G))
zg = zf(np.mean([Z[n] for n in G], 0))
xg = nd(zg)
P(f'группа: {lev(xg)}')
P('\nодиночные сети-кандидаты, к группе (минус — слабее группы):')
for n in C:
    P(f'  {n:<38} {lev(nd(Z[n]))}')
for a_ in (1.0 / (len(G) + 1), 0.2, 0.3):
    P(f'\nсмесь (1 − a) · группа + a · сеть, a = {a_:.3f}; к одной группе:')
    for n in C:
        P(f'  {n:<38} {dif(nd(zf((1 - a_) * zg + a_ * Z[n])), xg)}')
b3 = np.flatnonzero(day >= 11)
o3 = b3[np.argsort(ts[b3], kind='stable')]
q3 = np.full(nf, -1)
q3[o3] = (np.arange(len(o3)) * 5) // len(o3)  # блок 17–19.09 по пятым долям времени
Q = [(f'{i + 1}-я пятая', q3 == i) for i in range(5)]
import datetime as _dt

P(
    '\nблок 17–19.09 по пятым долям времени (границы, МСК): '
    + ' | '.join(_dt.datetime.utcfromtimestamp(int(ts[m].min()) + 3 * 3600).strftime('%d.%m %H:%M') for _, m in Q)
    + f'; лент в доле {int(Q[0][1].sum())}; покрытие >= 20 %: '
    + ' | '.join(f'{(fc[m] >= 0.2).mean():.2f}' for _, m in Q)
)
difq = lambda x, r: ' | '.join(
    '{0:+6.1f}±{1:3.1f}'.format((x - r)[m].mean() * 1e4, (x - r)[m].std(ddof=1) / np.sqrt(m.sum()) * 1e4) for _, m in Q
)
for a_ in (1.0 / (len(G) + 1), 0.2):
    P(f'  a = {a_:.3f}:')
    for n in C:
        if 'pop14' in n:
            P(f'    {n:<38} {difq(nd(zf((1 - a_) * zg + a_ * Z[n])), xg)}')
JN = [n for n in C if n.startswith('arch_')]  # сети соседней сессии с журналом: вместе, как семейство
if len(JN) >= 2:
    zj = zf(np.mean([Z[n] for n in JN], 0))
    xj = nd(zj)
    P(f'\nсети журнала вместе ({len(JN)}): ' + ' '.join(JN))
    P(f'  одни сети журнала: {lev(xj)}   к группе: {dif(xj, xg)}')
    for a_ in (0.1, 0.2, 0.3, 0.4, 0.5):
        xa = nd(zf((1 - a_) * zg + a_ * zj))
        P(f'  (1 − a) · группа + a · журнал, a = {a_}: {dif(xa, xg)}')
        P(f'      по пятым долям блока 17–19.09:        {difq(xa, xg)}')
    for n in JN:
        P(f'  для сравнения одна {n}, a = 0,2: {dif(nd(zf(0.8 * zg + 0.2 * Z[n])), xg)}')
P(f'P111_DONE ({time.time() - t0:.0f} с)')
