"""v6 22.11 p114: третья сеть с X2 в проверке «вперёд по времени» — что добавляет сеть другого вида (R4 соседней сессии: журнал + X2) двум опорным сетям с нуля.
Опорная группа — две сети с нуля (v6l_fw_x2_pd045_drop00_s77, _s78). Кандидаты — все прочие сети с X2 в схеме «вперёд» (arch_fw_*_x2_*, доученная, сети рецепта).
Для каждого кандидата X: группа из трёх поровну (K, K, X) к группе из двух — и то же в смеси 0,75 группа + 0,25 семейство без X2 (все сети без X2 в схеме «вперёд»).
Контроль «обычная третья сеть» — доученная v6l_fw_x2g_* (слабее сети с нуля) и, когда появится, третья сеть с нуля (_s81): выигрыш R4 сверх них — вклад журнала.
Столбцы — как в p104 (8 штук), затем блок 17–19.09 по пятым долям времени: польза журнала должна таять к концу блока (на отложенных лентах внутри периода: +8,9 | +7,9 | +10,6 | +6,0 | +0,2).
python p114_fwd_third.py"""

import sys, os, glob, time, numpy as np

t0 = time.time()
P = lambda *a: print(*a, flush=True)
RUNS = os.path.expandvars('$SASHA_STORE/avito_cup_v6/runs')
D = os.path.expanduser('./cup3/data/train')
LO = 2550000
NH = 600000
B3 = 1789592448
names = sys.argv[1:] or sorted(
    os.path.basename(os.path.dirname(f))
    for f in glob.glob(f'{RUNS}/v6l_fw_*/hold.npy') + glob.glob(f'{RUNS}/arch_fw_*/hold.npy')
)  # arch_fw_* — сети соседней сессии в той же схеме
cl_all = np.load(f'{D}/c_len.npy').astype(np.int64)
off_all = np.concatenate([[0], np.cumsum(cl_all)])
ts_all = np.load(f'{D}/ts.npy').astype(np.int64)
a = int(off_all[LO])
b = int(off_all[LO + NH])
nrows = b - a
nf = NH
cl = cl_all[LO : LO + NH]
off = np.concatenate([[0], np.cumsum(cl)])
fid = np.repeat(np.arange(nf), cl)
ts = ts_all[LO : LO + NH]
y = np.asarray(np.load(f'{D}/c_y.npy', mmap_mode='r')[a:b]).astype(np.float64)
X = np.load('./tmp/v6_kek/x2/train_x2_all_i8.npy', mmap_mode='r')
cov = np.asarray(X[a:b, 36]) > 0
tte = np.asarray(X[a:b, 0]).astype(np.float64) / 25.0
fsum = lambda v: np.add.reduceat(v, off[:-1])
fc = fsum(cov.astype(np.float64)) / cl
sc = fsum(cov.astype(np.float64))
ft = np.where(sc > 0, fsum(tte * cov) / np.maximum(sc, 1), np.nan)
fw = ts >= B3
o3 = np.flatnonzero(fw)[np.argsort(ts[fw], kind='stable')]
r3 = np.full(nf, np.nan)
r3[o3] = (np.arange(len(o3)) + 0.5) / len(o3)
SEG = [
    ('блок 3', fw),
    ('первые 30 %', fw & (r3 < 0.30)),
    ('поздние 70 %', fw & (r3 >= 0.30)),
    ('последняя треть', fw & (r3 >= 0.667)),
    ('покрытие < 20 %', fw & (fc < 0.2)),
    ('покрытие >= 20 %', fw & (fc >= 0.2)),
    ('внутри периода', ~fw),
    ('последние 40 % (как private)', fw & (r3 >= 0.60)),
]
P('столбцы: ' + ' | '.join(nm for nm, _ in SEG))
P('лент: ' + ' | '.join(str(int(m.sum())) for _, m in SEG))
for nm, m in (
    SEG[1:3] + SEG[7:8]
):  # последние 40 % блока по доле покрытых лент совпадают с private (0,28): private «позже» поздних 70 % блока
    P(
        f'  {nm}: лент с покрытием >= 20 % {(fc[m] >= 0.2).mean():.3f} (public 0,667, private 0,277), покрыто строк {cov[np.repeat(m, cl)].mean():.3f} (public 0,254, private 0,147), средний tte_h покрытых лент {np.nanmean(ft[m]):+.2f} (public +1,25, private −0,23)'
    )


def zf(s):
    m = fsum(s) / cl
    v = fsum(s * s) / cl - m * m
    return (s - m[fid]) / np.sqrt(np.maximum(v, 1e-12))[fid]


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
Z = {}
for n in names:
    f = f'{RUNS}/{n}/hold.npy'
    if not os.path.exists(f):
        continue
    v = np.load(f).astype(np.float64).ravel()
    if len(v) != nrows or not np.isfinite(v).all():
        P(f'пропущена {n}: строк {len(v)} вместо {nrows}')
        continue
    Z[n] = zf(v)
kind = lambda n: 'x2g' if '_x2g_' in n else ('x2' if '_x2_' in n else 'nox2')
KK = [n for n in ('v6l_fw_x2_pd045_drop00_s77', 'v6l_fw_x2_pd045_drop00_s78') if n in Z]
assert len(KK) == 2, KK
N0 = [n for n in sorted(Z) if kind(n) == 'nox2' and '_rec_' not in n]
CAND = [n for n in sorted(Z) if kind(n) != 'nox2' and n not in KK and '_rec_' not in n]
q5 = np.full(nf, -1)
q5[o3] = (np.arange(len(o3)) * 5) // len(o3)
Q = [(f'{i + 1}-я пятая', q5 == i) for i in range(5)]
difq = lambda x, r: ' | '.join(
    '{0:+6.1f}±{1:3.1f}'.format((x - r)[m].mean() * 1e4, (x - r)[m].std(ddof=1) / np.sqrt(m.sum()) * 1e4) for _, m in Q
)
P('сети с нуля:', ' '.join(KK))
P(f'без X2 ({len(N0)}):', ' '.join(N0))
P('кандидаты:', ' '.join(CAND))
P('блок по пятым долям времени: лент с покрытием >= 20 %: ' + ' | '.join(f'{(fc[m] >= 0.2).mean():.2f}' for _, m in Q))
zk = zf(np.mean([Z[n] for n in KK], 0))
xk = nd(zk)
z0 = zf(np.mean([Z[n] for n in N0], 0)) if N0 else None
xk0 = nd(zf(0.75 * zk + 0.25 * z0)) if N0 else None
P(f'две сети с нуля: {lev(xk)}')
if N0:
    P(f'две сети с нуля 0,75 + без X2 0,25: {lev(xk0)}')
for n in CAND:
    z3 = zf((Z[KK[0]] + Z[KK[1]] + Z[n]) / 3.0)
    x3 = nd(z3)
    P(f'\n{n} — одна: {lev(nd(Z[n]))}')
    P(f'  третьей в группу, к двум сетям с нуля: {dif(x3, xk)}')
    P(f'      по пятым долям блока:           {difq(x3, xk)}')
    if N0:
        x30 = nd(zf(0.75 * z3 + 0.25 * z0))
        P(f'  то же рядом с семейством без X2:      {dif(x30, xk0)}')
        P(f'      по пятым долям блока:           {difq(x30, xk0)}')
    for a_ in (0.2, 0.5):  # кандидат с другим весом: (1 − a) · группа + a · сеть
        xa = nd(zf((1 - a_) * zk + a_ * Z[n]))
        P(f'  вес сети {a_}: {dif(xa, xk)}')
P(f'P114_DONE ({time.time() - t0:.0f} с)')
