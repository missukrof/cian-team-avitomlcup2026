"""v6 21.11 p81: прибор на отложенных лентах train — что дают сети с признаками будущих показов (X2) там, где покрытие как у test.
Отложенные ленты: 3 000 000…3 150 000 в порядке файла train — случайная по времени выборка, 150 тыс. лент, 11,7 млн строк, покрытие строк 23,6 %;
лент с покрытием >= 20 % строк — 60 % (public 66,6 %, private 27,8 %, val 13,8 %). Сети учились на первых 3,0 млн лент (--train_feeds 3000000 --hold 150000)
и писали предсказания на отложенных в runs/<сеть>/hold.npy. Поправка M1 — столбец corr файла признаков (индекс 30, z-единицы val), берётся как есть для всех строк.
python p81_hold.py <сети с X2 ...> -- <сети без X2 ...>
Вопросы: (1) одиночные сети по покрытию; (2) оптимальный вес поправки M1 рядом с сетью без X2 и с сетью с X2; (3) пары сетей: две без X2 (контроль на эффект ансамбля),
одна с X2 и одна без, две с X2 — с поправкой и без; (4) доля веса сетей с X2 в смеси — оптимум по покрытию (аналог оси «семейство без признаков ↔ группа с признаками»).
NDCG по лентам, Δ ×1e-4 ± ошибка среднего по лентам (парные разности)."""

import sys, os, time, numpy as np

t0 = time.time()
P = lambda *a: print(*a, flush=True)
args = sys.argv[1:]
sep = args.index('--') if '--' in args else len(args)
KX = args[:sep]
K0 = args[sep + 1 :]
RUNS = os.environ.get('RUNS', os.path.expandvars('$SASHA_STORE/avito_cup_v6/runs'))
D = os.path.expanduser('./cup3/data/train')
LO = 3000000
have = lambda n: os.path.exists(f'{RUNS}/{n}/hold.npy')
P('нет hold.npy у:', ' '.join(n for n in KX + K0 if not have(n)) or '—')
KX = [n for n in KX if have(n)]
K0 = [n for n in K0 if have(n)]
assert KX or K0, 'нет ни одной сети с hold.npy'
cl_all = np.load(f'{D}/c_len.npy').astype(np.int64)
off_all = np.concatenate([[0], np.cumsum(cl_all)])
S = {n: np.load(f'{RUNS}/{n}/hold.npy').astype(np.float64).ravel() for n in KX + K0}
nrows = len(next(iter(S.values())))
assert all(len(v) == nrows and np.isfinite(v).all() for v in S.values()), {n: len(v) for n, v in S.items()}
a = int(off_all[LO])
hi = int(np.searchsorted(off_all, a + nrows))
assert off_all[hi] - a == nrows, 'длина hold.npy не ложится на границы лент'
b = a + nrows
nf = hi - LO
cl = cl_all[LO:hi]
off = np.concatenate([[0], np.cumsum(cl)])
fid = np.repeat(np.arange(nf), cl)
y = np.asarray(np.load(f'{D}/c_y.npy', mmap_mode='r')[a:b]).astype(np.float64)
X = np.asarray(np.load('./tmp/v6_kek/x2/train_x2_all_i8.npy', mmap_mode='r')[a:b])
cov = X[:, 36] > 0
cz = X[:, 30].astype(np.float64) / 25.0
u, cnt = np.unique(X[~cov, 30], return_counts=True)
c0 = float(u[np.argmax(cnt)]) / 25.0
P(
    f'отложенные ленты: {nf}, строк {nrows}, кликов {int(y.sum())}; покрыто строк {cov.mean():.4f}; corr у непокрытых строк: {len(u)} значений, самое частое {c0:+.2f} (доля {cnt.max() / cnt.sum():.4f})'
)
corr = cz  # поправка M1 как есть: она определена у всех строк (у непокрытых — 142 разных значения, это не константа), в стаке так же
P(
    f'corr: у покрытых строк среднее {cz[cov].mean():+.3f}, sd {cz[cov].std():.3f}; у непокрытых среднее {cz[~cov].mean():+.3f}, sd {cz[~cov].std():.3f}'
)
fsum = lambda v: np.add.reduceat(v, off[:-1])
fc = fsum(cov.astype(np.float64)) / cl
SEG = [
    ('все', np.ones(nf, bool)),
    ('< 20 %', fc < 0.2),
    ('20–45 %', (fc >= 0.2) & (fc < 0.45)),
    ('>= 45 %', fc >= 0.45),
]
P('доли лент по покрытию строк:', ', '.join(f'{nm} {m.mean():.3f}' for nm, m in SEG[1:]))


def zf(s):
    m = fsum(s) / cl
    v = fsum(s * s) / cl - m * m
    sd = np.sqrt(np.maximum(v, 1e-12))
    return (s - m[fid]) / sd[fid]


rng = np.random.default_rng(0)
tie = rng.random(nrows)
disc_cum = np.concatenate([[0], np.cumsum(1.0 / np.log2(np.arange(int(cl.max())) + 2.0))])
npos = fsum(y).astype(np.int64)
idcg = disc_cum[npos]
rank0 = np.arange(nrows) - np.repeat(off[:-1], cl)
disc = 1.0 / np.log2(rank0 + 2.0)
fkey = fid.astype(np.float64) * 256.0
tie7 = tie * 1e-7


def nd(score):
    # сортировка внутри ленты одним ключом: номер ленты · 256 − скор (скоры — z-единицы, по модулю заведомо меньше 100), связи — малым шумом
    o = np.argsort(fkey - np.clip(score, -100.0, 100.0) + tie7, kind='stable')
    dcg = np.add.reduceat(y[o] * disc, off[:-1])
    return np.where(idcg > 0, dcg / np.maximum(idcg, 1e-12), 0.0)


def lev(x):
    return ' | '.join(f'{x[m].mean():.5f}' for _, m in SEG)


def dif(x, r):
    return ' | '.join(
        '{0:+6.1f}±{1:3.1f}'.format((x - r)[m].mean() * 1e4, (x - r)[m].std(ddof=1) / np.sqrt(m.sum()) * 1e4)
        for _, m in SEG
    )


Z = {n: zf(v) for n, v in S.items()}
ND = {}
P('\n== 1. одиночные сети: NDCG ' + ' | '.join(nm for nm, _ in SEG))
for n in K0 + KX:
    ND[n] = nd(Z[n])
    P(f'  {"без X2" if n in K0 else "с X2  "} {n:<30} {lev(ND[n])}')
ndc = nd(corr + 1e-9 * tie)
P(f'  только поправка M1 (без сети)          {lev(ndc)}')
if K0 and KX:
    for k in KX:
        for n in K0:
            P(f'  {k} − {n}: {dif(ND[k], ND[n])}')
AW = (
    0.0,
    0.02,
    0.04,
    0.06,
    0.08,
    0.1,
    0.15,
    0.2,
    0.3,
    0.5,
)  # в стаке вес M1 0,67 сырых единиц = 0,20 z-единиц corr при sd смеси ≈ 3,5–4, то есть ≈ 0,05 на единичную базу


def best_a(base, tag):
    """скан веса поправки рядом с базой (z внутри ленты); возвращает (лучший вес по всем лентам, NDCG по лентам при нём, таблица)"""
    out = [(aw, nd(base + aw * corr)) for aw in AW]
    j = int(np.argmax([x.mean() for _, x in out]))
    P(f'  {tag}: ' + '; '.join(f'a {aw}: {x.mean():.5f}' for aw, x in out) + f'  → лучший a {out[j][0]}')
    for nm, m in SEG[1:]:
        jj = int(np.argmax([x[m].mean() for _, x in out]))
        P(f'      {nm}: лучший a {out[jj][0]} ({out[jj][1][m].mean():.5f}; при a 0 — {out[0][1][m].mean():.5f})')
    return out[j][0], out[j][1], out


P('\n== 2. вес поправки M1 рядом с одной сетью')
B = {}
for n in K0[:2] + KX[:2]:
    B[n] = best_a(Z[n], ('без X2 ' if n in K0 else 'с X2   ') + n)
if K0 and KX:
    P('  сеть с X2 против «сеть без X2 + поправка с лучшим весом»:')
    for k in KX[:2]:
        for n in K0[:2]:
            P(f'    {k} (a 0) − [{n} + поправка]: {dif(ND[k], B[n][1])};   обе с лучшим весом: {dif(B[k][1], B[n][1])}')
m0 = zf(np.mean([Z[n] for n in K0], 0)) if K0 else None
mk = zf(np.mean([Z[n] for n in KX], 0)) if KX else None
if len(K0) >= 2 or len(KX) >= 2 or (K0 and KX):
    P('\n== 3. пары сетей (среднее z, снова нормированное) — с поправкой с лучшим весом')
    PR = {}
    if len(K0) >= 2:
        PR['две без X2'] = best_a(zf(Z[K0[0]] + Z[K0[1]]), 'две без X2        ')
    if K0 and KX:
        PR['без X2 + с X2'] = best_a(zf(Z[K0[0]] + Z[KX[0]]), 'одна без X2 + одна с X2')
    if len(KX) >= 2:
        PR['две с X2'] = best_a(zf(Z[KX[0]] + Z[KX[1]]), 'две с X2          ')
    if 'две без X2' in PR:
        for nm in ('без X2 + с X2', 'две с X2'):
            if nm in PR:
                P(f'  [{nm}] − [две без X2], обе с лучшей поправкой: {dif(PR[nm][1], PR["две без X2"][1])}')
        P(
            f'  эффект ансамбля: [две без X2] − [одна без X2], обе с лучшей поправкой: {dif(PR["две без X2"][1], B[K0[0]][1])}'
        )
if m0 is not None and mk is not None:
    P(
        '\n== 4. доля веса сетей с X2 в смеси (w · семейство с X2 + (1 − w) · семейство без X2) + поправка с лучшим весом для каждой доли'
    )
    R = {}
    for w in (0.0, 0.25, 0.5, 0.625, 0.75, 0.875, 1.0):
        base = zf(w * mk + (1 - w) * m0)
        out = [(aw, nd(base + aw * corr)) for aw in AW]
        j = int(np.argmax([x.mean() for _, x in out]))
        R[w] = out[j]
        P(f'  w {w:5.3f}: лучший a {out[j][0]:4.2f}; NDCG {lev(out[j][1])}')
    ref = R[0.75][1]
    P('  разности к w 0,75 (по покрытию):')
    for w in R:
        if w != 0.75:
            P(f'    w {w:5.3f}: {dif(R[w][1], ref)}')
    P('  то же при общем весе поправки (лучший для w 0,75):')
    a75 = R[0.75][0]
    for w in (0.0, 0.5, 0.625, 0.875, 1.0):
        x = nd(zf(w * mk + (1 - w) * m0) + a75 * corr)
        P(f'    w {w:5.3f}: {dif(x, ref)}')
P(f'P81_DONE ({time.time() - t0:.0f} с)')
