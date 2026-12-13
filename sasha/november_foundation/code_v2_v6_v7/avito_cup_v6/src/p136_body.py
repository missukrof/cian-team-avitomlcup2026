RS2 = 'v6k_x2_cat5ld4ssl_pd045_drop00_h_s104 v6k_x2_cat5ld4ssl_pd045_drop00_h_s105'.split()
frs2 = fam(RS2)
early = ~late
# v6 24.11 p136 (тело к голове p115_next.py, строки 1–41): откалиброван ли стак на уровне категорий в полной ленте.
# Повод (p134): у кандидатов, чья категория в ленте представлена одним-двумя объявлениями, CTR на val на 20–30 % выше, чем следует из скора кликов одиночной сети
# (оценка грубая: без поправки на длину ленты). Здесь — честно: вероятность клика = softmax(масштаб · скор стака F1) внутри ленты × число кликов ленты,
# масштаб — по правдоподобию; таблица «факт / ожидание» по числу объявлений категории в ленте и по доле категории; затем поправки
# s + β · h с h = −ln(число объявлений категории в ленте) и h = −ln(доля категории): ΔNDCG к F1 на всём val | ранней | поздней половине и выбор β на одной половине → оценка на другой.
# { sed -n '1,41p' p115_next.py; cat p136_body.py; } > p136_cat_calib.py && python p136_cat_calib.py 0.8 2.5 <K16>
w0 = np.array([PB[k] for k in KEYS])
GF1 = 0.1 * f6 + 0.2 * frs2 + 0.7 * fk16
add0 = PB['lam'] * fu10 + PB['wg'] * GF1
sA = MA @ w0 + add0
sF = MF @ w0 + add0
A0 = ndcg(V, sA + rule + eps)
F0 = ndcg(V, sF + rule + eps)
P(f'-- p136: состав F1 на val: {A0.mean():.5f} | ранняя {A0[early].mean():.5f} | поздняя {F0[late].mean():.5f}')
sz = np.asarray(V.sizes).astype(np.int64)
nF = len(sz)
off = np.concatenate([[0], np.cumsum(sz)])[:-1]
fidv = np.repeat(np.arange(nF), sz)
n = len(fidv)
assert np.allclose(np.add.reduceat(cov, off), fsum(V, cov)), 'строки val не идут подряд по лентам'
cat = np.load(os.path.expanduser('./cup3/data/val/c_cat.npy')).astype(np.int64)[ix]
yv = np.load(os.path.expanduser('./cup3/data/val/c_y.npy')).astype(np.float64)[ix]
assert abs(yv.sum() - float(np.asarray(V.nclk).sum())) < 0.5, (yv.sum(), np.asarray(V.nclk).sum())
key = fidv * 1000 + cat
uq, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
nc = cnt[inv].astype(np.float64)
q = nc / sz[fidv]
ncat = np.bincount(uq // 1000, minlength=nF)
P(
    f'строк {n}, лент {nF}; категорий в ленте: медиана {np.median(ncat):.0f}; доля строк с единственным объявлением категории {float((nc == 1).mean()):.3f}, с числом <= 2: {float((nc <= 2).mean()):.3f}'
)


def psm(s, sc):
    L = sc * s
    mx = np.maximum.reduceat(L, off)[fidv]
    e = np.exp(L - mx)
    return e / np.add.reduceat(e, off)[fidv]


nk = np.add.reduceat(yv, off)
best = None
for sc in (0.1, 0.15, 0.2, 0.3, 0.45, 0.7, 1.0):
    ll = float((yv * np.log(np.maximum(psm(sA, sc), 1e-30))).sum() / yv.sum())
    P(f'  масштаб {sc}: лог-правдоподобие на клик {ll:.4f}')
    if best is None or ll > best[1]:
        best = (sc, ll)
SC = best[0]
pe = psm(sA, SC) * nk[fidv]
P(f'масштаб по правдоподобию: {SC}')


def tab(nm, b, labs):
    P(
        f'  {nm}: корзина | доля строк | CTR факт | ожидание по стаку | факт / ожидание ± ошибка | то же на ранней | поздней половине'
    )
    for k, lab in enumerate(labs):
        m = b == k
        if m.sum() < 2000:
            continue

        def rr(mm):
            a, e = yv[mm].sum(), pe[mm].sum()
            return a / max(e, 1e-9), np.sqrt(max(a, 1.0)) / max(e, 1e-9)

        r = rr(m)
        r1 = rr(m & early[fidv])
        r2 = rr(m & late[fidv])
        P(
            f'    {lab:>9}: {m.mean():.3f} | {yv[m].mean():.4f} | {pe[m].mean():.4f} | {r[0]:.3f} ± {r[1]:.3f} | {r1[0]:.3f} | {r2[0]:.3f}'
        )


tab(
    'число объявлений категории в ленте',
    np.searchsorted([1.5, 2.5, 4.5, 8.5, 16.5, 32.5], nc),
    ['1', '2', '3-4', '5-8', '9-16', '17-32', '33+'],
)
tab(
    'доля категории в ленте',
    np.searchsorted([0.02, 0.05, 0.1, 0.2, 0.4], q),
    ['<2%', '2-5%', '5-10%', '10-20%', '20-40%', '>40%'],
)
# масса категории: ранг категории в ленте по ожидаемой массе кликов
mc = np.bincount(inv, pe, len(uq))
o = np.lexsort((-mc, uq // 1000))
fo = (uq // 1000)[o]
st = np.flatnonzero(np.concatenate([[True], fo[1:] != fo[:-1]]))
c_ = np.diff(np.concatenate([st, [len(o)]]))
rkc = np.empty(len(uq), np.int64)
rkc[o] = np.arange(len(o)) - np.repeat(st, c_)
tab(
    'ранг категории в ленте по массе стака (0 — главная)', np.minimum(rkc[inv], 6), ['0', '1', '2', '3', '4', '5', '6+']
)
m3 = lambda d: '{0:+5.1f}±{1:3.1f}'.format(d.mean() * 1e4, d.std(ddof=1) / np.sqrt(len(d)) * 1e4)
H = {
    '−ln(число объявлений категории)': -np.log(nc),
    '−ln(доля категории)': -np.log(q),
    'ln(масса категории по стаку)': np.log(np.maximum(mc[inv] / np.maximum(nk[fidv], 1e-9), 1e-6)),
}
BET = (-0.4, -0.2, -0.1, -0.05, 0.05, 0.1, 0.2, 0.4, 0.8)
for nm, h in H.items():
    P(f'-- поправка s + β · {nm}: ΔNDCG ×1e-4 к F1, весь val | ранняя | поздняя (скоры вне выборки)')
    res = {}
    for bt in BET:
        a = ndcg(V, sA + bt * h + rule + eps) - A0
        f = ndcg(V, sF + bt * h + rule + eps) - F0
        res[bt] = (a, f)
        P(f'    β {bt:+5.2f}: {m3(a)} | {m3(a[early])} | {m3(f[late])}')
    be = max(BET, key=lambda b_: res[b_][0][early].mean())
    bl = max(BET, key=lambda b_: res[b_][1][late].mean())
    d = np.concatenate([res[be][1][late], res[bl][0][early]])
    P(
        f'    выбор β на ранней ({be:+.2f}) → поздняя {res[be][1][late].mean() * 1e4:+.1f}; на поздней ({bl:+.2f}) → ранняя {res[bl][0][early].mean() * 1e4:+.1f}; вместе {d.mean() * 1e4:+.1f} ± {d.std(ddof=1) / np.sqrt(len(d)) * 1e4:.1f}'
    )
P('P136_DONE')
