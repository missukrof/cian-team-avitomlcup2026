"""v6 22.11 p104: проверка «вперёд по времени». Сети v6l_fw_* учатся только на лентах train 06–14.09 (--day_max 20711, счётчики pop_t — таблицы по лентам до 16.09),
отложенные ленты — номера 2 550 000…3 149 999 (600 тыс.), из них 144,5 тыс. лежат в блоке 17–19.09: для них сеть, счётчики и истории — как для test (только прошлое),
признаки будущих показов X2 — внутри своего блока, как у test. Блок 3 делится по времени, как test: первые 30 % лент — «как public», поздние 70 % — «как private».
Столбцы: блок 3 весь | первые 30 % | поздние 70 % | последняя треть | покрытие < 20 % | покрытие >= 20 % | внутри периода обучения (06–14.09, для сверки со старым прибором) | последние 40 % блока.
Private по доле покрытых лент (0,277) совпадает с последними 40 % блока, а не с поздними 70 % (у них 0,418): аналог private — последний столбец, аналог public — первые 30 %.
Три вида сетей: с X2 с нуля (…_x2_…), с X2 доученные из сети без X2 (…_x2g_…, рецепт G6: 1 эпоха, lr 2e-5; у G6 — на последнем блоке train 17–19.09, здесь — на последних трёх днях до отсечки, 12–14.09), без X2 (…_nox2_…).
Разности — к опорным сетям того же вида (с нуля: v6l_fw_x2_pd045_drop00_*, без X2: v6l_fw_nox2_pd045_drop00_*; доученные — к опоре с нуля), ×1e-4 ± ошибка по лентам.
Сети с «_rec_» в имени — исходная сеть + одна эпоха на последних трёх днях до отсечки (вклад «свежести»): сравниваются со своей исходной.
Затем смеси семейств с X2 (с нуля K, доученные G, оба вместе) с семейством без X2 по доле веса — по тем же столбцам; в семейства идут только опорные рецепты.
В конце — «чистое» сравнение G и K: в смеси сеть без X2, которая не является исходной для доученных (исходная коррелирует со своей доученной и занижает G).
python p104_fwd.py [сеть ...]"""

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
        P(f'нет {f}')
        continue
    v = np.load(f).astype(np.float64).ravel()
    if len(v) != nrows or not np.isfinite(v).all():
        P(f'пропущена {n}: строк {len(v)} вместо {nrows}')
        continue
    Z[n] = zf(v)
ND = {n: nd(z) for n, z in Z.items()}
kind = lambda n: 'x2g' if '_x2g_' in n else ('x2' if '_x2_' in n else 'nox2')
LAB = {'x2': 'с X2 с нуля', 'x2g': 'с X2 доученные', 'nox2': 'без X2'}
FAM = {
    'x2': [n for n in ND if n.startswith('v6l_fw_x2_pd045_drop00_')],
    'x2g': [n for n in ND if n.startswith('v6l_fw_x2g_pd045_drop00_')],
    'nox2': [n for n in ND if n.startswith('v6l_fw_nox2_pd045_drop00_')],
}
ref = {k: (np.mean([ND[n] for n in v], 0) if v else None) for k, v in FAM.items()}
refk = lambda n: 'x2' if kind(n) == 'x2g' else kind(n)
for k in ('x2', 'x2g', 'nox2'):
    if ref[k] is not None:
        P(f'опора {LAB[k]} ({len(FAM[k])} сет.): {lev(ref[k])}')
for n in sorted(ND, key=lambda q: (kind(q), -ND[q][SEG[2][1]].mean())):
    r = ref[refk(n)]
    P(
        f'  {n:<40} {lev(ND[n])}'
        + (f'   к опоре «{LAB[refk(n)]}»: {dif(ND[n], r)}' if (r is not None and n not in FAM[refk(n)]) else '')
    )
if FAM['x2g']:  # доученная сеть против своей исходной (без X2) и против сети с нуля
    P('\nдоученные: к своей исходной сети без X2 (тот же сид)')
    for n in FAM['x2g']:
        b0 = n.replace('_x2g_', '_nox2_')
        if b0 in ND:
            P(f'  {n} − {b0}: {dif(ND[n], ND[b0])}')
fam = lambda k: zf(np.mean([Z[n] for n in FAM[k]], 0))
if FAM['nox2'] and (FAM['x2'] or FAM['x2g']):
    m0 = fam('nox2')
    n0 = nd(m0)
    P(f'\nсемейство без X2 ({len(FAM["nox2"])}): {lev(n0)}')
    GR = []
    if FAM['x2']:
        GR.append(('с нуля K', fam('x2'), len(FAM['x2'])))
    if FAM['x2g']:
        GR.append(('доученные G', fam('x2g'), len(FAM['x2g'])))
    if FAM['x2'] and FAM['x2g']:
        GR.append(
            (
                'G 0,6 + K 0,4 (как в лучшем файле)',
                zf(0.6 * fam('x2g') + 0.4 * fam('x2')),
                len(FAM['x2']) + len(FAM['x2g']),
            )
        )
    B75 = {}
    for lab, mx, k_ in GR:
        nx = nd(mx)
        P(f'семейство с X2 — {lab} ({k_}): {lev(nx)}')
        P(f'  к семейству без X2: {dif(nx, n0)}')
        P(f'  смесь с семейством без X2, доля веса сетей с X2 (разность к доле 0,75):')
        B75[lab] = nd(zf(0.75 * mx + 0.25 * m0))
        for w in (0.0, 0.25, 0.5, 0.625, 0.75, 0.875, 1.0):
            x = nd(zf(w * mx + (1 - w) * m0))
            P(f'    w {w:5.3f}: {lev(x)}   {dif(x, B75[lab])}')
    if len(GR) >= 2:
        P('\nпри доле 0,75: доученные против сетей с нуля, и состав лучшего файла против них')
        P(f'  G − K: {dif(B75[GR[1][0]], B75[GR[0][0]])}')
        if len(GR) == 3:
            P(f'  (G 0,6 + K 0,4) − K: {dif(B75[GR[2][0]], B75[GR[0][0]])}')
            P(f'  (G 0,6 + K 0,4) − G: {dif(B75[GR[2][0]], B75[GR[1][0]])}')
REC = [n for n in ND if '_rec_' in n and n.replace('_rec_', '_') in ND]
if REC:  # сеть + одна эпоха на последних трёх днях до отсечки (без смены входов): вклад «свежести»
    P('\nэпоха на свежих лентах (последние три дня до отсечки): к исходной сети того же сида')
    for n in REC:
        P(f'  {n} − {n.replace("_rec_", "_")}: {dif(ND[n], ND[n.replace("_rec_", "_")])}')
XS = [n for n in ND if kind(n) in ('x2', 'x2g')]
if (
    len(XS) > 1 and FAM['nox2'] and FAM['x2']
):  # одиночные сети с X2 в составе, похожем на стак: 0,75 сети + 0,25 семейства без X2
    m0_ = fam('nox2')
    k0 = sorted(FAM['x2'])[0]
    b0_ = nd(zf(0.75 * Z[k0] + 0.25 * m0_))
    P(f'\nодна сеть с X2 в смеси с семейством без X2 (доля сети 0,75), к такой же смеси с {k0}:')
    for n in sorted(XS):
        if n != k0:
            P(f'  {n:<40} {dif(nd(zf(0.75 * Z[n] + 0.25 * m0_)), b0_)}')
RC = [n for n in ND if n not in FAM['x2'] + FAM['x2g'] + FAM['nox2'] and kind(n) == 'nox2']
if (
    RC and FAM['nox2']
):  # сети без X2 других рецептов (в т. ч. соседней сессии): замена семейства без X2 в смеси при доле 0,75
    GX = [g for g in (('x2', 'K'), ('x2g', 'G')) if FAM[g[0]]]
    if GX:
        P(
            '\nсеть без X2 другого рецепта вместо семейства без X2 в смеси (доля сетей с X2 0,75), к смеси с одной опорной сетью без X2 того же сида или первой опорной:'
        )
        for n in RC:
            sd = n.rsplit('_s', 1)[1]
            b0 = next((q for q in FAM['nox2'] if q.endswith('_s' + sd)), FAM['nox2'][0])
            for k_, lab in GX:
                mx = fam(k_)
                P(
                    f'  {n} вместо {b0}, сети с X2 {lab}: {dif(nd(zf(0.75 * mx + 0.25 * Z[n])), nd(zf(0.75 * mx + 0.25 * Z[b0])))}'
                )
PAR = {n.replace('_x2g_', '_nox2_') for n in FAM['x2g']}
IND = [n for n in sorted(ND) if kind(n) == 'nox2' and '_rec_' not in n and n not in PAR]
if (
    IND and FAM['x2'] and FAM['x2g']
):  # чистое сравнение G и K: доученная сеть = исходная + малая поправка, поэтому исходная в смеси «откатывает» доучивание и занижает G
    P('\nчисто: сеть без X2 в смеси — не исходная ни для одной доученной (исходные: ' + ' '.join(sorted(PAR)) + ')')
    mk = fam('x2')
    mg = fam('x2g')
    mgk = zf(0.6 * mg + 0.4 * mk)
    nk = nd(mk)
    ng = nd(mg)
    for lab, zs in [(n, Z[n]) for n in IND] + (
        [('все независимые вместе (' + str(len(IND)) + ')', zf(np.mean([Z[n] for n in IND], 0)))]
        if len(IND) > 1
        else []
    ):
        bk = nd(zf(0.75 * mk + 0.25 * zs))
        bg = nd(zf(0.75 * mg + 0.25 * zs))
        bgk = nd(zf(0.75 * mgk + 0.25 * zs))
        P(f'  без X2: {lab}')
        P(f'    K + она (0,75 / 0,25): {lev(bk)}   к одним K: {dif(bk, nk)}')
        P(f'    G + она − одни G: {dif(bg, ng)}')
        P(f'    G − K: {dif(bg, bk)}')
        P(f'    (G 0,6 + K 0,4) − K: {dif(bgk, bk)}')
        for lb, mx, b0 in (
            ('K', mk, bk),
            ('G 0,6 + K 0,4', mgk, bgk),
        ):  # кривая по доле веса сетей с X2 — к доле 0,75, два столбца
            cur = []
            for w in (0.5, 0.625, 0.875, 1.0):
                d = dif(nd(zf(w * mx + (1 - w) * zs)), b0).split(' | ')
                cur.append(f'{w:.3f}: {d[0].strip()} | {d[7].strip()}')
            P(f'    {lb} + она, доля сетей с X2 к доле 0,75 (блок 3 | последние 40 %): ' + '; '.join(cur))
XR = sorted(FAM['x2']) + sorted(FAM['x2g'])
if (
    len(XR) >= 3 and IND
):  # пары сетей с X2 равного размера (без эффекта «вторая сеть ансамбля»): K + K, K + G, G + G — в смеси с независимыми сетями без X2
    try:
        zi = zf(np.mean([Z[n] for n in IND], 0))
        res = {}
        solo = {}
        for i in range(len(XR)):
            for j in range(i + 1, len(XR)):
                t = ''.join(sorted(('G' if kind(XR[i]) == 'x2g' else 'K') + ('G' if kind(XR[j]) == 'x2g' else 'K')))
                zp = zf(0.5 * Z[XR[i]] + 0.5 * Z[XR[j]])
                res.setdefault(t, []).append(nd(zf(0.75 * zp + 0.25 * zi)))
                solo.setdefault(t, []).append(nd(zp))
        base = 'KK' if 'KK' in res else sorted(res)[0]
        P(f'\nпары сетей с X2 поровну; без X2 — независимые ({len(IND)}): ' + ' '.join(IND))
        for nm_, rr in (('пара одна', solo), ('пара 0,75 + без X2 0,25', res)):
            rb = np.mean(rr[base], 0)
            P(f'  {nm_}:')
            for t in sorted(rr):
                P(
                    f'    {t} ({len(rr[t])} пар): {lev(np.mean(rr[t], 0))}'
                    + ('' if t == base else f'   к {base}: {dif(np.mean(rr[t], 0), rb)}')
                )
        OT = [
            n for n in sorted(ND) if kind(n) in ('x2', 'x2g') and n not in XR and '_rec_' not in n
        ]  # сети с X2 других рецептов (в т. ч. соседней сессии arch_fw_*_x2_*)
        if OT and 'KK' in res:
            kks = np.mean(solo['KK'], 0)
            kkm = np.mean(res['KK'], 0)
            P(
                '  сеть с X2 другого рецепта в паре с опорной K (среднее по опорным K) — к паре из двух опорных K; строки: пара одна, затем пара 0,75 + без X2 0,25'
            )
            for n in OT:
                ps = np.mean([nd(zf(0.5 * Z[n] + 0.5 * Z[k])) for k in FAM['x2']], 0)
                pm = np.mean([nd(zf(0.75 * zf(0.5 * Z[n] + 0.5 * Z[k]) + 0.25 * zi)) for k in FAM['x2']], 0)
                P(f'    {n}: {dif(ps, kks)}')
                P(f'    {"":<{len(n)}}  {dif(pm, kkm)}')
    except Exception as e:
        P('блок пар не посчитан:', repr(e))
P(f'P104_DONE ({time.time() - t0:.0f} с)')
