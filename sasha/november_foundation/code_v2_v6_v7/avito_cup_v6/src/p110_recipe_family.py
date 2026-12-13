"""v6 22.11 p110: сохраняется ли выигрыш рецепта при сложении сетей в семейство. Отложенные ленты train 3,0–3,15 млн (150 тыс.), сети …_h_s*.
Сети группируются по рецепту (часть имени между «v6k_x2_» / «v6k_nox2_» и «_pd045_drop00_h_s»): опорный (пусто), ssl, cat5, ld4, cat5ld4, cat5ld4ssl, …
Для каждого рецепта и размера семейства k (среднее z по сетям) — NDCG, усреднённый по всем подмножествам из k сетей, и разность к опорному рецепту ТОГО ЖЕ размера k.
Если выигрыш одной сети — это снижение шума, он тает с ростом k; если снижение смещения — сохраняется.
Затем: семейство рецепта + опорное семейство (общая группа) к каждому из них; группа с X2 0,75 + семейство без X2 0,25;
пары равного размера — две сети одного рецепта против пары из разных рецептов (есть ли прибавка от смешения рецептов).
Столбцы: все | поздние 70 % | последняя треть | ранние 30 % | покрытие < 20 %. Разности ×1e-4 ± ошибка (парная, по лентам).
python p110_recipe_family.py [рецепт ...]      (без аргументов — все честные рецепты с X2: без pop14, d384, xd*, le3, pd03)"""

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
    ('последняя треть', pos >= 0.65),
    ('ранние 30 %', pos < 0.30),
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
FAM = {}
Z = {}
for f in sorted(glob.glob(f'{RUNS}/v6k_*_h_s*/hold.npy')):
    n = os.path.basename(os.path.dirname(f))
    m = PAT.match(n)
    if not m or BAD.search(m.group(2) or ''):
        continue
    v = np.load(f).astype(np.float64).ravel()
    if len(v) != nrows or not np.isfinite(v).all():
        P(f'пропущена {n}: строк {len(v)}')
        continue
    Z[n] = zf(v)
    FAM.setdefault((m.group(1), m.group(2) or 'опорный'), []).append(n)
want = sys.argv[1:]
P('столбцы: ' + ' | '.join(nm for nm, _ in SEG))
P('доли лент: ' + ', '.join(f'{nm} {m.mean():.3f}' for nm, m in SEG[1:]))
for k_, v in sorted(FAM.items()):
    P(f'  {k_[0]} / {k_[1]} ({len(v)}): ' + ' '.join(q.rsplit('_', 1)[1] for q in v))
cache = {}


def famk(key, k):  # средний по подмножествам размера k NDCG семейства (среднее z)
    if (key, k) not in cache:
        subs = list(itertools.combinations(FAM[key], k))[:10]
        cache[(key, k)] = (np.mean([nd(zf(np.mean([Z[n] for n in s], 0))) for s in subs], 0), len(subs))
    return cache[(key, k)]


for kd in ('x2', 'nox2'):
    base = (kd, 'опорный')
    if base not in FAM:
        continue
    P(f'\n=== сети {"с X2" if kd == "x2" else "без X2"}: семейство рецепта к опорному семейству того же размера ===')
    for k in range(1, len(FAM[base]) + 1):
        x, ns = famk(base, k)
        P(f'  опорный, k = {k} ({ns} подмн.): {lev(x)}')
    for key in sorted(FAM):
        if key[0] != kd or key == base or (want and key[1] not in want):
            continue
        for k in range(1, min(len(FAM[key]), len(FAM[base])) + 1):
            x, ns = famk(key, k)
            r, _ = famk(base, k)
            P(f'  {key[1]:<11} k = {k} ({ns} подмн.): {lev(x)}   к опорному k = {k}: {dif(x, r)}')
    nb = len(FAM[base])
    zb = zf(np.mean([Z[n] for n in FAM[base]], 0))
    xb = nd(zb)
    P(
        f'  --- общая группа: опорное семейство ({nb}) + семейство рецепта, поровну по сетям; к одному опорному ({nb}) и к одному рецепту'
    )
    for key in sorted(FAM):
        if key[0] != kd or key == base or (want and key[1] not in want):
            continue
        zr = zf(np.mean([Z[n] for n in FAM[key]], 0))
        xr = nd(zr)
        xm = nd(zf(np.mean([Z[n] for n in FAM[base] + FAM[key]], 0)))
        P(
            f'  опорный + {key[1]:<11} ({nb} + {len(FAM[key])}): {lev(xm)}   к опорному: {dif(xm, xb)}   к рецепту: {dif(xm, xr)}'
        )
if ('x2', 'опорный') in FAM and ('nox2', 'опорный') in FAM:
    P('\n=== группа с X2 0,75 + семейство без X2 0,25 ===')
    z0 = zf(np.mean([Z[n] for n in FAM[('nox2', 'опорный')]], 0))
    zb = zf(np.mean([Z[n] for n in FAM[('x2', 'опорный')]], 0))
    xb = nd(zf(0.75 * zb + 0.25 * z0))
    P(f'  опорные с X2 + опорные без X2: {lev(xb)}')
    for key in sorted(FAM):
        if key[0] != 'x2' or key[1] == 'опорный' or (want and key[1] not in want):
            continue
        zr = zf(np.mean([Z[n] for n in FAM[key]], 0))
        P(f'  {key[1]:<11} ({len(FAM[key])}) + опорные без X2: {dif(nd(zf(0.75 * zr + 0.25 * z0)), xb)}')
    for key in sorted(FAM):
        if key[0] != 'nox2' or key[1] == 'опорный':
            continue
        z1 = zf(np.mean([Z[n] for n in FAM[key]], 0))
        P(f'  опорные с X2 + без X2 «{key[1]}» ({len(FAM[key])}): {dif(nd(zf(0.75 * zb + 0.25 * z1)), xb)}')
        for k2 in sorted(FAM):
            if k2[0] == 'x2' and k2[1] == key[1]:
                zr = zf(np.mean([Z[n] for n in FAM[k2]], 0))
                P(
                    f'  {k2[1]} с X2 ({len(FAM[k2])}) + без X2 «{key[1]}» ({len(FAM[key])}): {dif(nd(zf(0.75 * zr + 0.25 * z1)), xb)}'
                )
for kd in (
    'x2',
    'nox2',
):  # пары равного размера: две сети одного рецепта против пары из разных рецептов — есть ли прибавка от смешения рецептов
    keys = [
        k_
        for k_ in sorted(FAM)
        if k_[0] == kd and len(FAM[k_]) >= 2 and (not want or k_[1] in want or k_[1] == 'опорный')
    ]
    if len(keys) < 2:
        continue
    P(f'\n=== сети {"с X2" if kd == "x2" else "без X2"}: пары (среднее по парам); к парам опорного рецепта ===')
    pr = lambda A, B: [nd(zf(0.5 * Z[a_] + 0.5 * Z[b_])) for a_ in A for b_ in B if a_ < b_ or A is not B]
    base = (kd, 'опорный')
    rb = np.mean(pr(FAM[base], FAM[base]), 0) if base in keys else None
    for i, ka in enumerate(keys):
        for kb in keys[i:]:
            xs = pr(FAM[ka], FAM[kb]) if ka != kb else pr(FAM[ka], FAM[ka])
            x = np.mean(xs, 0)
            P(
                f'  {ka[1]:<11} + {kb[1]:<11} ({len(xs)} пар): {lev(x)}'
                + (f'   к опорной паре: {dif(x, rb)}' if rb is not None and not (ka == base and kb == base) else '')
            )
AX = [n for k_, v in sorted(FAM.items()) if k_[0] == 'x2' for n in v]
A0 = [n for k_, v in sorted(FAM.items()) if k_[0] == 'nox2' for n in v]
if (
    len(AX) >= 2 and A0
):  # большая группа с X2 + семейство без X2: нужна ли группе добавка сетей без X2, когда сетей с X2 много
    P(f'\n=== все честные сети с X2 ({len(AX)}) + все сети без X2 ({len(A0)}): доля веса сетей с X2, к доле 1,0 ===')
    zx = zf(np.mean([Z[n] for n in AX], 0))
    z0 = zf(np.mean([Z[n] for n in A0], 0))
    x1 = nd(zx)
    P(f'  w 1.000: {lev(x1)}')
    for w in (0.95, 0.9, 0.875, 0.8, 0.75, 0.625, 0.5):
        x = nd(zf(w * zx + (1 - w) * z0))
        P(f'  w {w:5.3f}: {lev(x)}   {dif(x, x1)}')
    for kx in (
        2,
        4,
    ):  # то же для малой группы: первые kx сетей с X2 (по имени) — насколько добавка зависит от размера группы
        if len(AX) > kx:
            zk = zf(np.mean([Z[n] for n in AX[:kx]], 0))
            xk = nd(zk)
            P(
                f'  первые {kx} сети с X2 + все без X2 (к одним {kx} сетям): '
                + '; '.join(
                    f'w {w}: '
                    + dif(nd(zf(w * zk + (1 - w) * z0)), xk).split(' | ')[0].strip()
                    + ' | '
                    + dif(nd(zf(w * zk + (1 - w) * z0)), xk).split(' | ')[1].strip()
                    for w in (0.875, 0.75)
                )
                + '   (все | поздние 70 %)'
            )
if (
    len(AX) >= 4
):  # вклад каждого рецепта в большую группу: все честные сети с X2 без сетей этого рецепта — к полной группе (минус = рецепт группе нужен)
    P(f'\n=== группа всех честных сетей с X2 ({len(AX)}) без сетей одного рецепта, к полной группе ===')
    zx = zf(np.mean([Z[n] for n in AX], 0))
    x1 = nd(zx)
    for key in sorted(FAM):
        if key[0] != 'x2':
            continue
        rest = [n for n in AX if n not in FAM[key]]
        if rest:
            P(
                f'  без «{key[1]}» ({len(FAM[key])} сет., остаётся {len(rest)}): {dif(nd(zf(np.mean([Z[n] for n in rest], 0))), x1)}'
            )
    P('  --- вес сети по её рецепту (опорные и ld4 — вес 1, остальные — вес g), к равным весам')
    for g in (1.5, 2.0, 3.0):
        wts = np.array([1.0 if (PAT.match(n).group(2) or '') in ('', 'ld4') else g for n in AX])
        zw = zf(np.sum([w_ * Z[n] for w_, n in zip(wts, AX)], 0) / wts.sum())
        P(f'  g = {g}: {dif(nd(zw), x1)}')
SS = [n for n in AX if 'ssl' in (PAT.match(n).group(2) or '')]
NS = [n for n in AX if n not in SS]
if (
    len(SS) >= 2 and len(NS) >= 2
):  # доля веса сетей с самообучением в группе с X2 (при равных весах она равна их доле по числу)
    zs_ = zf(np.mean([Z[n] for n in SS], 0))
    zn_ = zf(np.mean([Z[n] for n in NS], 0))
    w0 = len(SS) / len(AX)
    xe = nd(zf(np.mean([Z[n] for n in AX], 0)))
    P(
        f'\n=== доля веса сетей с самообучением ({len(SS)}) в группе с X2 (остальных {len(NS)}); к равным весам по сетям (доля {w0:.2f}) ==='
    )
    for w in (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0):
        x = nd(zf(w * zs_ + (1 - w) * zn_))
        P(f'  w {w:4.2f}: {lev(x)}   {dif(x, xe)}')
    if A0:  # то же с семейством без X2 при доле группы 0,875
        z0 = zf(np.mean([Z[n] for n in A0], 0))
        xe0 = nd(zf(0.875 * zf(np.mean([Z[n] for n in AX], 0)) + 0.125 * z0))
        P('  --- с семейством без X2 (доля группы 0,875), к равным весам по сетям в группе')
        for w in (0.3, 0.5, 0.7):
            P(f'  w {w:4.2f}: {dif(nd(zf(0.875 * zf(w * zs_ + (1 - w) * zn_) + 0.125 * z0)), xe0)}')
P(f'P110_DONE ({time.time() - t0:.0f} с)')
