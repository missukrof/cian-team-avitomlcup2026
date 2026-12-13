"""v6 23.11 p122: сети-ученики (мягкие цели учителя, cup3_v6n.py) на отложенных лентах train 3,0–3,15 млн: одиночные и в смеси с группой сетей с X2.
Голова (данные, zf, nd, lev, dif, SEG) — из p111_eleventh.py. Ученики — аргументы или все v6n_*_h_s* с hold.npy на шаре.
Опоры: сети того же рецепта без учителя (без X2: v6k_nox2_cat5ld4…; с X2: v6k_x2_cat5ld4…). Группа — все честные сети с X2, как в p110 / p111.
Вопрос: остаётся ли прибавка ученика без X2, когда рядом стоят сети с X2 (знание учителя в стаке уже есть).
python p122_kd_hold.py [ученик …]"""

import sys, os

_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'p111_eleventh.py')).read()
exec(_src.split('PAT = re.compile')[0].split('"""', 2)[2])
PAT = re.compile(r'^v6k_(x2|nox2)_(?:(.+)_)?pd045_drop00_h_s(\d+)$')
BAD = re.compile(r'pop14|d384|xd0|le3|pd03|aux')
names = lambda pat: sorted(os.path.basename(os.path.dirname(f)) for f in glob.glob(f'{RUNS}/{pat}/hold.npy'))


def ld(n):
    v = np.asarray(np.load(f'{RUNS}/{n}/hold.npy', mmap_mode='r')).astype(np.float64).ravel()
    assert v.size == nrows, (n, v.size)
    return zf(v)


G = [n for n in names('v6k_x2_*_h_s*') if PAT.match(n) and not BAD.search(PAT.match(n).group(2) or '')]
RN = names('v6k_nox2_cat5ld4_pd045_drop00_h_s*')
RX = names('v6k_x2_cat5ld4_pd045_drop00_h_s*')
ST = sys.argv[1:] or names('v6n_*_h_s*')
SN = [n for n in ST if '_nox2_' in n]
SX = [n for n in ST if '_x2_' in n]
Z = {n: ld(n) for n in set(G + RN + RX + ST)}
X = {n: nd(Z[n]) for n in set(RN + RX + ST)}
P('столбцы: ' + ' | '.join(nm for nm, _ in SEG))
P('лент: ' + ' | '.join(str(int(m.sum())) for _, m in SEG))
zg = zf(np.mean([Z[n] for n in G], 0))
xg = nd(zg)
P(f'группа с X2 ({len(G)} сетей): {lev(xg)}')
xrn = np.mean([X[n] for n in RN], 0)
xrx = np.mean([X[n] for n in RX], 0)
P(f'\n-- одиночные без X2; опоры ({len(RN)}): ' + ' '.join(n.split('_h_')[1] for n in RN))
for n in RN:
    P(f'  {n:<44} {lev(X[n])}')
for n in SN:
    P(f'  {n:<44} {lev(X[n])}\n      к среднему опор: {dif(X[n], xrn)}')
if len(SN) >= 2:
    zs = zf(np.mean([Z[n] for n in SN], 0))
    k = min(len(SN), len(RN))
    zr = zf(np.mean([Z[n] for n in RN[:k]], 0))
    P(f'  ученики вместе ({len(SN)}) к {k} опорам вместе: {dif(nd(zs), nd(zr))}')
if SX:
    P(f'\n-- одиночные с X2; опоры ({len(RX)}): ' + ' '.join(n.split('_h_')[1] for n in RX))
    for n in RX:
        P(f'  {n:<44} {lev(X[n])}')
    for n in SX:
        P(f'  {n:<44} {lev(X[n])}\n      к среднему опор: {dif(X[n], xrx)}')
    for a_ in (1.0 / (len(G) + 1), 0.2, 0.4):
        P(f'  группа с X2 + ученик с X2, a = {a_:.3f}; к одной группе:')
        for n in SX:
            P(f'    {n:<42} {dif(nd(zf((1 - a_) * zg + a_ * Z[n])), xg)}')
        P(f'    {"для сравнения опора " + RX[0].split("_h_")[1]:<42} {dif(nd(zf((1 - a_) * zg + a_ * Z[RX[0]])), xg)}')
if SN:
    zr = zf(np.mean([Z[n] for n in RN], 0))
    comps = [('опоры без X2 вместе', zr)] + [(n.replace('_pd045_drop00', ''), Z[n]) for n in SN]
    if len(SN) >= 2:
        comps.append(('ученики без X2 вместе', zf(np.mean([Z[n] for n in SN], 0))))
    for a_ in (0.125, 0.25, 0.375, 0.5):
        P(f'\n-- смесь (1 − a) · группа с X2 + a · часть без X2, a = {a_}: к одной группе; ниже — к смеси с опорами')
        x0 = nd(zf((1 - a_) * zg + a_ * zr))
        for nm, zc in comps:
            xa = nd(zf((1 - a_) * zg + a_ * zc))
            P(
                f'  {nm:<40} {dif(xa, xg)}'
                + ('' if zc is zr else f'\n      к смеси с опорами:                   {dif(xa, x0)}')
            )
SJ = [n for n in SX if 'kdj' in n]  # ученики с X2 и учителем из сетей журнала — как семейство
if len(SJ) >= 2:
    P(
        f'\n-- ученики журнала вместе ({len(SJ)}): '
        + ' '.join(n.split('cat5ld4')[1].replace('_pd045_drop00_h', '') for n in SJ)
    )
    zj = zf(np.mean([Z[n] for n in SJ], 0))
    xj = nd(zj)
    k = min(len(SJ), len(RX))
    zr = zf(np.mean([Z[n] for n in RX[:k]], 0))
    xr = nd(zr)
    P(f'  одни ученики: {lev(xj)}')
    P(f'  к группе из {len(G)} сетей с X2:       {dif(xj, xg)}')
    P(f'  к {k} опорам рецепта вместе:        {dif(xj, xr)}   (опоры вместе: {lev(xr)})')
    for i in range(2, len(SJ) + 1):
        P(f'    первые {i} учеников вместе: {lev(nd(zf(np.mean([Z[n] for n in SJ[:i]], 0))))}')
    for a_ in (0.2, 0.4, 0.6, 0.8):
        xa = nd(zf((1 - a_) * zg + a_ * zj))
        xb = nd(zf((1 - a_) * zg + a_ * zr))
        P(
            f'  (1 − a) · группа + a · ученики, a = {a_}: {dif(xa, xg)}\n      то же с опорами рецепта:           {dif(xb, xg)}'
        )
P(f'P122_DONE ({time.time() - t0:.0f} с)')
