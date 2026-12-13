# v6 24.11 p137 (тело к строкам 7–26 p111_eleventh.py): что добавляет группе сетей с X2 ещё одна сеть-проба — отложенные ленты train 3,0–3,15 млн (второй прибор для cb2).
# Группа — честные сети с X2 рецептов, которые уже в стаке или проверены: опорные, ssl, cat5, cat5ld4, ld4 и две сети «рецепт + самообучение» s104, s105.
# Пробы: cb2, etsim, had; контроль — лишние копии сети «рецепт + самообучение» (s106, s121, s122, s123). Смесь (1 − a) · группа + a · сеть, a = 1/(n+1), 0,1, 0,2.
# { sed -n '7,26p' p111_eleventh.py; cat p137_body.py; } > p137_hold_add.py && python p137_hold_add.py
PAT = re.compile(r'^v6k_x2_(?:(.+)_)?pd045_drop00_h_s(\d+)$')
OKR = {None, 'ssl', 'cat5', 'cat5ld4', 'ld4'}
PRB = tuple(os.environ.get('PRB', 'cb2 etsim had').split())
CTLR = ('cat5ld4ssl', 'cat5ld4ssl64t80')
G = []
Z = {}
C = []
CT = []
for f in sorted(glob.glob(f'{RUNS}/v6k_x2_*/hold.npy')):
    n = os.path.basename(os.path.dirname(f))
    m = PAT.match(n)
    if not m:
        continue
    v = np.load(f, mmap_mode='r')
    if v.size != nrows:
        continue
    v = np.asarray(v).astype(np.float64).ravel()
    if not np.isfinite(v).all():
        continue
    r, s = m.group(1), int(m.group(2))
    if r in OKR or (r == 'cat5ld4ssl' and s in (104, 105)):
        G.append(n)
        Z[n] = zf(v)
    elif r in PRB:
        C.append(n)
        Z[n] = zf(v)
    elif r in CTLR:
        CT.append(n)
        Z[n] = zf(v)
P('столбцы: ' + ' | '.join(nm for nm, _ in SEG))
P('лент: ' + ' | '.join(str(int(m.sum())) for _, m in SEG))
P(f'группа ({len(G)}): ' + ' '.join(x.replace('v6k_x2_', '').replace('_pd045_drop00_h', '') for x in G))
zg = zf(np.mean([Z[n] for n in G], 0))
xg = nd(zg)
P(f'группа: {lev(xg)}')
P('одиночные:')
for n in C + CT:
    P(f'  {n:<46} {lev(nd(Z[n]))}')
for lab, L in (('пробы', C), ('контроль (копии «рецепт + самообучение»)', CT)):
    P(f'\n-- {lab}: смесь (1 − a) · группа + a · сеть, ΔNDCG ×1e-4 к группе')
    for n in L:
        for a_ in (1.0 / (len(G) + 1), 0.1, 0.2):
            P(
                f'  {n.replace("v6k_x2_", "").replace("_pd045_drop00_h", ""):<22} a {a_:.3f}: {dif(nd(zf((1 - a_) * zg + a_ * Z[n])), xg)}'
            )
if len(C) > 1:
    zc = zf(np.mean([Z[n] for n in C], 0))
    P('\n-- все пробы одним семейством')
    for a_ in (0.1, 0.2, 0.3):
        P(f'  a {a_:.1f}: {dif(nd(zf((1 - a_) * zg + a_ * zc)), xg)}')
if len(CT) > 1:
    zc = zf(np.mean([Z[n] for n in CT], 0))
    P('\n-- все контрольные одним семейством')
    for a_ in (0.1, 0.2, 0.3):
        P(f'  a {a_:.1f}: {dif(nd(zf((1 - a_) * zg + a_ * zc)), xg)}')
P(f'P137_DONE [{time.time() - t0:.0f} с]')
