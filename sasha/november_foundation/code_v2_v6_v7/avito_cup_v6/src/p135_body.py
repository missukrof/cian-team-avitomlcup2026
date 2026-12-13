RS2 = 'v6k_x2_cat5ld4ssl_pd045_drop00_h_s104 v6k_x2_cat5ld4ssl_pd045_drop00_h_s105'.split()
frs2 = fam(RS2)
early = ~late


# v6 24.11 p135 (тело к голове p115_next.py, строки 1–41): пробы «другого взгляда» на val в полном стаке. Опора — состав F1
# (U10 0,8 + [G6 0,1 + K16 0,7 + RS2 0,2] · 2,5). Сети-пробы — в переменной VW, контрольные сети обычного вида, которых нет в стаке, — в CTL.
# Для каждой: одиночная на val; долей группы (0,05 / 0,1 / 0,2); третьим семейством (вес 0,15 / 0,3 / 0,6). Столбцы: весь val | ранняя половина | поздняя половина
# (поздняя — скоры вне выборки для доученных на val частей). Порог кандидата: >= +3 на всём val, один знак на обеих половинах и лучше контрольных сетей.
# { sed -n '1,41p' p115_next.py; cat p135_body.py; } > p135_views.py && VW="<пробы>" CTL="<контроль>" python p135_views.py 0.8 2.5 <K16>
def nds(p, Fm, Fg):
    w = np.array([p[k] for k in KEYS])
    add = p['lam'] * Fm + p['wg'] * Fg
    return ndcg(V, MA @ w + add + rule + eps), ndcg(V, MF @ w + add + rule + eps)


GF1 = 0.1 * f6 + 0.2 * frs2 + 0.7 * fk16
A0, F0 = nds(PB, fu10, GF1)
P(f'-- p135: состав F1 на val: {A0.mean():.5f} | ранняя {A0[early].mean():.5f} | поздняя {F0[late].mean():.5f}')
m3 = lambda d: '{0:+5.1f}±{1:3.1f}'.format(d.mean() * 1e4, d.std(ddof=1) / np.sqrt(len(d)) * 1e4)


def row(nm, Fg, Fm=None):
    a, f = nds(PB, fu10 if Fm is None else Fm, Fg)
    P(f'  {nm:<46} {m3(a - A0)} | {m3((a - A0)[early])} | {m3((f - F0)[late])}')


VW = [n for n in os.environ.get('VW', '').split() if have(n)]
CTL = [n for n in os.environ.get('CTL', '').split() if have(n)]
miss = [n for n in os.environ.get('VW', '').split() if not have(n)]
P('пробы:', ' '.join(VW), '| нет на шаре:', ' '.join(miss), '| контроль:', ' '.join(CTL))
P('одиночные на val (zs), NDCG: весь | поздняя половина; корреляция z с группой F1 (по строкам)')
gz = GF1 - GF1.mean()
for n in VW + CTL + ['v6k_x2_pd045_drop00_h_s77', 'v6k_x2_pd045_drop00_h_s78', RS2[0]]:
    z = fam([n])
    x = ndcg(V, z + eps)
    P(f'  {n:<52} {x.mean():.5f} | {x[late].mean():.5f}; корр. {float(np.corrcoef(z, gz)[0, 1]):.4f}')
fs = {n: fam([n]) for n in VW + CTL}
for n in VW + CTL:
    P(f'-- {"проба" if n in VW else "контроль"} {n}: ΔNDCG ×1e-4 к F1, весь val | ранняя | поздняя')
    for s in (0.05, 0.1, 0.2):
        row(f'долей {s} группы', (1 - s) * GF1 + s * fs[n])
    for w in (0.15, 0.3, 0.6):
        row(f'третьим семейством, вес {w}', GF1 + w / PB['wg'] * fs[n])
if len(VW) > 1:
    fv = fam(VW)
    P(f'-- все пробы одним семейством ({len(VW)}): ΔNDCG ×1e-4 к F1')
    for s in (0.1, 0.2, 0.3):
        row(f'долей {s} группы', (1 - s) * GF1 + s * fv)
    for w in (0.3, 0.6, 1.0):
        row(f'третьим семейством, вес {w}', GF1 + w / PB['wg'] * fv)
if len(CTL) > 1:
    fc = fam(CTL)
    P(f'-- все контрольные одним семейством ({len(CTL)}): ΔNDCG ×1e-4 к F1')
    for s in (0.1, 0.2, 0.3):
        row(f'долей {s} группы', (1 - s) * GF1 + s * fc)
    for w in (0.3, 0.6, 1.0):
        row(f'третьим семейством, вес {w}', GF1 + w / PB['wg'] * fc)
P('P135_DONE')
