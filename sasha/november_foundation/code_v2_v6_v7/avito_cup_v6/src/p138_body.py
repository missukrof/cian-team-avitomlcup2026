RS2 = 'v6k_x2_cat5ld4ssl_pd045_drop00_h_s104 v6k_x2_cat5ld4ssl_pd045_drop00_h_s105'.split()
frs2 = fam(RS2)
early = ~late


# v6 24.11 p138 (тело к голове p115_next.py, строки 1–41): проба CB1 (F1 + сеть cb2 набором весом 0,3) дала public 0,3996492 (+1,64e-4 к F1).
# Что именно работает — сама сеть cb2 или лишние 0,3 веса у сетей с X2 (public покрыт будущими показами на 67 %, private — на 28 %)? И что на лентах вида private
# (поздняя половина val; покрытие < 20 %)? Варианты: F1 + 0,3 · cb2; F1 с весом группы 2,8 (те же сети); F1 + 0,3 · контрольная сеть; F1 + 0,3 · среднее (etsim, had, cb2);
# то же при весе группы, уменьшенном до 2,2 (сумма снова 2,5). Столбцы: весь val | ранняя | поздняя (вне выборки) | покрытие < 20 % | >= 20 % | поздняя и покрытие < 20 %.
def nds(p, Fm, Fg):
    w = np.array([p[k] for k in KEYS])
    add = p['lam'] * Fm + p['wg'] * Fg
    return ndcg(V, MA @ w + add + rule + eps), ndcg(V, MF @ w + add + rule + eps)


GF1 = 0.1 * f6 + 0.2 * frs2 + 0.7 * fk16
A0, F0 = nds(PB, fu10, GF1)
W = PB['wg']
m3 = lambda d: '{0:+5.1f}±{1:3.1f}'.format(d.mean() * 1e4, d.std(ddof=1) / np.sqrt(len(d)) * 1e4)
P(
    f'-- p138: F1 на val {A0.mean():.5f}; лент: всего {V.nF}, поздняя {int(late.sum())}, покрытие < 20 % {int(LO.sum())}, >= 20 % {int(HI.sum())}, поздняя и < 20 % {int((late & LO).sum())}'
)


def row(nm, Fg, wg=None, lam=None):
    p = dict(PB)
    if wg is not None:
        p['wg'] = wg
    if lam is not None:
        p['lam'] = lam
    a, f = nds(p, fu10, Fg)
    d = a - A0
    e = f - F0
    P(f'  {nm:<50} {m3(d)} | {m3(d[early])} | {m3(e[late])} | {m3(d[LO])} | {m3(d[HI])} | {m3(e[late & LO])}')


cb = fam(['v6k_x2_cb2_pd045_drop00_h_s77'])
ct = fam(['v6k_x2_cat5ld4ssl64t80_pd045_drop00_h_s122'])
c3 = fam(['v6k_x2_cb2_pd045_drop00_h_s77', 'v6k_x2_etsim_pd045_drop00_h_s77', 'v6k_x2_had_pd045_drop00_h_s77'])
k77 = fam(['v6k_x2_pd045_drop00_h_s77'])
P('столбцы: весь val | ранняя | поздняя | покрытие < 20 % | покрытие >= 20 % | поздняя и покрытие < 20 %')
row('CB1: F1 + 0,3 · cb2 (отправлен, public +1,64)', GF1 + 0.3 / W * cb)
row('F1, вес группы 2,8 (те же сети)', GF1, wg=2.8)
row('F1, вес группы 3,1', GF1, wg=3.1)
row('F1 + 0,3 · контрольная копия s122', GF1 + 0.3 / W * ct)
row('F1 + 0,3 · опорная s77 (она уже в K16)', GF1 + 0.3 / W * k77)
row('F1 + 0,3 · (cb2, etsim, had)', GF1 + 0.3 / W * c3)
row('F1 + 0,6 · cb2', GF1 + 0.6 / W * cb)
row('группа 2,2 + 0,3 · cb2 (сумма 2,5)', 2.2 / W * GF1 + 0.3 / W * cb)
row('CB1 при весе семейства без X2 0,9', GF1 + 0.3 / W * cb, lam=0.9)
row('F1, вес семейства без X2 0,7', GF1, lam=0.7)
P('P138_DONE')
