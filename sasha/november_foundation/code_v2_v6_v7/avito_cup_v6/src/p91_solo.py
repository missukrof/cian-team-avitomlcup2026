"""v6 21.11 p91: что даёт одна сеть без стака — на val, с правилами и поправками и без них (оценка «соло-скора»)."""

import sys, os

D4 = './tmp/v6_kek/recheck/V4_closures'
sys.path.insert(0, D4)
sys.argv = sys.argv[:1]
src = (
    open(f'{D4}/b2_loglik.py')
    .read()
    .split('Fz, Fo, Fu, Fp = fam(')[0]
    .replace('os.path.dirname(os.path.abspath(__file__))', repr(D4))
)
exec(src)
kap = 3.351
cov = np.load('./tmp/v6_kek/x2/val_x2.npy', mmap_mode='r')[:, -1].astype(np.float64)[ix]
fv = fsum(V, cov) / V.sizes
LO = fv < 0.2
HI = ~LO


def line(nm, s):
    a = ndcg(V, s)
    P(
        f'  {nm:<58} {a.mean():.5f} | поздняя {a[late].mean():.5f} | покрытие < 20 % {a[LO].mean():.5f} | >= 20 % {a[HI].mean():.5f}'
    )


NETS = [
    ('лучшая сеть с признаками и самообучением (L4)', 'v6k_x2_ssl_pd045_drop00_s74'),
    ('сеть с признаками, без самообучения (лучшая из gpu2)', 'v6k_x2_pd045_drop00_s73'),
    ('сеть с признаками, типичная', 'v6k_x2_pd045_drop00_s72'),
    ('сеть без признаков (тот же рецепт)', 'v6g_pop_pd045_drop00_s72'),
    ('сеть без признаков, с самообучением', 'v6_pop_ssl_pd045_drop00_s74'),
]
m1 = np.asarray(CA['m1'], np.float64)
cv = np.asarray(CA['covl'], np.float64)
ho = np.asarray(CA['ho'], np.float64)
P('NDCG на val: весь | поздняя половина | по покрытию')
for nm, n in NETS:
    z = znet(n)
    P(nm, n)
    line('одна сеть', z)
    line('одна сеть + правила', z + rule + eps)
    best = None
    for k in (
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
        0.7,
    ):  # поправки в масштабе единичной сети: веса стака (m1 0,1κ·2, covl 0,5κ, ho 0,3κ) × k
        s = z + k * (0.2 * kap * m1 + 0.5 * kap * cv + 0.3 * kap * ho) / 3.5 + rule + eps
        v_ = ndcg(V, s).mean()
        if best is None or v_ > best[0]:
            best = (v_, k, s)
    line(f'одна сеть + поправки (множитель {best[1]}) + правила', best[2])
b = ndcg(V, np.asarray(CA['S'], np.float64))
P(f'для сравнения: лучший файл на val 0.40730 | 0.40888 (public 0,3992853); база U17ZSx160 0.40537 (public 0,3959014)')
for nm, grp in (
    (
        'семейство из 9 сетей с признаками (без стака)',
        'v6k_x2_pd045_drop00_s71 v6k_x2_pd045_drop00_s72 v6k_x2_pd045_drop00_s73 v6k_x2_pd045_drop00_s74 v6k_x2_pd045_drop00_s75 v6k_x2_pd045_drop00_s76 v6k_x2_pd045_drop00_h_s77 v6k_x2_pd045_drop00_h_s78 v6k_x2_ssl_pd045_drop00_s74'.split(),
    ),
):
    f = fam(grp)
    line(nm, f)
    line(nm + ' + правила', f + rule + eps)
P('P91_DONE')
