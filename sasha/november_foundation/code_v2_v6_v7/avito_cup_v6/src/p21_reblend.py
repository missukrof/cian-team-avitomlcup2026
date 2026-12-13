"""v6 p21: пересборка весов стака с семейством новых сетей. База сравнения — как в отправленных файлах: v2 0,6, f6b 0,2, сети B5 × 1,0, семейство λ.
Меняем: вес семейства λ, вес v2, вес f6b, множитель b на сети B5 (lgb, aF, sF, U), множитель поправок κ (по правилу sd × kmul).
python p21_reblend.py <файлы семейства через запятую> [λ базы = 1.6]"""

import sys, os, itertools

src = open('./tmp/v6_kek/src/p8_stack_add.py').read().split('B0 = score(0.0, 1.75)')[0]
exec(src)
F = ldz(sys.argv[1])
L0 = float(sys.argv[2]) if len(sys.argv) > 2 else 1.6
B5k = ('S', 'A', 'lgb', 'U')
b5A = sum(CUR[k] * CA[k] for k in B5k)
b5F = sum(CUR[k] * CF[k] for k in B5k)


def sc(lam, wv, w6, b, kmul=1.0):
    mA = b * b5A + wv * CA['VC'] + w6 * CA['V6'] + lam * F
    mF = b * b5F + wv * CF['VC'] + w6 * CF['V6'] + lam * F
    k = 1.75 * fstd(V, mA)[nr].mean() / sd0 * kmul
    return ndcg(V, mA + k * corA + rule + eps), ndcg(V, mF + k * corF + rule + eps), k


def dl(a, b_):
    d1 = a[0] - b_[0]
    d2 = (a[1] - b_[1])[late]
    x, y_ = boot(d1, B=1000), boot(d2, B=1000)
    return f'{x[0] * 1e4:+5.1f}±{x[2] * 1e4:.1f} | {y_[0] * 1e4:+5.1f}±{y_[2] * 1e4:.1f}'


base = sc(L0, 0.6, 0.2, 1.0)
print(
    f'база: λ {L0}, v2 0,6, f6b 0,2, B5 ×1, κ {base[2]:.2f}: весь {base[0].mean():.5f} поздняя {base[1][late].mean():.5f}',
    flush=True,
)
print('-- по одному изменению (Δ к базе: весь | поздняя):')
for nm, a in (
    ('λ 1,2', (1.2, 0.6, 0.2, 1.0)),
    ('λ 2,0', (2.0, 0.6, 0.2, 1.0)),
    ('λ 2,5', (2.5, 0.6, 0.2, 1.0)),
    ('v2 0,3', (L0, 0.3, 0.2, 1.0)),
    ('v2 0,9', (L0, 0.9, 0.2, 1.0)),
    ('v2 0', (L0, 0.0, 0.2, 1.0)),
    ('f6b 0', (L0, 0.6, 0.0, 1.0)),
    ('f6b 0,4', (L0, 0.6, 0.4, 1.0)),
    ('B5 ×0,75', (L0, 0.6, 0.2, 0.75)),
    ('B5 ×0,5', (L0, 0.6, 0.2, 0.5)),
    ('B5 ×0,25', (L0, 0.6, 0.2, 0.25)),
    ('B5 ×0', (L0, 0.6, 0.2, 0.0)),
    ('B5 ×1,25', (L0, 0.6, 0.2, 1.25)),
    ('поправки ×0,8', (L0, 0.6, 0.2, 1.0, 0.8)),
    ('поправки ×1,2', (L0, 0.6, 0.2, 1.0, 1.2)),
    ('поправки ×1,5', (L0, 0.6, 0.2, 1.0, 1.5)),
):
    r = sc(*a)
    print(f'   {nm:<14} κ {r[2]:.2f}: {dl(r, base)}', flush=True)
print('-- упрощения стака (Δ к базе):')
for nm, a in (
    ('без сетей B5, v2 и f6b как есть', (L0, 0.6, 0.2, 0.0)),
    ('без B5 и без f6b', (L0, 0.6, 0.0, 0.0)),
    ('только семейство + v2 0,3', (L0, 0.3, 0.0, 0.0)),
    ('только семейство (без B5, v2, f6b)', (L0, 0.0, 0.0, 0.0)),
    ('B5 ×0,5, f6b 0', (L0, 0.6, 0.0, 0.5)),
    ('B5 ×0,5, v2 0,3, f6b 0', (L0, 0.3, 0.0, 0.5)),
):
    r = sc(*a)
    print(f'   {nm:<36} κ {r[2]:.2f}: {dl(r, base)}', flush=True)
if os.environ.get('NOGRID'):
    print('P21_DONE')
    sys.exit(0)
print('-- сетка (λ, v2, f6b, B5): лучшие 8 по сумме среднего на всём val и поздней половине')
res = []
for lam, wv, w6, b in itertools.product((1.2, 1.6, 2.0), (0.3, 0.6, 0.9), (0.0, 0.2), (0.5, 0.75, 1.0)):
    r = sc(lam, wv, w6, b)
    res.append(((r[0] - base[0]).mean() + ((r[1] - base[1])[late]).mean(), lam, wv, w6, b, r))
for s_, lam, wv, w6, b, r in sorted(res, key=lambda t: -t[0])[:8]:
    print(f'   λ {lam} v2 {wv} f6b {w6} B5×{b} κ {r[2]:.2f}: {dl(r, base)}', flush=True)
print('P21_DONE')
