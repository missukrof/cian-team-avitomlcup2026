"""v6 p19: что значит прирост NDCG в понятных единицах — место кликнутого кандидата. K3 против K3 + семейство на val.
python p19_scale.py <состав>"""

import sys, os

src = open('./tmp/v6_kek/src/p8_stack_add.py').read().split('B0 = score(0.0, 1.75)')[0]
exec(src)


def build(spec):
    return sum(float(t.split(':', 1)[0]) * ldz(t.split(':', 1)[1]) for t in spec.split('+'))


add = build(sys.argv[1])
k = 1.75 * fstd(V, mixA + add)[nr].mean() / sd0


def place(sc):
    """место (с 1) каждого кандидата в ленте"""
    o = np.lexsort((V.y, -sc, V.gi))
    r = np.empty(V.n, np.int64)
    r[o] = np.arange(V.n) - np.repeat(V.starts, V.sizes) + 1
    return r


s0 = mixA + 1.75 * corA + rule + eps
s1 = mixA + add + k * corA + rule + eps
p0, p1 = place(s0), place(s1)
y = V.y > 0
one = (V.nclk == 1)[V.gi] & y
n0, n1 = ndcg(V, s0), ndcg(V, s1)
print(
    f'лент {V.nF}, кликов {int(y.sum())}, лент с одним кликом {int((V.nclk == 1).sum())} ({(V.nclk == 1).mean():.3f})'
)
print(f'NDCG: K3 {n0.mean():.5f} -> {n1.mean():.5f} (прирост {(n1 - n0).mean():+.5f})')
for nm, p in (('K3', p0), ('K3 + семейство', p1)):
    print(
        f'{nm}: клик на 1-м месте {np.mean(p[y] == 1):.4f}, в первых 3 {np.mean(p[y] <= 3):.4f}, в первых 10 {np.mean(p[y] <= 10):.4f}; медиана места {np.median(p[y]):.0f}, среднее {p[y].mean():.2f}'
    )
f1_0 = np.add.reduceat((y & (p0 == 1)).astype(float), V.starts) > 0
f1_1 = np.add.reduceat((y & (p1 == 1)).astype(float), V.starts) > 0
print(
    f'лент, где на 1-м месте клик: {f1_0.mean():.4f} -> {f1_1.mean():.4f} (разница {int(f1_1.sum()) - int(f1_0.sum())} лент из {V.nF}; стало {int((f1_1 & ~f1_0).sum())}, перестало {int((~f1_1 & f1_0).sum())})'
)
d = p0[y] - p1[y]
print(
    f'клики: поднялись {np.mean(d > 0):.3f}, опустились {np.mean(d < 0):.3f}, на месте {np.mean(d == 0):.3f}; средний сдвиг места {d.mean():+.2f}'
)
print(f'ленты: NDCG вырос у {np.mean(n1 > n0 + 1e-12):.3f}, упал у {np.mean(n1 < n0 - 1e-12):.3f}')
g = lambda p: 1.0 / np.log2(1.0 + p)
print(
    'цена одного шага вверх для ленты с одним кликом: '
    + ', '.join(f'{a}->{a - 1}: {g(a - 1) - g(a):.4f}' for a in (2, 3, 5, 10, 15, 30, 60))
)
