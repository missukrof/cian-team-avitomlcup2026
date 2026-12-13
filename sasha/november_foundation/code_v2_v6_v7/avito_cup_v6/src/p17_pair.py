"""v6 p17: парное сравнение двух составов поверх K3 на val. Состав: «λ:файл[,файл…]» (семейство — среднее z), несколько слагаемых через «+». κ по правилу sd.
python p17_pair.py <состав A> <состав B>   → Δ(A − B) ×1e-4 ± sd: весь val | поздняя половина вперёд"""

import sys, os

src = open('./tmp/v6_kek/src/p8_stack_add.py').read().split('B0 = score(0.0, 1.75)')[0]
exec(src)


def build(spec):
    return sum(float(t.split(':', 1)[0]) * ldz(t.split(':', 1)[1]) for t in spec.split('+'))


def dl(a, b):
    d1 = a[0] - b[0]
    d2 = (a[1] - b[1])[late]
    x, y_ = boot(d1), boot(d2)
    return f'{x[0] * 1e4:+5.1f}±{x[2] * 1e4:.1f} (P {x[1]:.2f}) | {y_[0] * 1e4:+5.1f}±{y_[2] * 1e4:.1f} (P {y_[1]:.2f})'


B0 = score(0.0, 1.75)
A = score(build(sys.argv[1]))
B = score(build(sys.argv[2]))
print(f'A к K3: {dl(A, B0)}  κ {A[2]:.2f}\nB к K3: {dl(B, B0)}  κ {B[2]:.2f}\nA − B:  {dl(A, B)}')
