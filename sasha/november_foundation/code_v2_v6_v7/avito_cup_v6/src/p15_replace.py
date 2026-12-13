"""v6 p15: «заменить слабую часть» — новая сеть cup3 вместо f6b (внешняя смесь cup3, вес 0,2) и/или вместо E4. Δ к K3 + 0,8·E4 (κ по sd).
python p15_replace.py <val_oof.npy новой сети>"""

import sys, os

src = (
    open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'p8_stack_add.py'))
    .read()
    .split('B0 = score(0.0, 1.75)')[0]
)
sys.argv = [sys.argv[0]] + sys.argv[1:]
exec(src)
N = ldz(sys.argv[1])
v6 = CA['V6']
v6f = CF['V6']


def score2(add, w6):
    """как score, но вес f6b = w6 (в K3 он 0,2); κ по sd"""
    mA = mixA + (w6 - 0.2) * v6 + add
    mF = mixF + (w6 - 0.2) * v6f + add
    k = 1.75 * fstd(V, mA)[nr].mean() / sd0
    return ndcg(V, mA + k * corA + rule + eps), ndcg(V, mF + k * corF + rule + eps), k


B80 = score(0.8 * E4)


def dl(a, b):
    d1 = a[0] - b[0]
    d2 = (a[1] - b[1])[late]
    x, y_ = boot(d1), boot(d2)
    return f'{x[0] * 1e4:+5.1f}±{x[2] * 1e4:.1f} | {y_[0] * 1e4:+5.1f}±{y_[2] * 1e4:.1f}'


for nm, add, w6 in (
    ('E4 0,8 → новая 0,8 (собранный файл)', 0.8 * N, 0.2),
    ('новая 1,0 вместо E4', 1.0 * N, 0.2),
    ('f6b → новая 0,2; E4 0,8 остаётся', 0.8 * E4 + 0.2 * N, 0.0),
    ('без f6b; E4 0,8 + новая 0,5', 0.8 * E4 + 0.5 * N, 0.0),
    ('без f6b и без E4; новая 1,0', 1.0 * N, 0.0),
    ('без f6b; новая 0,8', 0.8 * N, 0.0),
    ('без f6b; E4 0,5 + новая 0,5', 0.5 * E4 + 0.5 * N, 0.0),
    ('f6b 0,2; E4 0,5 + новая 0,5', 0.5 * E4 + 0.5 * N, 0.2),
    ('f6b 0,2; E4 0,4 + новая 0,8', 0.4 * E4 + 0.8 * N, 0.2),
):
    r = score2(add, w6)
    print(f'{nm:<42} κ {r[2]:.2f}: {dl(r, B80)}', flush=True)
