"""v6 p18: почему прирост семейства на val (+19,9 к E4POPx120) дал на public +2,8. Разрезы прироста по лентам val:
длина ленты, доля холодных кандидатов, день; перевзвешивание под состав public и private (длина × доля холодных).
python p18_transfer.py <состав A> <состав B>"""

import sys, os

src = open('./tmp/v6_kek/src/p8_stack_add.py').read().split('B0 = score(0.0, 1.75)')[0]
exec(src)


def build(spec):
    return sum(float(t.split(':', 1)[0]) * ldz(t.split(':', 1)[1]) for t in spec.split('+'))


A = score(build(sys.argv[1]))
Bq = score(build(sys.argv[2]))
d = A[0] - Bq[0]
print(f'весь val: {d.mean() * 1e4:+.1f} ± {d.std() / np.sqrt(len(d)) * 1e4:.1f}')
T = load('test')
pub = T.pub.astype(bool)
cs_v = fsum(V, R['cold'].astype(float)) / V.sizes
cs_t = fsum(T, T.raw['cold'].astype(float)) / T.sizes


def seg(nm, xv, xt, edges, names):
    bv = np.digitize(xv, edges)
    bt = np.digitize(xt, edges)
    out = []
    wp = wq = 0.0
    for j, n_ in enumerate(names):
        m = bv == j
        dj = d[m].mean() if m.any() else 0.0
        sp, sq = (bt[pub] == j).mean(), (bt[~pub] == j).mean()
        wp += sp * dj
        wq += sq * dj
        out.append(
            f'{n_}: {dj * 1e4:+6.1f} ± {d[m].std() / np.sqrt(max(m.sum(), 1)) * 1e4:4.1f} (val {m.mean():.2f}, public {sp:.2f}, private {sq:.2f})'
        )
    print(f'-- {nm}: под состав public {wp * 1e4:+.1f}, private {wq * 1e4:+.1f}\n   ' + '\n   '.join(out))


seg('длина ленты', V.sizes, T.sizes, [20, 40, 80, 160], ['<20', '20-40', '40-80', '80-160', '160+'])
seg('доля холодных в ленте', cs_v, cs_t, [0.15, 0.3, 0.45, 0.6], ['<15%', '15-30%', '30-45%', '45-60%', '60%+'])
seg('глубина истории', V.H, T.H, [20, 100, 256], ['<20', '20-99', '100-255', '256'])
day = (V.ts.astype(np.int64) + 3 * 3600) // 86400
for dd in np.unique(day):
    m = day == dd
    if m.sum() > 100:
        print(f'день {dd}: {d[m].mean() * 1e4:+.1f} ± {d[m].std() / np.sqrt(m.sum()) * 1e4:.1f} (лент {int(m.sum())})')
hr = ((V.ts.astype(np.int64) + 3 * 3600) % 86400) // 3600
print(
    'по часу суток (МСК): '
    + ' '.join(f'{h0}-{h0 + 5}: {d[(hr >= h0) & (hr < h0 + 6)].mean() * 1e4:+.1f}' for h0 in (0, 6, 12, 18))
)
