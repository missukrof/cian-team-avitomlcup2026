"""v6 24.11 p134 (kek): нелинейное использование предсказанной глубины кандидата в выдаче прода на полных лентах val.
p120 закрыл только ЛИНЕЙНУЮ поправку z кликов + γ · z головы порядка (оба знака в минус). Но связь клика с глубиной на полной ленте
не монотонна: в просмотренной части клики смещены к её концу (лента train обрезана вскоре после последнего клика), а в непросмотренном хвосте (≈ 23 %) кликов нет.
Проверка: (1) доля кликов по децилям предсказанной глубины внутри ленты (u = 0 — «прод поставил бы первым», u = 1 — самым глубоким) и отношение
факта к ожиданию по скору кликов; если хвост различим — в последнем дециле провал; (2) поправка только для самых глубоких: z − α · max(0, u − τ) / (1 − τ),
и зеркальная для самых верхних; выбор (τ, α) на одном дне val, оценка на другом.
python p134_depth_nonlin.py <каталог с val_aux.npy> [<каталог2> ...]"""

import sys, os, numpy as np

P = lambda *a: print(*a, flush=True)
D = os.path.expanduser('./cup3/data')
cl = np.load(f'{D}/val/c_len.npy').astype(np.int64)
y = np.load(f'{D}/val/c_y.npy').astype(np.float64)
ts = np.load(f'{D}/val/ts.npy').astype(np.int64)
cat = np.load(f'{D}/val/c_cat.npy').astype(np.int64)
off = np.concatenate([[0], np.cumsum(cl)])
nf = len(cl)
n = int(off[-1])
fid = np.repeat(np.arange(nf), cl)
fsum = lambda v: np.add.reduceat(v, off[:-1])


def zf(s):
    m = fsum(s) / cl
    v = fsum(s * s) / cl - m * m
    return (s - m[fid]) / np.sqrt(np.maximum(v, 1e-12))[fid]


rng = np.random.default_rng(0)
tie = rng.random(n) * 1e-7
dc = np.concatenate([[0], np.cumsum(1.0 / np.log2(np.arange(int(cl.max())) + 2.0))])
idcg = dc[fsum(y).astype(np.int64)]
rank0 = np.arange(n) - np.repeat(off[:-1], cl)
disc = 1.0 / np.log2(rank0 + 2.0)
fkey = fid.astype(np.float64) * 256.0


def nd(sc):
    o = np.argsort(fkey - np.clip(sc, -100.0, 100.0) + tie, kind='stable')
    dcg = np.add.reduceat(y[o] * disc, off[:-1])
    return np.where(idcg > 0, dcg / np.maximum(idcg, 1e-12), 0.0)


def rk(v):  # ранг внутри ленты по убыванию v, 0…1 (0 — наибольшее v)
    o = np.lexsort((-v, fid))
    r = np.empty(n)
    r[o] = rank0
    return r / np.maximum(np.repeat(cl, cl) - 1, 1)


def rk_cat(v):  # ранг внутри (лента, категория) по убыванию v, 0…1
    key = fid * 1000 + cat
    o = np.lexsort((-v, key))
    ks = key[o]
    st = np.flatnonzero(np.concatenate([[True], ks[1:] != ks[:-1]]))
    cnt = np.diff(np.concatenate([st, [n]]))
    r0 = np.arange(n) - np.repeat(st, cnt)
    r = np.empty(n)
    r[o] = r0 / np.maximum(np.repeat(cnt, cnt) - 1, 1)
    return r


day = (ts + 10800) // 86400
d0 = int(day.min())
A = day == d0
B = ~A
ALL = np.ones(nf, bool)
LONG = cl >= 80
P(
    f'val: лент {nf}, строк {n}, кликов на ленту {y.sum() / nf:.3f}, CTR {y.mean():.4f}; 22.09 — {int(A.sum())} лент, 24.09 — {int(B.sum())}'
)


def expect(zc):  # ожидаемая вероятность клика по скору кликов: 60 квантильных корзин z по всем строкам
    q = np.quantile(zc, np.linspace(0, 1, 61)[1:-1])
    b = np.searchsorted(q, zc)
    r = np.bincount(b, y, 60) / np.maximum(np.bincount(b, minlength=60), 1)
    return r[b]


def deciles(name, u, zc, ex):
    P(f'  {name}: дециль u | доля строк | CTR факт | CTR по скору кликов | факт / ожидание | средний z кликов')
    b = np.minimum((u * 10).astype(np.int64), 9)
    for k in range(10):
        m = b == k
        P(
            f'    {k}: {m.mean():.3f} | {y[m].mean():.4f} | {ex[m].mean():.4f} | {y[m].mean() / max(ex[m].mean(), 1e-9):.3f} | {zc[m].mean():+.3f}'
        )
    for lo in (0.9, 0.95):
        m = u >= lo
        P(
            f'    u >= {lo}: CTR {y[m].mean():.4f}, ожидание {ex[m].mean():.4f}, отношение {y[m].mean() / max(ex[m].mean(), 1e-9):.3f}; в длинных лентах (>= 80): {y[m & LONG[fid]].mean() / max(ex[m & LONG[fid]].mean(), 1e-9):.3f}'
        )


fm = lambda d, m: '{0:+6.1f}±{1:3.1f}'.format(d[m].mean() * 1e4, d[m].std(ddof=1) / np.sqrt(m.sum()) * 1e4)
for Adir in sys.argv[1:]:
    S = np.load(f'{Adir}/val_aux.npy').astype(np.float64)
    assert len(S) == n, (len(S), n)
    zc = zf(S[:, 0])
    base = nd(zc)
    ex = expect(zc)
    P(
        f'\n=== {Adir}\n  скор кликов: NDCG {base.mean():.5f} | 22.09 {base[A].mean():.5f} | 24.09 {base[B].mean():.5f}; столбцов {S.shape[1]}'
    )
    U = {'общий порядок, ранг в ленте': rk(S[:, 1])}
    if S.shape[1] > 2:
        U['порядок в категории, ранг в ленте'] = rk(S[:, 2])
        U['порядок в категории, ранг в своей категории'] = rk_cat(S[:, 2])
        U['общий порядок, ранг в своей категории'] = rk_cat(S[:, 1])
    U['контроль: случайный ранг'] = rk(rng.random(n))
    U['контроль: ранг по скору кликов (перевёрнутый)'] = 1.0 - rk(zc)
    res = {}
    for nm, u in U.items():
        deciles(nm, u, zc, ex)
        if nm.startswith('контроль: ранг по скору'):
            continue
        P(
            '    поправка «глубокие вниз»: z − α · max(0, u − τ) / (1 − τ); ΔNDCG ×1e-4: весь val | 22.09 | 24.09 | ленты >= 80'
        )
        for tau in (0.5, 0.7, 0.8, 0.9):
            for al in (0.1, 0.2, 0.4, 0.8):
                d = nd(zc - al * np.maximum(0.0, u - tau) / (1 - tau)) - base
                res[(nm, 'deep', tau, al)] = d
                P(f'      τ {tau:.1f} α {al:.1f}: {fm(d, ALL)} | {fm(d, A)} | {fm(d, B)} | {fm(d, LONG)}')
        P('    поправка «верхние вниз»: z − α · max(0, τ − u) / τ')
        for tau in (0.1, 0.2, 0.3):
            for al in (0.1, 0.2, 0.4):
                d = nd(zc - al * np.maximum(0.0, tau - u) / tau) - base
                res[(nm, 'top', tau, al)] = d
                P(f'      τ {tau:.1f} α {al:.1f}: {fm(d, ALL)} | {fm(d, A)} | {fm(d, B)} | {fm(d, LONG)}')
        ks = [k for k in res if k[0] == nm]
        ka = max(ks, key=lambda k: res[k][A].mean())
        kb = max(ks, key=lambda k: res[k][B].mean())
        d = np.concatenate([res[ka][B], res[kb][A]])
        P(
            f'    выбор на одном дне → оценка на другом: по 22.09 {ka[1:]} → 24.09 {res[ka][B].mean() * 1e4:+.1f}; по 24.09 {kb[1:]} → 22.09 {res[kb][A].mean() * 1e4:+.1f}; вместе {d.mean() * 1e4:+.1f} ± {d.std(ddof=1) / np.sqrt(len(d)) * 1e4:.1f}'
        )
P('P134_DONE')
