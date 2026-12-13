"""v6 22.11 p101: согласие сетей с нуля (K16) с доученными сетями G6 и с семейством без X2 (U10) — по лентам val, public и private, по горизонту будущих показов.
Зачем: на val добавление сетей K к лучшему файлу давало плюс во всех корзинах горизонта, на public — минус (−0,9, −1,5, −3,7 по трём файлам).
Если сети K на public ведут себя иначе, чем на val (ниже корреляция с G6 при том же горизонте), — это сдвиг входа, а не шум val.
Мера: средняя по лентам корреляция Пирсона средних z двух наборов. Корзины горизонта — как в p100 (квартили tte_h покрытых лент val). python p101_k_vs_g6_agreement.py"""

import os, numpy as np

P = lambda *a: print(*a, flush=True)
R = os.path.expandvars('$SASHA_STORE/avito_cup_v6/runs')
D = os.path.expanduser('./cup3/data')
X = './tmp/v6_kek/x2'
K16 = (
    'v6k_x2_pd045_drop00_s74 v6k_x2_pd045_drop00_s75 v6k_x2_pd045_drop00_s71 v6k_x2_ssl_pd045_drop00_s74 v6k_x2_pd045_drop00_s72 v6k_x2_pd045_drop00_s73 v6k_x2_pd045_drop00_s76 '
    'v6k_x2_pd045_drop00_h_s77 v6k_x2_pd045_drop00_h_s78 v6k_x2_ssl_pd045_drop00_s75 v6k_x2_ssl_pd045_drop00_h_s81 v6k_x2_ssl_pd045_drop00_h_s82 v6k_x2_ssl_pd045_drop00_h_s83 '
    'v6k_x2_cat5_pd045_drop00_h_s84 v6k_x2_ld4_pd045_drop00_h_s84 v6k_x2_pop14_pd045_drop00_h_s92'
).split()
K4 = 'v6k_x2_pd045_drop00_s74 v6k_x2_pd045_drop00_s75 v6k_x2_pd045_drop00_s71 v6k_x2_ssl_pd045_drop00_s74'.split()
G6 = 'v6x_ssl_pd045_s74_x2g v6x_ssl_pd045_s75_x2g v6x_ssl_pd045_drop00_s74_x2g v6x_ssl_pd045_s76_x2g v6x_ssl_pd045_s73_x2g v6xg_pd045_drop00_s74_x2g'.split()
U10 = 'v6g_pop_pd045_s71 v6g_pop_pd045_s72 v6g_pop_pd045_s73 v6g_pop_pd045_s74 v6g_pop_pd045_s75 v6g_pop_pd045_s76 v6_pop_ssl_pd045_s73 v6_pop_ssl_pd045_s74 v6_pop_ssl_pd045_s75 v6_pop_ssl_pd045_s76'.split()
EDGES = [-np.inf, -0.651, 0.212, 0.939, np.inf]


def setup(part):
    cl = np.load(f'{D}/{part}/c_len.npy').astype(np.int64)
    off = np.concatenate([[0], np.cumsum(cl)])
    fid = np.repeat(np.arange(len(cl)), cl)
    x = np.load(f'{X}/{part}_x2.npy', mmap_mode='r')
    c = np.asarray(x[:, 36], np.float64) > 0
    t = np.asarray(x[:, 0], np.float64)
    sc = np.add.reduceat(c.astype(np.float64), off[:-1])
    ft = np.where(sc > 0, np.add.reduceat(t * c, off[:-1]) / np.maximum(sc, 1), np.nan)
    return cl, off, fid, ft


def zf(s, cl, off, fid):
    m = np.add.reduceat(s, off[:-1]) / cl
    v = np.add.reduceat(s * s, off[:-1]) / cl - m * m
    return (s - m[fid]) / np.sqrt(np.maximum(v, 1e-12))[fid]


def famz(names, part, cl, off, fid):
    return zf(
        np.mean([zf(np.load(f'{R}/{n}/{part}_zs.npy').astype(np.float64).ravel(), cl, off, fid) for n in names], 0),
        cl,
        off,
        fid,
    )


def fcorr(a, b, cl, off):  # z уже по лентам: корреляция = среднее произведения
    return np.add.reduceat(a * b, off[:-1]) / cl


for part in ('val', 'test'):
    cl, off, fid, ft = setup(part)
    Z = {nm: famz(ns, part, cl, off, fid) for nm, ns in (('K16', K16), ('K4', K4), ('G6', G6), ('U10', U10))}
    C = {pr: fcorr(Z[pr[0]], Z[pr[1]], cl, off) for pr in (('K16', 'G6'), ('K4', 'G6'), ('K16', 'U10'), ('G6', 'U10'))}
    if part == 'val':
        masks = [('val', np.ones(len(cl), bool))]
    else:
        tts = np.load(f'{D}/test/ts.npy').astype(np.int64)
        o = np.argsort(tts, kind='stable')
        pub = np.zeros(len(cl), bool)
        pub[o[: int(round(0.3 * len(cl)))]] = True
        masks = [('public', pub), ('private', ~pub)]
    for pn, pm in masks:
        bins = [('без покрытия', pm & np.isnan(ft))] + [
            (f'гор. {i + 1}', pm & ~np.isnan(ft) & (ft >= EDGES[i]) & (ft < EDGES[i + 1])) for i in range(4)
        ]
        P(
            f'{pn}: лент {int(pm.sum())}; корреляция по лентам (по корзинам: без покрытия | горизонт 1 | 2 | 3 | 4 (длинный); в скобках — лент)'
        )
        P('   лент: ' + ' | '.join(f'{int(m.sum()):5d}' for _, m in bins))
        for pr, cc in C.items():
            P(
                f'   {pr[0]:>4}–{pr[1]:<4} '
                + ' | '.join(f'{cc[m].mean():.4f}' if m.sum() >= 30 else '   —  ' for _, m in bins)
                + f'   всё {cc[pm].mean():.4f}'
            )
P('P101_DONE')
