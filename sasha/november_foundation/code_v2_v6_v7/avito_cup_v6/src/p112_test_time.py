"""v6 22.11 p112: как ленты test распределены по времени и где у них кончается «будущее» — для переноса оценок с блока 17–19.09 на public и private.
Для test и для отложенных лент блока 17–19.09 (ленты 3,0–3,15 млн): по десятым долям лент во времени — границы (МСК), доля лент с покрытием X2 >= 20 %,
доля покрытых строк, часы до конца периода. Public — первые 30 % лент test по времени, private — остальные.
python p112_test_time.py"""

import os, numpy as np, datetime as dt

D = os.path.expanduser('./cup3/data')
P = lambda *a: print(*a, flush=True)


def part(name, ts, cl, cov, lo=None):
    off = np.concatenate([[0], np.cumsum(cl)])
    fc = np.add.reduceat(cov.astype(np.float64), off[:-1]) / cl
    o = np.argsort(ts, kind='stable')
    n = len(o)
    end = ts.max()
    P(
        f'\n{name}: лент {n}, период {dt.datetime.utcfromtimestamp(int(ts.min()) + 10800):%d.%m %H:%M} – {dt.datetime.utcfromtimestamp(int(end) + 10800):%d.%m %H:%M} МСК'
    )
    P(
        '  десятая доля лент | начало (МСК) | часов до конца периода (начало доли) | лент с покрытием >= 20 % | покрыто строк'
    )
    for i in range(10):
        ix = o[i * n // 10 : (i + 1) * n // 10]
        rows = np.concatenate([np.arange(off[j], off[j + 1]) for j in ix[:20000]])
        P(
            f'  {i + 1:2d} | {dt.datetime.utcfromtimestamp(int(ts[ix].min()) + 10800):%d.%m %H:%M} | {(end - ts[ix].min()) / 3600:6.1f} | {(fc[ix] >= 0.2).mean():.3f} | {cov[rows].mean():.3f}'
        )
    for nm, a, b in (
        ('первые 30 % (public)', 0.0, 0.3),
        ('поздние 70 % (private)', 0.3, 1.0),
        ('последние 40 %', 0.6, 1.0),
        ('последние 20 %', 0.8, 1.0),
    ):
        ix = o[int(a * n) : int(b * n)]
        h = (end - ts[ix]) / 3600.0
        P(
            f'  {nm}: покрытие >= 20 % у {(fc[ix] >= 0.2).mean():.3f} лент; до конца периода < 12 ч у {(h < 12).mean():.3f}, < 24 ч у {(h < 24).mean():.3f}, < 48 ч у {(h < 48).mean():.3f}; медиана {np.median(h):.1f} ч'
        )


ts = np.load(f'{D}/test/ts.npy').astype(np.int64)
cl = np.load(f'{D}/test/c_len.npy').astype(np.int64)
xt = './tmp/v6_kek/x2/test_x2.npy'
X = np.load(xt if os.path.exists(xt) else './tmp/v6_kek/x2/test_x2_i8.npy', mmap_mode='r')
cov = np.asarray(X[:, -1 if X.shape[1] != 37 else 36]) > 0
part('test', ts, cl, cov)
tsa = np.load(f'{D}/train/ts.npy').astype(np.int64)
cla = np.load(f'{D}/train/c_len.npy').astype(np.int64)
offa = np.concatenate([[0], np.cumsum(cla)])
LO, HI = 3000000, 3150000
m = np.flatnonzero(tsa[LO:HI] >= 1789592448) + LO
Xa = np.load('./tmp/v6_kek/x2/train_x2_all_i8.npy', mmap_mode='r')
cva = np.concatenate([np.asarray(Xa[offa[j] : offa[j + 1], 36]) > 0 for j in m])
part('отложенные ленты блока 17–19.09 (из лент 3,0–3,15 млн)', tsa[m], cla[m], cva)
P('P112_DONE')
