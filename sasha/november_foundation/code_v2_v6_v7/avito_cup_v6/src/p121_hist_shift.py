"""v6 22.11 p121: сдвиг между train и val / test по длине истории пользователя и по числу кандидатов — и качество сети в этих срезах.
(1) Распределение длины истории h_len: отложенные ленты train (3,0–3,15 млн), val, test (public / private). (2) NDCG сети по срезам длины истории на отложенных
лентах и на val. (3) Метрика отложенных лент, перевзвешенная под распределение длины истории test: если сети слабее там, где test плотнее, взвешивание лент при обучении
могло бы помочь — и проверять его можно той же перевзвешенной метрикой.
python p121_hist_shift.py <сеть с hold.npy и val_zs.npy> [<сеть> ...]"""

import sys, os, numpy as np

P = lambda *a: print(*a, flush=True)
D = os.path.expanduser('./cup3/data')
RUNS = os.path.expandvars('$SASHA_STORE/avito_cup_v6/runs')
LO, HI = 3000000, 3150000
B = [0, 1, 5, 20, 60, 150, 256, 100000]
NM = ['0', '1–4', '5–19', '20–59', '60–149', '150–255', '256']


def hist(h):
    return np.array([((h >= a) & (h < b)).mean() for a, b in zip(B[:-1], B[1:])])


ht = np.load(f'{D}/train/h_len.npy').astype(np.int64)
hv = np.load(f'{D}/val/h_len.npy').astype(np.int64)
hs = np.load(f'{D}/test/h_len.npy').astype(np.int64)
tst = np.load(f'{D}/test/ts.npy').astype(np.int64)
o = np.argsort(tst, kind='stable')
pub = np.zeros(len(tst), bool)
pub[o[: int(0.3 * len(o))]] = True
hh = ht[LO:HI]
P('длина истории: ' + ' | '.join(NM))
for nm, h in (
    ('train (отложенные)', hh),
    ('train (все)', ht),
    ('val', hv),
    ('test', hs),
    ('test public', hs[pub]),
    ('test private', hs[~pub]),
):
    P(f'  {nm:<20} ' + ' | '.join(f'{x:.3f}' for x in hist(h)) + f'   среднее {h.mean():.1f}')
w = hist(hs[~pub]) / np.maximum(hist(hh), 1e-9)
P('вес среза «private / отложенные»: ' + ' | '.join(f'{x:.2f}' for x in w))


def setup(cl, y):
    off = np.concatenate([[0], np.cumsum(cl)])
    nf = len(cl)
    n = int(off[-1])
    fid = np.repeat(np.arange(nf), cl)
    fsum = lambda v: np.add.reduceat(v, off[:-1])
    rng = np.random.default_rng(0)
    tie = rng.random(n) * 1e-7
    dc = np.concatenate([[0], np.cumsum(1.0 / np.log2(np.arange(int(cl.max())) + 2.0))])
    idcg = dc[fsum(y).astype(np.int64)]
    rank0 = np.arange(n) - np.repeat(off[:-1], cl)
    disc = 1.0 / np.log2(rank0 + 2.0)
    fkey = fid.astype(np.float64) * 256.0

    def nd(sc):
        oo = np.argsort(fkey - np.clip(sc, -100.0, 100.0) + tie, kind='stable')
        dcg = np.add.reduceat(y[oo] * disc, off[:-1])
        return np.where(idcg > 0, dcg / np.maximum(idcg, 1e-12), 0.0)

    return nd, n


cla = np.load(f'{D}/train/c_len.npy').astype(np.int64)
offa = np.concatenate([[0], np.cumsum(cla)])
a_, b_ = int(offa[LO]), int(offa[HI])
clh = cla[LO:HI]
ndh, nh = setup(clh, np.asarray(np.load(f'{D}/train/c_y.npy', mmap_mode='r')[a_:b_]).astype(np.float64))
clv = np.load(f'{D}/val/c_len.npy').astype(np.int64)
ndv, nv = setup(clv, np.load(f'{D}/val/c_y.npy').astype(np.float64))
bh = np.digitize(hh, B[1:-1])
bv = np.digitize(hv, B[1:-1])
wf = w[bh]
for net in sys.argv[1:]:
    xh = ndh(np.load(f'{RUNS}/{net}/hold.npy').astype(np.float64).ravel())
    xv = ndv(np.load(f'{RUNS}/{net}/val_zs.npy').astype(np.float64).ravel())
    P(
        f'\n{net}: отложенные {xh.mean():.5f}, перевзвешенные под длину истории private {np.average(xh, weights=wf):.5f}; val {xv.mean():.5f}'
    )
    P('  NDCG по срезам длины истории, отложенные: ' + ' | '.join(f'{xh[bh == k].mean():.4f}' for k in range(7)))
    P(
        '  NDCG по срезам длины истории, val:        '
        + ' | '.join(f'{xv[bv == k].mean():.4f}' if (bv == k).sum() > 30 else '  —   ' for k in range(7))
    )
    P(
        '  длина ленты в срезе, отложенные / val:    '
        + ' | '.join(
            f'{clh[bh == k].mean():.0f}/{clv[bv == k].mean():.0f}' if (bv == k).sum() > 30 else '—' for k in range(7)
        )
    )
P('P121_DONE')
