"""v6 22.11 p99: признаки будущих показов (X2, 37 столбцов, стандартизованы по val) — val против public (первые 30 % лент test по времени),
private (поздние 70 %) и train (дни 11–13, пул прорежен до плотности test). Зачем: три файла подряд с большим весом сетей с X2 росли на val и падали на public.
Печать: доля покрытых строк, доля лент с покрытием >= 20 %, средние ключевых признаков на покрытых строках (в sd val). python p99_x2_shift.py"""

import os, numpy as np

P = lambda *a: print(*a, flush=True)
D = os.path.expanduser('./cup3/data')
X = './tmp/v6_kek/x2'
FE = (
    ['tte_h', 'b1_lgap']
    + [f'b1_df{i}' for i in range(1, 6)]
    + ['b1_hour', 'b1_cross_msk', 'b1_cross_utc', 'b2_lgap', 'b2_df5']
    + [f'l1d_df{i}' for i in range(1, 6)]
    + [f'l4d_df{i}' for i in range(1, 6)]
    + ['n_0_30m', 'n_30m_6h', 'n_6h_1d', 'n_1d_4d', 'n_past1d', 'n_fut', 'prev_df5', 'prev_lgap']
) + ['corr', 'f_no30m', 'f_no2', 'f_no1d', 'f_no4d', 'f_noprev', 'covered']
KEY = [
    'tte_h',
    'b1_lgap',
    'b1_df1',
    'b2_lgap',
    'n_0_30m',
    'n_30m_6h',
    'n_6h_1d',
    'n_1d_4d',
    'n_fut',
    'n_past1d',
    'corr',
    'f_no30m',
    'f_no2',
    'f_no1d',
    'f_no4d',
]


def part(name, x, cl, mask_feeds=None):
    off = np.concatenate([[0], np.cumsum(cl)])
    nf = len(cl)
    if mask_feeds is None:
        mask_feeds = np.ones(nf, bool)
    rows = np.repeat(mask_feeds, cl)
    xx = np.asarray(x[rows], np.float32)
    cov = xx[:, 36] > 0
    fc = np.add.reduceat(np.asarray(x[:, 36], np.float32) > 0, off[:-1])[mask_feeds] / cl[mask_feeds]
    P(
        f'{name:<10} лент {mask_feeds.sum():6d} строк {rows.sum():9d} | покрыто строк {cov.mean():.3f} | лент с покрытием >= 20 %: {(fc >= 0.2).mean():.3f}, >= 50 %: {(fc >= 0.5).mean():.3f}'
    )
    return xx[cov].mean(0), np.median(xx[cov], 0)


vx = np.load(f'{X}/val_x2.npy', mmap_mode='r')
tx = np.load(f'{X}/test_x2.npy', mmap_mode='r')
vcl = np.load(f'{D}/val/c_len.npy').astype(np.int64)
tcl = np.load(f'{D}/test/c_len.npy').astype(np.int64)
tts = np.load(f'{D}/test/ts.npy').astype(np.int64)
assert len(vx) == vcl.sum() and len(tx) == tcl.sum()
o = np.argsort(tts, kind='stable')
pub = np.zeros(len(tcl), bool)
pub[o[: int(round(0.3 * len(tcl)))]] = True
R = {}
R['val'] = part('val', vx, vcl)
R['public'] = part('public', tx, tcl, pub)
R['private'] = part('private', tx, tcl, ~pub)
trf = f'{X}/train_x2_d1113.npy'
if os.path.exists(trf):
    trx = np.load(trf, mmap_mode='r')
    trfe = np.load(f'{X}/train_feeds_d1113.npy')
    trcl = np.load(f'{D}/train/c_len.npy').astype(np.int64)[trfe]
    if len(trx) == trcl.sum():
        R['train1113'] = part('train1113', trx, trcl)
P('\nсредние на покрытых строках (единицы — sd val; у флагов — доля):')
P(f'{"признак":<10} ' + ' '.join(f'{k:>10}' for k in R))
for k in KEY:
    j = FE.index(k)
    P(f'{k:<10} ' + ' '.join(f'{R[n][0][j]:10.3f}' for n in R))
P('P99_DONE')
