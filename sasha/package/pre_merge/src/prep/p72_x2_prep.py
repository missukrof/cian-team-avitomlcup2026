"""v6 20.11 p72: признаки будущих показов товара (X2 — признаки модели M1 основной сессии, cup/m1_future.py) в порядке данных cup3, для сетей семейства v6.
Источники (feed_id, item_id): val — out/m1/feats_val_th.parquet + corr_val_th.parquet (горизонт как у test); test — feats_test.parquet + corr_test.parquet;
train — out/m1/train_1108/feats_train_thin.parquet + corr_train_thin_oof.parquet: все показы train дней 11–13 (ts >= 1789592448), пул будущих показов
прорежен до 2,8 % лент (плотность test), поправка — моделью, не видевшей своего дня.
Кодировка: 30 признаков (счётчики — log1p), стандартизация по val (среднее и sd по конечным значениям), обрезка ±5, NaN -> 0; поправка corr так же;
6 флагов: нет показа позже 30 мин, нет второго, нет в (30 мин; 1 сут], нет в (1; 4 сут], нет прошлого показа, покрыта (n_fut > 0). Итого 37 столбцов, float16.
Выход ./data/x2_37: val_x2.npy, test_x2.npy, train_x2_d1113.npy (строки лент train с ts >= B2 в порядке cup3), train_feeds_d1113.npy (их номера), stats.json."""

import numpy as np, polars as pl, os, json, time

t0 = time.time()
P = lambda *a: print(*a, f'[{time.time() - t0:.0f}s]', flush=True)
D = os.environ.get('CUP3_DATA', './data/cup3')
OUT = os.environ.get('CUP3_X2', './data/x2_37')
os.makedirs(OUT, exist_ok=True)
M1 = os.environ.get('M1_OUT_DIR', './data/m1')
TR = os.environ.get('M1_TRAIN_DIR', './data/m1/train_1108')
B2 = 1789592448
FE = (
    ['tte_h', 'b1_lgap']
    + [f'b1_df{i}' for i in range(1, 6)]
    + ['b1_hour', 'b1_cross_msk', 'b1_cross_utc', 'b2_lgap', 'b2_df5']
    + [f'l1d_df{i}' for i in range(1, 6)]
    + [f'l4d_df{i}' for i in range(1, 6)]
    + ['n_0_30m', 'n_30m_6h', 'n_6h_1d', 'n_1d_4d', 'n_past1d', 'n_fut', 'prev_df5', 'prev_lgap']
)
CNT = ['n_0_30m', 'n_30m_6h', 'n_6h_1d', 'n_1d_4d', 'n_past1d', 'n_fut']
FLG = ['b1_lgap', 'b2_lgap', 'l1d_df1', 'l4d_df1', 'prev_lgap']
assert len(FE) == 30


def keys(part, feeds=None):
    cl = np.load(f'{D}/{part}/c_len.npy').astype(np.int64)
    fid = np.load(f'{D}/{part}/feed_id.npy').astype(np.int64)
    it = np.load(f'{D}/{part}/c_item.npy', mmap_mode='r')
    off = np.concatenate([[0], np.cumsum(cl)])
    if feeds is None:
        return pl.DataFrame({'feed_id': np.repeat(fid, cl), 'item_id': np.asarray(it).astype(np.int64)}).with_row_index(
            'r'
        )
    rows = np.concatenate([np.arange(off[f], off[f + 1]) for f in feeds]) if len(feeds) < 1000 else None
    if rows is None:
        m = np.zeros(len(cl), bool)
        m[feeds] = True
        rows = np.flatnonzero(np.repeat(m, cl))  # ленты по возрастанию номера — порядок cup3 сохраняется
    return pl.DataFrame(
        {'feed_id': np.repeat(fid, cl)[rows], 'item_id': np.asarray(it)[rows].astype(np.int64)}
    ).with_row_index('r')


def raw(feats, corr, k):
    f = pl.read_parquet(feats, columns=['feed_id', 'item_id'] + FE).with_columns(
        pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), *[pl.col(c).cast(pl.Float32) for c in FE]
    )
    c = pl.read_parquet(corr, columns=['feed_id', 'item_id', 'corr']).with_columns(
        pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), pl.col('corr').cast(pl.Float32)
    )
    j = k.join(f, on=['feed_id', 'item_id'], how='left').join(c, on=['feed_id', 'item_id'], how='left').sort('r')
    assert j.height == k.height, (j.height, k.height)
    nn = int(j['n_fut'].null_count()), int(j['corr'].null_count())
    assert nn == (0, 0), ('нет строк признаков', nn)
    X = j.select(FE + ['corr']).to_numpy().astype(np.float32)
    del j, f, c
    for cnm in CNT:
        X[:, FE.index(cnm)] = np.log1p(X[:, FE.index(cnm)])
    return X


def enc(X, st):
    fl = np.stack([~np.isfinite(X[:, FE.index(c)]) for c in FLG] + [X[:, FE.index('n_fut')] > 0], 1).astype(np.float32)
    Z = (X - st['mu']) / st['sd']
    Z[~np.isfinite(Z)] = 0.0
    np.clip(Z, -5, 5, out=Z)
    return np.concatenate([Z, fl], 1).astype(np.float16)


Xv = raw(f'{M1}/feats_val_th.parquet', f'{M1}/corr_val_th.parquet', keys('val'))
P('val', Xv.shape)
mu = np.nanmean(np.where(np.isfinite(Xv), Xv, np.nan), 0)
sd = np.maximum(np.nanstd(np.where(np.isfinite(Xv), Xv, np.nan), 0), 1e-3)
st = {'mu': mu.astype(np.float32), 'sd': sd.astype(np.float32)}
json.dump(
    {
        'cols': FE + ['corr'] + [f'nan_{c}' for c in FLG] + ['covered'],
        'mu': [float(x) for x in mu],
        'sd': [float(x) for x in sd],
        'counts_log1p': CNT,
    },
    open(f'{OUT}/stats.json', 'w'),
    ensure_ascii=False,
    indent=1,
)


def rep(nm, X, E):
    P(
        f'{nm}: строк {len(E)}; покрыто {E[:, -1].astype(np.float32).mean():.4f}; есть показ позже 30 мин {1 - E[:, 31].astype(np.float32).mean():.4f}; есть прошлый показ {1 - E[:, 35].astype(np.float32).mean():.4f}; '
        f'средние z (b1_lgap, n_fut, n_past1d, corr): {[round(float(np.nanmean(np.where(E[:, i] != 0, E[:, i].astype(np.float32), np.nan))), 3) for i in (1, FE.index("n_fut"), FE.index("n_past1d"), 30)]}; tte_h сырой: среднее {np.nanmean(X[:, 0]):.1f}'
    )


Ev = enc(Xv, st)
np.save(f'{OUT}/val_x2.npy', Ev)
rep('val', Xv, Ev)
del Xv
Xt = raw(f'{M1}/feats_test.parquet', f'{M1}/corr_test.parquet', keys('test'))
Et = enc(Xt, st)
np.save(f'{OUT}/test_x2.npy', Et)
rep('test', Xt, Et)
del Xt, Et
ts = np.load(f'{D}/train/ts.npy').astype(np.int64)
feeds = np.flatnonzero(ts >= B2)
np.save(f'{OUT}/train_feeds_d1113.npy', feeds)
P('лент train с признаками', len(feeds))
Xr = raw(f'{TR}/feats_train_thin.parquet', f'{TR}/corr_train_thin_oof.parquet', keys('train', feeds))
Er = enc(Xr, st)
np.save(f'{OUT}/train_x2_d1113.npy', Er)
rep('train дни 11–13 (прореженные)', Xr, Er)
P('X2_PREP_DONE', Ev.shape[1])
