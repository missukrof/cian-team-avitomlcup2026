"""Общие функции cup3: загрузка плоских массивов, NDCG по всем кандидатам ленты."""

import os, numpy as np

DATA = os.path.expanduser(os.environ.get('CUP3_DATA', './data/cup3'))
N_EMB = 81557944 + 2516711 + 4710948
DAY0 = 1788642000 // 86400  # условный ноль для номера дня


def load(part, keys=None, mmap=True):
    d = {}
    p = f'{DATA}/{part}'
    for f in sorted(os.listdir(p)):
        k = f[:-4]
        if keys is not None and k not in keys:
            continue
        d[k] = np.load(f'{p}/{f}', mmap_mode='r' if mmap else None)
    if 'c_len' in d:
        d['c_off'] = np.concatenate([[0], np.cumsum(d['c_len'], dtype=np.int64)])
    if 'h_len' in d:
        d['h_off'] = np.concatenate([[0], np.cumsum(d['h_len'], dtype=np.int64)])
    return d


def emb_table():
    return np.memmap(f'{DATA}/emb_all.i8', np.int8, 'r', shape=(N_EMB, 128))


def ndcg_feeds(score, y, c_off):
    """NDCG по всем кандидатам каждой ленты (без отсечки). Возвращает вектор по лентам.
    Связи в score разрешаются случайно (через малый шум), чтобы константа не давала подарков."""
    n = len(c_off) - 1
    lens = np.diff(c_off)
    fid = np.repeat(np.arange(n), lens)
    rng = np.random.default_rng(0)
    tie = rng.random(len(score))
    order = np.lexsort((tie, -np.asarray(score, np.float64), fid))
    rank = np.arange(len(score)) - np.repeat(c_off[:-1], lens)  # позиция внутри ленты (0..)
    disc = 1.0 / np.log2(rank + 2.0)
    ys = np.asarray(y)[order].astype(np.float64)
    dcg = np.add.reduceat(ys * disc, c_off[:-1])
    npos = np.add.reduceat(np.asarray(y, np.float64), c_off[:-1]).astype(np.int64)
    cd = np.concatenate([[0], np.cumsum(1.0 / np.log2(np.arange(int(lens.max())) + 2.0))])
    idcg = cd[npos]
    return np.where(idcg > 0, dcg / np.maximum(idcg, 1e-12), 0.0)


def val_split(ts):
    """Маска поздней части val (24.09) — на ней честная проверка; ранняя (22.09) — для дообучения."""
    day = ts // 86400
    return day > np.median(np.unique(day))
