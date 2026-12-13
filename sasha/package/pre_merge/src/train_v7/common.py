import numpy as np, os, json

DATA = os.environ.get('CUP7_DATA', './data/cup7/data')
_ED = os.environ.get('CUP7_EMB', './data/cup7/emb')
EMB = {'train': f'{_ED}/train.memmap', 'val': f'{_ED}/val.memmap', 'test': f'{_ED}/test.memmap'}
EMB_N = {'train': 81557944, 'val': 2516711, 'test': 4710948}


def load(part, keys=None, mmap=True):
    d = f'{DATA}/{part}'
    out = {}
    for f in sorted(os.listdir(d)):
        if not f.endswith('.npy'):
            continue
        k = f[:-4]
        if keys is not None and k not in keys:
            continue
        out[k] = np.load(f'{d}/{f}', mmap_mode='r' if mmap else None)
    return out


def emb(part):
    return np.memmap(EMB[part], np.int8, 'r', shape=(EMB_N[part], 128))


def feed_index(off):
    n = len(off) - 1
    return np.repeat(np.arange(n, dtype=np.int32), np.diff(off))


def ndcg_feeds(score, tgt, off, return_per_feed=False):
    """NDCG over all candidates per feed; ties: clicked ranked lower (sort by score desc, then target asc).
    Feeds without clicks are skipped (returned as nan in per-feed)."""
    n = len(off) - 1
    fi = feed_index(off)
    # sort within feed: by feed asc, score desc, tgt asc
    order = np.lexsort((tgt, -score.astype(np.float64), fi))
    t_sorted = tgt[order].astype(np.float64)
    rank = np.arange(len(score)) - np.repeat(off[:-1], np.diff(off))
    disc = 1.0 / np.log2(rank + 2.0)
    dcg = np.bincount(fi, weights=t_sorted * disc, minlength=n)
    # ideal: clicks first
    order_i = np.lexsort((-tgt.astype(np.int32), fi))
    ti = tgt[order_i].astype(np.float64)
    idcg = np.bincount(fi, weights=ti * disc, minlength=n)
    per = np.full(n, np.nan)
    m = idcg > 0
    per[m] = dcg[m] / idcg[m]
    if return_per_feed:
        return per
    return float(np.nanmean(per))
