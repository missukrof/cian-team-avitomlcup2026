import glob, sys, time
from multiprocessing.pool import ThreadPool
import numpy as np, polars as pl

D, RP = sys.argv[1], sys.argv[2]
t0 = time.time()
LO, HI = 1 / 62, 61 / 62


def read(args):
    path, days, train = args
    cols = ['feed_id', 'timestamp', 'user_id', 'item_id', 'f5', 'target'] + (['pos'] if train else [])
    d = pl.read_parquet(path, columns=cols)
    if days:
        d = d.filter(((pl.col('timestamp').cast(pl.Int64) + 10800) // 86400).is_in(days))
    e = d.explode([c for c in ('item_id', 'f5', 'target', 'pos') if c in d.columns])
    return {c: e[c].to_numpy() for c in e.columns}


def load(part, days=None):
    fs = sorted(glob.glob(f'{D}/{part}/impressions/*.parquet'))
    with ThreadPool(12) as p:
        parts = p.map(read, [(f, days, part == 'train') for f in fs], chunksize=4)
    o = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    print(f'loaded {part}: {len(o["feed_id"]):,} rows [{time.time() - t0:.0f}s]', flush=True)
    return o


def pairs(e, qmask):
    it, ts, fd, us = (
        e['item_id'].astype(np.int64),
        e['timestamp'].astype(np.int64),
        e['feed_id'].astype(np.int64),
        e['user_id'].astype(np.int64),
    )
    o = np.lexsort((ts, it))
    it_s, ts_s, fd_s, us_s = it[o], ts[o], fd[o], us[o]
    key = (it_s << 32) | ts_s
    q = np.flatnonzero(qmask)
    start = np.searchsorted(key, (it[q] << 32) | (ts[q] + 1800), 'left')
    nxt = np.full(len(q), -1)
    for k in range(64):
        j = np.minimum(start + k, len(key) - 1)
        ok = (
            (start + k < len(key))
            & (it_s[j] == it[q])
            & (fd_s[j] != fd[q])
            & ~((us[q] > 0) & (us_s[j] == us[q]))
            & (nxt < 0)
        )
        nxt[ok] = j[ok]
    keep = nxt >= 0
    return q[keep], o[nxt[keep]]


def strength(y, grew, sel):
    up, dn = sel & grew, sel & ~grew
    if up.sum() < 300 or dn.sum() < 300:
        return '      n/a       '
    cu, cd = y[up].mean(), y[dn].mean()
    se = np.sqrt((1 - cu) / max(cu * up.sum(), 1e-9) + (1 - cd) / max(cd * dn.sum(), 1e-9))
    return f'{np.log(cu / cd):+.3f}±{se:.3f} (n {sel.sum():>7})'


def table(name, e, q, l, extra=()):
    y = e['target'][q].astype(float)
    q5, l5 = e['f5'][q], e['f5'][l]
    gap = e['timestamp'][l].astype(np.int64) - e['timestamp'][q].astype(np.int64)
    real = (
        (q5 > 0)
        & (l5 > 0)
        & (np.abs(q5 - LO) > 1e-5)
        & (np.abs(q5 - HI) > 1e-5)
        & (np.abs(l5 - LO) > 1e-5)
        & (np.abs(l5 - HI) > 1e-5)
    )
    grew = l5 > q5
    bands = ((1800, 21600, '30m-6h'), (21600, 86400, '6-24h'), (86400, 4 * 86400, '1-4d'))
    rows = [('all pairs', np.ones(len(q), bool)), ('real f5 values only', real)] + [(n, real & m) for n, m in extra]
    print(
        f'--- {name}: {len(q):,} pairs; share with a mass point {1 - real.mean():.4f}; f5 = 0 at the query {np.mean(q5 == 0):.4f}',
        flush=True,
    )
    for rn, m in rows:
        print(
            f'  {rn:38s} ' + ' | '.join(f'{bn} {strength(y, grew, m & (gap >= a) & (gap < b))}' for a, b, bn in bands),
            flush=True,
        )


va = load('val')
qv, lv = pairs(va, np.ones(len(va['feed_id']), bool))
table('val (pool = val)', va, qv, lv)
tr = load('train', [20713, 20714, 20715])
rp = np.load(RP)
o = np.argsort(rp['feed_id'])
rf, rpp = rp['feed_id'][o], rp['p'][o]
k = np.searchsorted(rf, tr['feed_id']).clip(0, len(rf) - 1)
rand = np.where(rf[k] == tr['feed_id'], rpp[k], 0.0) > 0.5
qm = (tr['feed_id'].astype(np.int64) * 2654435761 % 4294967296) % 100 < 25
qt, lt = pairs(tr, qm)
pos = tr['pos'][lt].astype(np.int64)
qpos = tr['pos'][qt].astype(np.int64)
table(
    'train last window, dense pool',
    tr,
    qt,
    lt,
    extra=[
        ('later at production position < 10', pos < 10),
        ('later at position 10-49', (pos >= 10) & (pos < 50)),
        ('later at position >= 50', pos >= 50),
        ('later in a random-order feed', rand[lt]),
        ('later in a production-order feed', ~rand[lt]),
        ('query in a random-order feed', rand[qt]),
        ('query at position >= 50', qpos >= 50),
    ],
)
print(f'done [{time.time() - t0:.0f}s]', flush=True)
