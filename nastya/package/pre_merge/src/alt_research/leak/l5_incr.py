import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import polars as pl

from lib import load, ndcg_feed

V = load('val')
nV = len(V['item'])
code = V['code']
y = V['tgt'].astype(np.int64)
nf = len(V['M'])
ts_row = np.repeat(V['ts'], V['M']).astype(np.int64)


def zfeed(x):
    x = x.astype(np.float64)
    s = np.bincount(code, x, nf)
    n = np.bincount(code, minlength=nf)
    m = s / n
    v = np.bincount(code, (x - m[code]) ** 2, nf) / n
    return (x - m[code]) / np.sqrt(v[code] + 1e-12)


B = np.load(os.path.join(os.environ.get('LEAK_CACHE', 'cache'), 'final8_bag_coh_skm_val.npz'))
kb = pl.DataFrame(
    {
        'feed_id': B['feed_id'].astype(np.int64),
        'item_id': B['item_id'].astype(np.int64),
        'b4': B['pub_k4'],
        'b7': B['priv_k7'],
        'bf': B['fresh'],
    }
)
kv = pl.DataFrame(
    {'feed_id': np.repeat(V['feed_id'], V['M']).astype(np.int64), 'item_id': V['item'].astype(np.int64)}
).with_row_index('r')
J = kv.join(kb, on=['feed_id', 'item_id'], how='left').sort('r')
assert J['b4'].null_count() == 0
base = {r: zfeed(J[c].to_numpy()) for r, c in (('k4', 'b4'), ('k7', 'b7'), ('fresh', 'bf'))}


fdf = pl.DataFrame({'i': np.arange(nf), 'u': V['user_id'], 'ts': V['ts']})
last = fdf.filter(pl.col('u') > 0).sort('ts').group_by('u').agg(pl.col('i').last())['i'].to_numpy()
scored = V['user_id'] == 0
scored[last] = True
pid = np.where(V['user_id'] > 0, V['user_id'].astype(np.int64), -V['feed_id'].astype(np.int64))
halves = []
for s in range(3):
    h = (np.abs(pid * 2654435761 + s * 97531) // 7) % 2 == 0
    halves += [(h & scored, ~h & scored), (~h & scored, h & scored)]
print('scored', scored.sum())
nd_base = {r: ndcg_feed(code, y, base[r]) for r in base}
print('base NDCG scored:', {r: round(nd_base[r][scored].mean(), 5) for r in base})
W = (-3, -2, -1, -0.5, -0.25, -0.1, 0.0, 0.1, 0.25, 0.5, 1, 2, 3)


def honest(name, x):
    x = np.nan_to_num(x.astype(np.float64))
    out = []
    for r in ('k4', 'k7'):
        tab = np.stack([ndcg_feed(code, y, base[r] + w * x) for w in W])
        g = []
        for fit, held in halves:
            wi = int(np.argmax(tab[:, fit].mean(1)))
            g.append(tab[wi, held].mean() - nd_base[r][held].mean())
        g = np.array(g)
        best = tab[:, scored].mean(1) - nd_base[r][scored].mean()
        out.append(
            f'{r}: honest {g.mean():+.5f} ({(g > 0).sum()}/6) best-fixed {best.max():+.5f} @w={W[int(np.argmax(best))]}'
        )
    cov = np.mean(x != 0)
    print(f'{name:>34s} cov {cov:.3f} | ' + ' | '.join(out), flush=True)


if __name__ == '__main__':
    A = pl.DataFrame(
        {
            'r': np.arange(nV),
            'g': code,
            'it': V['item'].astype(np.int64),
            'ts': ts_row,
            'f1': V['f'][:, 0],
            'f3': V['f'][:, 2],
            'f5': V['f'][:, 4],
        }
    ).sort(['it', 'ts', 'g'])
    A = A.with_columns(
        [pl.col(c).shift(-1).over('it').alias(c + '_n') for c in ('ts', 'g', 'f1', 'f3', 'f5')]
        + [pl.col(c).shift(1).over('it').alias(c + '_p') for c in ('ts', 'f5')]
        + [pl.len().over('it').alias('n_it'), pl.col('ts').rank('ordinal').over('it').alias('k_it')]
    ).sort('r')
    a = lambda c: A[c].to_numpy().astype(np.float64)
    has_n = ~np.isnan(a('ts_n'))
    gap = np.where(has_n, a('ts_n') - a('ts'), np.nan)
    d5 = np.where(has_n, a('f5_n') - a('f5'), 0.0)
    d5p = np.where(~np.isnan(a('ts_p')), a('f5') - a('f5_p'), 0.0)
    n_later = a('n_it') - a('k_it')
    f13same = has_n & (a('f1_n') == a('f1')) & (a('f3_n') == a('f3'))

    honest('f5 next up (sign)', np.sign(d5))
    for lo, hi in ((0, 1800), (1800, 6 * 3600), (6 * 3600, 24 * 3600), (24 * 3600, 1e9)):
        m = (gap >= lo) & (gap < hi)
        honest(f'f5 next sign gap {lo // 3600}-{hi // 3600}h', np.where(m, np.sign(d5), 0.0))
    honest('dead: f5 same & gap>6h', (has_n & (gap > 6 * 3600) & (d5 == 0)).astype(float))
    honest('f5 prev delta sign (past)', np.sign(d5p))
    honest('n later impressions in split', np.log1p(n_later))
    honest('reappear with same f1&f3', f13same.astype(float))

    Hh = pl.DataFrame({'g2': V['hcode'], 'it': V['h_item'].astype(np.int64), 'ty': V['h_type']}).with_columns(
        pl.Series('hts', V['ts'][V['hcode']].astype(np.int64))
    )
    C = pl.DataFrame({'r': np.arange(nV), 'g': code, 'it': V['item'].astype(np.int64), 'ts': ts_row})
    Jh = C.join(Hh, on='it').filter((pl.col('g') != pl.col('g2')))
    for later, nm in ((True, 'later'), (False, 'earlier')):
        for ty in (None, 1):
            q = Jh.filter((pl.col('hts') > pl.col('ts')) if later else (pl.col('hts') <= pl.col('ts')))
            if ty:
                q = q.filter(pl.col('ty') == ty)
            cnt = q.group_by('r').len()
            x = np.zeros(nV)
            x[cnt['r'].to_numpy()] = np.log1p(cnt['len'].to_numpy())
            honest(f'in {nm} histories{" type1" if ty else ""}', x)
