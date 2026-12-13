import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

from lib import load, report, rank_in_group

V = load('val')
T = load('test')
code, y = V['code'], V['tgt'].astype(np.int64)
nf = len(V['M'])
npos_f = np.bincount(code, weights=y, minlength=nf)
print('val feeds', nf, 'rows', len(y), 'CTR', y.mean(), 'feeds w/o pos', (npos_f == 0).sum())

rng = np.random.default_rng(1)
report('random', code, y, rng.random(len(y)))
report('idx in list', code, y, V['idx'].astype(float))
report('idx from end', code, y, (np.repeat(V['M'], V['M']) - V['idx']).astype(float))
report('eidx', code, y, V['eidx'].astype(float))
report('item_id', code, y, V['item'].astype(float))
for j in range(5):
    report(f'f{j + 1}', code, y, V['f'][:, j].astype(float))


o = np.lexsort((V['eidx'], code))
e, c = V['eidx'][o].astype(np.int64), code[o]
same = c[1:] == c[:-1]
d1 = (e[1:] - e[:-1])[same]
print('eidx gaps within feed: share ==1', (d1 == 1).mean(), ' ==0', (d1 == 0).mean(), ' median', np.median(d1))
print('eidx table size val', V['eidx'].max(), 'min', V['eidx'].min(), 'missing(-1) share', (V['eidx'] < 0).mean())


miss = V['eidx'] < 0
print(
    'cand missing emb: share',
    miss.mean(),
    'CTR miss',
    y[miss].mean() if miss.any() else None,
    'CTR ok',
    y[~miss].mean(),
)


def corr(a, b):
    return np.corrcoef(a.astype(float), b.astype(float))[0, 1]


for nm in ('part', 'row', 'feed_id', 'user_id'):
    print(
        f'feed-level corr {nm}: ts {corr(V[nm], V["ts"]):+.3f} npos {corr(V[nm], npos_f):+.3f} M {corr(V[nm], V["M"]):+.3f} H {corr(V[nm], V["H"]):+.3f}'
    )
print('ts sorted within part?', np.mean([np.all(np.diff(V['ts'][V['part'] == p]) >= 0) for p in np.unique(V['part'])]))
print(
    'feed_id sorted within part?',
    np.mean([np.all(np.diff(V['feed_id'][V['part'] == p]) >= 0) for p in np.unique(V['part'])]),
)


key = code * (1 << 31) + V['item'].astype(np.int64)
u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
dup = cnt[inv] > 1
print('dup item in feed: rows share', dup.mean(), 'CTR dup', y[dup].mean() if dup.any() else None)


def count_in(items, pool):
    uu, cc = np.unique(pool, return_counts=True)
    p = np.searchsorted(uu, items)
    p = np.clip(p, 0, len(uu) - 1)
    return np.where(uu[p] == items, cc[p], 0)


nval = count_in(V['item'], V['item']) - 1
ntest = count_in(V['item'], T['item'])
nvh = count_in(V['item'], V['h_item'])
nth = count_in(V['item'], T['h_item'])
for nm, x in (
    ('n other val feeds', nval),
    ('n test feeds', ntest),
    ('n in val histories', nvh),
    ('n in test histories', nth),
):
    print(f'{nm}: cover {np.mean(x > 0):.3f}  CTR>0 {y[x > 0].mean():.4f}  CTR=0 {y[x == 0].mean():.4f}')
    report(nm, code, y, x.astype(float) + 1e-6 * rng.random(len(y)))


own = np.zeros(len(y), bool)
hset = {}
for i in range(nf):
    a, b = V['hoff'][i], V['hoff'][i + 1]
    if b > a:
        s = set(V['h_item'][a:b].tolist())
        ca, cb = V['coff'][i], V['coff'][i + 1]
        own[ca:cb] = [it in s for it in V['item'][ca:cb].tolist()]
print('cand in own history share', own.mean(), 'CTR', y[own].mean() if own.any() else None)
