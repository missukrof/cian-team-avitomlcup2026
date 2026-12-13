import glob, numpy as np, polars as pl
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

D = 'data'
rng = np.random.default_rng(0)
NC = 54
vf = sorted(glob.glob(D + '/val/impressions/*.parquet'))
tf = sorted(glob.glob(D + '/test/impressions/*.parquet'))
v = pl.concat([pl.read_parquet(f, columns=['category_id', 'item_id__embedding_idx']) for f in vf])
cat = v['category_id'].explode().to_numpy().astype(np.int64)
idx = v['item_id__embedding_idx'].explode().to_numpy().astype(np.int64)
n = np.bincount(cat, minlength=NC)
used = np.where(n > 0)[0]
print('candidate rows by code (val):', {int(c): int(n[c]) for c in range(NC) if n[c]})
print('codes absent among val candidates:', [c for c in range(NC) if n[c] == 0])
E = np.fromfile(D + '/val/item_embeddings/data.memmap', dtype=np.int8).reshape(-1, 128)
ok = idx >= 0
X = E[idx[ok]].astype(np.float32)
c_ok = cat[ok]
mu = np.zeros((NC, 128))
for c in used:
    mu[c] = X[c_ok == c].mean(0)
g = X.mean(0)
Z = mu[used] - g
Z /= np.linalg.norm(Z, axis=1, keepdims=True)
SA = Z @ Z.T

h = pl.concat(
    [
        pl.read_parquet(f, columns=['history__category_id', 'history__event_type', 'history__event_source'])
        for f in vf + tf
    ]
).with_row_index('r')
hc = h.select('r', pl.col('history__category_id').alias('c')).explode('c').drop_nulls()
a = hc['c'].to_numpy().astype(np.int64)
r = hc['r'].to_numpy()
same = r[1:] == r[:-1]
T = np.bincount(a[:-1][same] * NC + a[1:][same], minlength=NC * NC).reshape(NC, NC).astype(np.float64)
print('history events:', len(a), '| events with code 0:', int((a == 0).sum()), '| with code 1:', int((a == 1).sum()))


def pmi(Cm):
    Cm = Cm[np.ix_(used, used)].copy()
    Cm = Cm + Cm.T
    np.fill_diagonal(Cm, 0)
    tot = Cm.sum()
    m = Cm.sum(1)
    ex = np.outer(m, m) / tot
    S = np.log((Cm + 1) / (ex + 1))
    np.fill_diagonal(S, 0)
    return S


SB = pmi(T)

cc = (
    pl.concat([pl.read_parquet(f, columns=['category_id']) for f in vf + tf]).with_row_index('r').explode('category_id')
)
I = np.zeros((cc['r'].max() + 1, NC), np.float32)
I[cc['r'].to_numpy(), cc['category_id'].to_numpy().astype(np.int64)] = 1
SC = pmi((I.T @ I).astype(np.float64))
k = len(used)
adj = np.where(np.diff(used) == 1)[0]
print(f'used codes: {k} ({used.min()}..{used.max()}), adjacent pairs: {len(adj)}')


def perm_test(S, nm, B=20000):
    obs = S[adj, adj + 1].mean()
    null = np.empty(B)
    for b in range(B):
        p = rng.permutation(k)
        null[b] = S[p[adj], p[adj + 1]].mean()
    z = (obs - null.mean()) / null.std()
    pv = (1 + (null >= obs).sum()) / (B + 1)
    d = 1 - (S - S.min()) / (S.max() - S.min())
    np.fill_diagonal(d, 0)
    lab = fcluster(linkage(squareform((d + d.T) / 2, checks=False), 'average'), 11, 'maxclust')
    sh = int((lab[adj] == lab[adj + 1]).sum())
    ns = np.array([(lab[p[adj]] == lab[p[adj + 1]]).sum() for p in (rng.permutation(k) for _ in range(5000))])
    print(
        f'{nm}: mean similarity of adjacent codes {obs:+.3f} vs random order {null.mean():+.3f} ± {null.std():.3f} -> z = {z:.1f}, p = {pv:.5f} | adjacent pairs in one of 11 clusters: {sh} of {len(adj)} vs {ns.mean():.1f} ± {ns.std():.1f} at random'
    )
    return lab


labs = {
    nm: perm_test(S, nm) for nm, S in [('A item vectors   ', SA), ('B history moves  ', SB), ('C same-feed pairs', SC)]
}


def blocks(S, K=11):
    W = S - S[np.triu_indices(k, 1)].mean()
    pre = np.zeros((k + 1, k + 1))
    for i in range(k):
        acc = 0.0
        for j in range(i + 1, k + 1):
            acc += W[i : j - 1, j - 1].sum() if j - 1 > i else 0.0
            pre[i, j] = acc
    best = np.full((K + 1, k + 1), -1e18)
    arg = np.zeros((K + 1, k + 1), int)
    best[0, 0] = 0
    for q in range(1, K + 1):
        for j in range(q, k + 1):
            cand = best[q - 1, q - 1 : j] + pre[q - 1 : j, j]
            arg[q, j] = q - 1 + int(cand.argmax())
            best[q, j] = cand.max()
    cuts = []
    j = k
    for q in range(K, 0, -1):
        i = arg[q, j]
        cuts.append((int(used[i]), int(used[j - 1])))
        j = i
    return cuts[::-1]


for nm, S in [
    ('A item vectors', SA),
    ('B history moves', SB),
    ('C same-feed pairs', SC),
    (
        'A+B+C (z-scored sum)',
        sum((S - S[np.triu_indices(k, 1)].mean()) / S[np.triu_indices(k, 1)].std() for S in (SA, SB, SC)),
    ),
]:
    print(f'best 11 contiguous blocks by {nm}: ' + ' | '.join(f'{a}-{b}' if a != b else f'{a}' for a, b in blocks(S)))

he = (
    h.select(
        pl.col('history__category_id').alias('c'),
        pl.col('history__event_type').alias('t'),
        pl.col('history__event_source').alias('s'),
    )
    .explode('c', 't', 's')
    .drop_nulls()
)
dl = he.group_by('c').agg(pl.len().alias('n'), pl.col('t').is_in([5, 6, 8]).mean().alias('deliv')).sort('c')
print(
    'codes with (almost) no delivery-type events (types 5, 6, 8; share < 0.0002):',
    [int(c) for c, s_, n_ in zip(dl['c'], dl['deliv'], dl['n']) if s_ < 0.0002 and c > 0 and n_ > 1000],
)
s7 = he.filter(pl.col('s') == 7).group_by('c').len().sort('len', descending=True)
tot = s7['len'].sum()
print('source 7: top categories by share:', [(int(c), round(l / tot, 3)) for c, l in zip(s7['c'][:6], s7['len'][:6])])
