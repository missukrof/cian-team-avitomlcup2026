import numpy as np, polars as pl, random, glob
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
files = sorted(glob.glob(str(ROOT / 'data/val/impressions/*.parquet')))
v = pl.concat(
    [
        pl.read_parquet(f, columns=['feed_id', 'user_id', 'timestamp', 'item_id', 'target']).with_columns(
            pl.lit(i).alias('file')
        )
        for i, f in enumerate(files)
    ]
)
M = v['item_id'].list.len().to_numpy()
T = [np.array(x) for x in v['target'].to_list()]
n = len(M)

rng = np.random.default_rng(0)


def chi(perm=False):
    tot = 0.0
    dof = 0
    for m in np.unique(M):
        ix = np.flatnonzero(M == m)
        if len(ix) < 20:
            continue
        c = np.zeros(m)
        for i in ix:
            c += rng.permutation(T[i]) if perm else T[i]
        ex = c.sum() / m
        tot += ((c - ex) ** 2 / ex).sum()
        dof += m - 1
    return tot, dof


obs, dof = chi()
null = np.array([chi(True)[0] for _ in range(20)])
print(
    f'(a) per-length chi2 of clicks by array index: observed {obs:.0f} (dof {dof}); shuffled null {null.mean():.0f} +- {null.std():.0f} -> z = {(obs - null.mean()) / null.std():+.2f}'
)
last = np.mean([T[i][-1] for i in range(n)])
first = np.mean([T[i][0] for i in range(n)])
exp = np.mean([T[i].mean() for i in range(n)])
print(f'    click rate at array index 0: {first:.4f}, at the last index: {last:.4f}, expected (mean share) {exp:.4f}')

e = (
    v.select('feed_id', 'item_id')
    .with_columns(pl.int_ranges(0, pl.col('item_id').list.len()).alias('ai'))
    .explode(['item_id', 'ai'])
)
multi = e.group_by('item_id').len().filter(pl.col('len') >= 2).select('item_id')
s = e.join(multi, on='item_id')
pr = (
    s.join(s, on='feed_id', suffix='_b')
    .filter(pl.col('item_id') < pl.col('item_id_b'))
    .with_columns((pl.col('ai') < pl.col('ai_b')).alias('lt'))
)
k = pr.group_by('item_id', 'item_id_b').agg(pl.len().alias('n'), pl.col('lt').sum().alias('s')).filter(pl.col('n') == 2)
print(
    f'(b) item pairs seen in exactly two feeds: {k.height}; same relative array order in both: {((k["s"] == 0) | (k["s"] == 2)).mean():.4f} (0.5 = independent shuffles)'
)


def score(slot_of_index):
    a = np.mean([T[i][np.argmax(slot_of_index[i])] for i in range(n)])
    b = np.mean([T[i][np.argsort(slot_of_index[i])[-3:]].sum() > 0 for i in range(n) if M[i] >= 6])
    return a, b


base3 = np.mean([1 - np.prod(1 - T[i].mean() * np.ones(3)) for i in range(n) if M[i] >= 6])
print(
    f'(c) reference under no leak: P(positive in a given slot) = {exp:.4f}; P(positive among 3 given slots) ~ {base3:.4f}; a true display order would give >= 0.17 for the last slot'
)
fid, uid, ts = v['feed_id'].to_numpy(), v['user_id'].to_numpy(), v['timestamp'].to_numpy()


def variants(perm):
    return {'shuffled = orig[perm]': perm, 'shuffled[perm] = orig': np.argsort(perm)}


res = {}
for nm, seeds in [('feed_id', fid), ('user_id', uid), ('timestamp', ts), ('M', M)]:
    for gen in ['RandomState', 'default_rng', 'py_random']:
        slots = {'shuffled = orig[perm]': [], 'shuffled[perm] = orig': []}
        for i in range(n):
            sd = int(seeds[i]) & 0xFFFFFFFF
            if gen == 'RandomState':
                p = np.random.RandomState(sd).permutation(M[i])
            elif gen == 'default_rng':
                p = np.random.default_rng(sd).permutation(M[i])
            else:
                p = list(range(M[i]))
                random.Random(sd).shuffle(p)
                p = np.array(p)
            for kk, vv in variants(p).items():
                slots[kk].append(vv)
        for kk, sl in slots.items():
            res[f'seed={nm} {gen} {kk}'] = score(sl)
for order_nm, order in [
    ('file order', np.arange(n)),
    ('sorted by feed_id', np.argsort(fid, kind='stable')),
    ('sorted by timestamp, feed_id', np.lexsort((fid, ts))),
]:
    for seed in [0, 1, 42, 123, 2024, 2025, 2026]:
        for gen in ['RandomState', 'default_rng']:
            g = np.random.RandomState(seed) if gen == 'RandomState' else np.random.default_rng(seed)
            sl = {'shuffled = orig[perm]': [None] * n, 'shuffled[perm] = orig': [None] * n}
            for i in order:
                p = g.permutation(M[i])
                for kk, vv in variants(p).items():
                    sl[kk][i] = vv
            for kk, s_ in sl.items():
                res[f'sequential {order_nm} seed={seed} {gen} {kk}'] = score(s_)
top = sorted(res.items(), key=lambda kv: -kv[1][0])[:5]
print(f'    hypotheses tested: {len(res)}; best by last-slot click rate:')
for kk, (a, b) in top:
    print(f'      {a:.4f} (last 3 slots {b:.4f})  {kk}')
allv = np.array([a for a, _ in res.values()])
print(f'    all hypotheses: last-slot rate mean {allv.mean():.4f}, max {allv.max():.4f}, sd {allv.std():.4f}')
