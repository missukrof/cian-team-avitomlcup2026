import glob, sys, time
from multiprocessing import Pool
import numpy as np, polars as pl

D, RP = sys.argv[1], sys.argv[2]
t0 = time.time()
PUB_TS = 1790497920
H30 = 1800
D4 = 4 * 86400


def day(ts):
    return (ts + 10800) // 86400


def read(args):
    path, part, days = args
    cols = ['feed_id', 'timestamp', 'user_id', 'item_id', 'f5'] + (['target'] if part != 'test' else [])
    d = pl.read_parquet(path, columns=cols)
    if days is not None:
        d = d.filter(((pl.col('timestamp').cast(pl.Int64) + 10800) // 86400).is_in(days))
    lst = [c for c in ('item_id', 'f5', 'target') if c in d.columns]
    e = d.explode(lst)
    return {c: e[c].to_numpy() for c in e.columns}


def load(part, days=None):
    fs = sorted(glob.glob(f'{D}/{part}/impressions/*.parquet'))
    with Pool(12) as p:
        parts = p.map(read, [(f, part, days) for f in fs], chunksize=4)
    out = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    out = {
        'feed': out['feed_id'].astype(np.int64),
        'ts': out['timestamp'].astype(np.int64),
        'user': out['user_id'].astype(np.int64),
        'item': out['item_id'].astype(np.int64),
        'f5': out['f5'].astype(np.float32),
        'y': out['target'].astype(np.int8) if 'target' in out else None,
    }
    print(f'loaded {part} {days}: {len(out["feed"]):,} rows [{time.time() - t0:.0f}s]', flush=True)
    return out


def hsh(feed):
    return (feed * 2654435761 % 4294967296) % 100000


def feats(q, pool_mask, src, end_ts):
    pi, pt, pf, pu = src['item'][pool_mask], src['ts'][pool_mask], src['f5'][pool_mask], src['user'][pool_mask]
    key = pi * (1 << 32) + pt
    o = np.argsort(key, kind='stable')
    key, pt, pf, pu = key[o], pt[o], pf[o], pu[o]
    qk = q['item'] * (1 << 32)
    lo = np.searchsorted(key, qk + q['ts'] + H30, 'left')
    hi = np.searchsorted(key, qk + np.minimum(q['ts'] + D4, end_ts), 'right')

    lo_c = np.minimum(lo, len(key) - 1)
    same = (lo < hi) & (pu[lo_c] == q['user']) & (q['user'] > 0)
    lo = lo + same
    n = np.maximum(hi - lo, 0)
    cov = n > 0
    lo_c = np.minimum(lo, len(key) - 1)
    gap = np.where(cov, pt[lo_c] - q['ts'], -1)
    d5 = np.where(cov, pf[lo_c] - q['f5'], 0.0)
    return cov, n, gap, d5, end_ts - q['ts']


BUCK = [0, 6, 12, 24, 48, 60, 72, 96]


def table(name, cov, n, gap, d5, tte, sel=None):
    if sel is None:
        sel = np.ones(len(cov), bool)
    b = np.digitize(tte / 3600, BUCK) - 1
    row = {}
    for i in range(len(BUCK) - 1):
        m = sel & (b == i)
        if m.sum() < 20000:
            row[i] = None
            continue
        c = m & cov
        row[i] = (
            cov[m].mean(),
            n[c].mean() if c.any() else 0,
            (gap[c] < 21600).mean() if c.any() else 0,
            (d5[c] > 0).mean() if c.any() else 0,
        )
    return name, row


def show(rows, ref):
    hdr = ' | '.join(f'{BUCK[i]:>2}-{BUCK[i + 1]:<2}h' for i in range(len(BUCK) - 1))
    print(f'{"variant":28s} metric      | {hdr}')
    for name, row in rows:
        for j, met in enumerate(('coverage', 'n | cov', 'gap<6h', 'f5 grew')):
            print(
                f'{name if j == 0 else "":28s} {met:11s} | '
                + ' | '.join('  --  ' if row[i] is None else f'{row[i][j]:6.3f}' for i in range(len(BUCK) - 1)),
                flush=True,
            )
    print('coverage ratio to test (same tte bucket); score = sum |ratio - 1| over buckets present in both')
    for name, row in rows:
        r = [row[i][0] / ref[i][0] for i in range(len(BUCK) - 1) if row[i] is not None and ref[i] is not None]
        print(
            f'  {name:28s} ' + ' '.join(f'{x:5.2f}' for x in r) + f'   score {sum(abs(x - 1) for x in r):.2f}',
            flush=True,
        )


def strength(name, cov, gap, d5, y, sel):
    out = []
    for a, b in ((1800, 21600), (21600, 86400), (86400, D4)):
        m = sel & cov & (gap >= a) & (gap < b)
        up = m & (d5 > 0)
        dn = m & (d5 <= 0)
        if up.sum() < 2000 or dn.sum() < 2000:
            out.append('   n/a          ')
            continue
        cu, cd = y[up].mean(), y[dn].mean()
        se = np.sqrt((1 - cu) / (cu * up.sum()) + (1 - cd) / (cd * dn.sum()))
        out.append(f'{np.log(cu / cd):+.3f}±{se:.3f} ({cu:.4f}/{cd:.4f}; grew {up.sum() / m.sum():.2f})')
    print(f'  {name:34s} 30m-6h {out[0]} | 6-24h {out[1]} | 1-4d {out[2]}', flush=True)


te = load('test')
end = te['ts'].max()
allm = np.ones(len(te['ts']), bool)
T = feats(te, allm, te, end)
pub = te['ts'] <= PUB_TS
ref = table('test all', *T)[1]
rows = [('test all', ref), table('test Public', *T, sel=pub), table('test Private', *T, sel=~pub)]
print(
    f'test coverage: all {T[0].mean():.4f}, Public {T[0][pub].mean():.4f}, Private {T[0][~pub].mean():.4f}', flush=True
)
va = load('val')
V = {}
for dd in np.unique(day(va['ts'])):
    m = day(va['ts']) == dd
    if m.sum() < 100000:
        continue
    sub = {k: (v[m] if v is not None else None) for k, v in va.items()}
    e = sub['ts'].max()
    V[dd] = (sub, feats(sub, np.ones(m.sum(), bool), sub, e))
    rows.append(table(f'val day {dd} (own day only)', *V[dd][1]))


rp = np.load(RP)
order = np.argsort(rp['feed_id'])
rfeed, rprob = rp['feed_id'][order], rp['p'][order]


def is_rand(feed):
    return rprob[np.searchsorted(rfeed, feed)] > 0.5


isl = {'B3': [20713, 20714, 20715], 'B4': [20702, 20703, 20704, 20705]}
S = {}
for nm, days in isl.items():
    tr = load('train', days)
    e = tr['ts'].max()
    h = hsh(tr['feed'])
    rnd = is_rand(tr['feed'])
    nfeeds = len(np.unique(tr['feed']))
    print(
        f'{nm}: feeds {nfeeds:,}, random-order feeds {len(np.unique(tr["feed"][rnd])):,} ({rnd.mean():.3f} of rows)',
        flush=True,
    )
    qm = (hsh(tr['feed'] + 7) < 20000) | rnd
    q = {k: (v[qm] if v is not None else None) for k, v in tr.items()}
    qr = rnd[qm]
    pools = {'A36': h < 2800, 'A70': h < 1400, 'R100': rnd, 'R50': rnd & (h < 50000), 'R27': rnd & (h < 27000)}
    for pn, pm in pools.items():
        F = feats(q, pm, tr, e)
        S[(nm, pn)] = (F, q['y'], qr)
        rows.append(table(f'{nm} pool {pn}, regular queries', *F, sel=~qr))
        rows.append(table(f'{nm} pool {pn}, random queries', *F, sel=qr))
    del tr
print('\n=== (1) coverage / density at matched time-to-end ===', flush=True)
show(rows, ref)

print(
    '\n=== (2) strength of the click trace: log CTR(f5 grew at the first later appearance) - log CTR(did not) ===',
    flush=True,
)
for dd, (sub, F) in V.items():
    strength(f'val day {dd}', F[0], F[2], F[3], sub['y'], np.ones(len(F[0]), bool))
for (nm, pn), (F, y, qr) in S.items():
    strength(f'{nm} {pn} regular queries', F[0], F[2], F[3], y, ~qr)
    strength(f'{nm} {pn} random queries', F[0], F[2], F[3], y, qr)

print(
    '\n=== (3) row-level domain classifier: train variant vs test (tte-stratified, 0-72 h), columns covered / n / log gap / d5 ===',
    flush=True,
)
import lightgbm as lgb


def sample(F, sel, rng, per=40000):
    cov, n, gap, d5, tte = F
    b = np.digitize(tte / 3600, BUCK[:7]) - 1
    idx = []
    for i in range(6):
        w = np.flatnonzero(sel & (b == i))
        if len(w):
            idx.append(rng.choice(w, min(per, len(w)), replace=False))
    idx = np.concatenate(idx)
    X = np.c_[cov[idx], np.minimum(n[idx], 50), np.where(cov[idx], np.log1p(np.maximum(gap[idx], 0)), -1), d5[idx]]
    return X, b[idx]


rng = np.random.default_rng(0)
Xt, bt = sample(T, np.ones(len(T[0]), bool), rng)
for (nm, pn), (F, y, qr) in S.items():
    for qn, sel in (('regular', ~qr), ('random', qr)):
        Xs, bs = sample(F, sel, rng)
        keep_t = np.isin(bt, np.unique(bs))
        keep_s = np.isin(bs, np.unique(bt))
        X = np.r_[Xt[keep_t], Xs[keep_s]]
        lab = np.r_[np.zeros(keep_t.sum()), np.ones(keep_s.sum())]
        p = rng.permutation(len(lab))
        k = len(lab) // 2
        m = lgb.LGBMClassifier(n_estimators=80, num_leaves=15, learning_rate=0.1, verbose=-1, n_jobs=8).fit(
            X[p[:k]], lab[p[:k]]
        )
        s = m.predict_proba(X[p[k:]])[:, 1]
        yy = lab[p[k:]]
        r = np.argsort(np.argsort(s))
        auc = (r[yy == 1].mean() - (yy.sum() - 1) / 2) / (len(yy) - yy.sum())
        print(f'  {nm} pool {pn:5s} {qn:8s} queries: AUC vs test {auc:.3f}', flush=True)
print(f'done [{time.time() - t0:.0f}s]', flush=True)
