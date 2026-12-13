import glob, numpy as np, polars as pl
import os

H = os.environ.get('ALT_H', os.environ.get('MAIN_DATA_ROOT', '.') + '/')
SUF = {'fresh': 'val', 'pub': 'val_k4', 'priv': 'val_k7'}
RG = ('fresh', 'pub', 'priv')
v = pl.concat(
    [
        pl.read_parquet(f, columns=['feed_id', 'user_id', 'timestamp', 'item_id', 'target'])
        for f in sorted(glob.glob('data/val/impressions/*.parquet'))
    ]
).sort('feed_id')
f = (
    v.select('feed_id', 'user_id', 'timestamp', pl.col('item_id').list.len().alias('M'))
    .sort('timestamp', 'feed_id')
    .with_columns(
        ((pl.col('user_id') == 0) | (pl.col('feed_id') == pl.col('feed_id').last().over('user_id'))).alias('keep'),
        ((pl.col('timestamp').cast(pl.Int64) + 10800) // 86400).alias('day'),
    )
    .sort('feed_id')
)
e = v.select('feed_id', 'item_id', 'target').explode('item_id', 'target')
fid = f['feed_id'].to_numpy()
code = np.searchsorted(fid, e['feed_id'].to_numpy())
n = len(fid)
t = e['target'].to_numpy().astype(float)
keep = f['keep'].to_numpy()
Mf = f['M'].to_numpy()
dayA = f['day'].to_numpy() == f['day'].min()
cnt = np.bincount(code, minlength=n)
start = np.r_[0, np.cumsum(cnt)[:-1]]
npos = np.bincount(code, t, minlength=n).astype(int)
cs = np.r_[0, np.cumsum(1 / np.log2(np.arange(400) + 2))]
tie = np.random.default_rng(0).random(len(code))
uid = f['user_id'].to_numpy().astype(np.int64)
ukey = np.where(uid == 0, -fid.astype(np.int64), uid)
K = e.select(pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64)).with_row_index('_r')


PER = H + 'cpu_pod_2026-11-14_rescue/ba4/tree/avito-ranker/artifacts/period/period_feats_{}.parquet'


def _cs(split):
    return (
        pl.read_parquet(PER.format(split), columns=['feed_id', 'cold_train'])
        .group_by('feed_id')
        .agg(pl.col('cold_train').cast(pl.Float64).mean().alias('cs'))
        .with_columns(pl.col('feed_id').cast(pl.Int64))
    )


te = pl.concat(
    [
        pl.read_parquet(x, columns=['feed_id', 'user_id', 'timestamp'])
        for x in sorted(glob.glob('data/test/impressions/*.parquet'))
    ]
)
last = te.filter(pl.col('user_id') != 0).sort('timestamp').group_by('user_id').last()['feed_id']
te = (
    te.filter((pl.col('user_id') == 0) | pl.col('feed_id').is_in(last))
    .select(pl.col('feed_id').cast(pl.Int64), 'timestamp')
    .join(_cs('test'), on='feed_id')
)
vcs = pl.DataFrame({'feed_id': fid.astype(np.int64)}).join(_cs('val'), on='feed_id', how='left')['cs'].to_numpy()
EDGES = np.quantile(vcs[keep], np.linspace(0, 1, 11)[1:-1])
vb = np.digitize(vcs, EDGES)
pv = np.bincount(vb[keep], minlength=10) / keep.sum()


def comp_w(sel):
    pt = np.bincount(np.digitize(te.filter(sel)['cs'].to_numpy(), EDGES), minlength=10) / te.filter(sel).height
    return np.where(keep, (pt / pv)[vb], 0.0)


W = {
    'fresh': keep.astype(float),
    'pub': comp_w(pl.col('timestamp') <= 1790497920),
    'priv': comp_w(pl.col('timestamp') > 1790497920),
}
halves = []
for s_ in range(3):
    uu = np.unique(ukey)
    side = dict(zip(uu, np.random.default_rng(100 + s_).random(len(uu)) < 0.5))
    halves.append(np.array([side[u] for u in ukey]))


def ndcg(x):
    o = np.lexsort((tie, -x, code))
    r = np.arange(len(code)) - start[code[o]]
    return np.bincount(code[o], t[o] / np.log2(r + 2), minlength=n) / cs[npos]


def zf(x):
    mu = np.bincount(code, x, minlength=n) / cnt
    sd = np.sqrt(np.maximum(np.bincount(code, (x - mu[code]) ** 2, minlength=n) / cnt, 0))
    return (x - mu[code]) / np.where(sd[code] > 0, sd[code], 1)


def col(path):
    b = pl.read_parquet(path).select(
        pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), pl.col('score').cast(pl.Float64).alias('x')
    )
    j = K.join(b, on=['feed_id', 'item_id'], how='left').sort('_r')
    assert j['x'].null_count() == 0, path
    return j['x'].to_numpy()


def wm(x, rg, m=None):
    w = W[rg] if m is None else W[rg] * m
    return float((x * w).sum() / w.sum())


def wse(d, rg):
    w = W[rg]
    m = keep
    ww = w[m] / w[m].sum()
    mu = (d[m] * ww).sum()
    return float(np.sqrt(((d[m] - mu) ** 2 * ww**2).sum()))


LAY = np.maximum(col('deliveries/f5t2/f5t2_val.parquet'), 0)
B = {rg: zf(col(f'interface/base96_{SUF[rg]}.parquet')) for rg in RG}
A = {rg: B[rg] + 0.3 * LAY for rg in RG}
NA = {rg: ndcg(A[rg]) for rg in RG}


def member(path_fmt):
    out = {}
    for rg in RG:
        p = path_fmt.format(SUF[rg]) if '{}' in path_fmt else path_fmt
        out[rg] = zf(col(p))
    return out


def gains(scores):
    """scores: {regime: final score of a variant}; per-feed NDCG difference to alt05 in each regime"""
    return {rg: ndcg(scores[rg]) - NA[rg] for rg in RG}


def summary(d):
    """d: per-feed differences {regime: array}; weighted mean, SE, days, halves > 0"""
    out = {}
    for rg in RG:
        x = d[rg]
        out[rg] = (
            wm(x, rg),
            wse(x, rg),
            wm(x, rg, dayA),
            wm(x, rg, ~dayA),
            sum(wm(x, rg, h) > 0 for hh in halves for h in (hh, ~hh)),
        )
    return out


def honest(variants):
    names = list(variants)
    reads = {rg: [] for rg in RG}
    picks = []
    for hh in halves:
        for sd in (hh, ~hh):
            k = max(names, key=lambda nm: min(wm(variants[nm]['pub'], 'pub', sd), wm(variants[nm]['priv'], 'priv', sd)))
            picks.append(k)
            for rg in RG:
                reads[rg].append(wm(variants[k][rg], rg, ~sd))
    return {rg: (float(np.mean(reads[rg])), sum(r > 0 for r in reads[rg])) for rg in RG}, picks


def fmt(s):
    return ' | '.join(
        f'{rg} {s[rg][0]:+.5f}±{s[rg][1]:.5f} (A {s[rg][2]:+.5f} / B {s[rg][3]:+.5f}; {s[rg][4]}/6)' for rg in RG
    )
