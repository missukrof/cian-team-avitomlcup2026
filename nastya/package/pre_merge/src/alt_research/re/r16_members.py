import os
import glob, sys, numpy as np, polars as pl

D = 'data'
H = os.environ.get('MAIN_DATA_ROOT', '.') + '/'
C = {
    's9_s61': 's9_results_s61/x/e4_s9_s61',
    's10_e5': 's10_results_2026-11-24/x/e5_s10_s70',
    's10_e5c': 's10_results_2026-11-24/x/e5c_s10_s70',
    's10_e5j': 's10_results_2026-11-24/x/e5j_s10_s70',
    'g1p5_s54': 'l4_g1mw_2026-11-22/stats_calibrated_g1p5_s54/e4_stats_calibrated_g1p5_s54',
    'in0_stats_s64': 'in0_results/x/e4_stats_calibrated_s64',
    'in0_intent_s64': 'in0_results/x/e4_e7_intent_s64',
    'e7v3_e5c': 'h100_2026-11-21/e7v3/e5c_e7v3_s29',
    'e7v2_e5': 'h100_2026-11-21/e7v2/e5_e7v2_s28',
    'e9_e5': 'e9_results_2026-11-24/x/e5_e9_s29',
    'e9_e5c': 'e9_results_2026-11-24/x/e5c_e9_s29',
    'e8_e5': 'e8_results_2026-11-24/x/e5_e8_s80',
    'e8_e5c': 'e8_results_2026-11-24/x/e5c_e8_s80',
    'e8_e5j': 'e8_results_2026-11-24/x/e5j_e8_s80',
    'ah_g1': 'ah0_results_2026-11-24/x/e4_ah_g1_s97',
    'aa_g1': 'aa0_results_2026-11-24/x/e4_aa_g1_s97',
    'aa_g1c': 'aa0_results_2026-11-24/x/e4_aa_g1c_s97',
}
v = pl.concat(
    [
        pl.read_parquet(f, columns=['feed_id', 'user_id', 'timestamp', 'item_id', 'target'])
        for f in sorted(glob.glob(D + '/val/impressions/*.parquet'))
    ]
).sort('feed_id')
f = (
    v.select('feed_id', 'user_id', 'timestamp')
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
dayA = f['day'].to_numpy() <= 20719
cnt = np.bincount(code, minlength=n)
start = np.r_[0, np.cumsum(cnt)[:-1]]
npos = np.bincount(code, t, minlength=n).astype(int)
cs = np.r_[0, np.cumsum(1 / np.log2(np.arange(400) + 2))]
uid = f['user_id'].to_numpy().astype(np.int64)
ukey = np.where(uid == 0, -fid.astype(np.int64), uid)


def ndcg(x):
    o = np.lexsort((np.random.default_rng(0).random(len(code)), -x, code))
    r = np.arange(len(code)) - start[code[o]]
    return np.bincount(code[o], t[o] / np.log2(r + 2), minlength=n) / cs[npos]


def zf(x):
    mu = np.bincount(code, x, minlength=n) / cnt
    sd = np.sqrt(np.maximum(np.bincount(code, (x - mu[code]) ** 2, minlength=n) / cnt, 0))
    return (x - mu[code]) / np.where(sd[code] > 0, sd[code], 1)


def col(path):
    d = pl.read_parquet(path)
    sc = [c for c in d.columns if c not in ('feed_id', 'item_id')][0]
    b = d.select(pl.col('feed_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32), pl.col(sc).alias('x'))
    j = e.select('feed_id', 'item_id').with_row_index('_r').join(b, on=['feed_id', 'item_id'], how='left').sort('_r')
    assert j['x'].null_count() == 0, path
    return j['x'].to_numpy().astype(float)


lay = np.maximum(col('deliveries/f5t2/f5t2_val.parquet'), 0)
halves = []
for s_ in range(3):
    uu = np.unique(ukey)
    side = dict(zip(uu, np.random.default_rng(100 + s_).random(len(uu)) < 0.5))
    halves.append(np.array([side[u] for u in ukey]))
G = (0.03, 0.05, 0.1, 0.15, 0.2, 0.3)
RG = [('fresh', 'val'), ('pub', 'val_k4'), ('priv', 'val_k7')]
Z0 = {}
N0 = {}
for rg, suf in RG:
    Z0[rg] = zf(col(f'interface/base96_{suf}.parquet')) + 0.3 * lay
    N0[rg] = ndcg(Z0[rg])
print('alt05 recipe on val:', {rg: round(float(N0[rg][keep].mean()), 5) for rg, _ in RG})
rows = []
for nm, pth in C.items():
    out = [nm]
    ok = True
    for rg, suf in RG:
        zm = zf(col(f'{H}{pth}_{suf}.parquet'))
        g = {w: ndcg(Z0[rg] + w * zm) - N0[rg] for w in G}
        reads = []
        for h in halves:
            for sd_ in (h, ~h):
                w = max(G, key=lambda w_: g[w_][keep & sd_].mean())
                reads.append(g[w][keep & ~sd_].mean())
        bw = max(G, key=lambda w_: g[w_][keep].mean())
        hm = float(np.mean(reads))
        k6 = sum(r_ > 0 for r_ in reads)
        if rg == 'fresh':
            out.append(f'alone {ndcg(zm)[keep].mean():.4f}')
        if rg in ('pub', 'priv'):
            ok = ok and (k6 >= 5 and hm >= 0.0002)
        out.append(
            f'{rg} {hm:+.5f} ({k6}/6) best w{bw}: {g[bw][keep].mean():+.5f} [A {g[bw][keep & dayA].mean():+.5f} / B {g[bw][keep & ~dayA].mean():+.5f}]'
        )
    print(('PASS ' if ok else '     ') + ' | '.join(out), flush=True)
