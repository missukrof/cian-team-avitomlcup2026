import os
import glob, os, numpy as np, polars as pl

D = 'data'
H = os.environ.get('MAIN_DATA_ROOT', '.') + '/'
SUF = ('val', 'val_k4', 'val_k7')
T = lambda p: tuple(p.format(s) for s in SUF)
O = lambda p: (p,) * 3
LIB = {
    'E4 (single nets)': {
        'g1': T('h100_2026-11-21/g1/e4_stats_calibrated_g1p5_s50_{}.parquet'),
        'g1c': T('h100_2026-11-21/g1/e4_stats_calibrated_g1p5c_s50_{}.parquet'),
        'g1b': T('l4_g1mw_2026-11-22/stats_calibrated_g1p5_s54/e4_stats_calibrated_g1p5_s54_{}.parquet'),
        'mw': T('a100_day_2026-11-21/mw/e4_stats_calibrated_mw_s33_{}.parquet'),
        'age': T('a100_day_2026-11-21/age/e4_stats_calibrated_age_s24_{}.parquet'),
        'ageb': T('a100_day_2026-11-21/age/e4_stats_calibrated_age_b_s25_{}.parquet'),
        'e4': tuple(f'a100_goal_2026-11-19/a100_rest/pop6_age/e4_s17_val_k{k}.parquet' for k in (0, 4, 7)),
        'cal64': T('in0_results/x/e4_stats_calibrated_s64_{}.parquet'),
        'intent': T('in0_results/x/e4_e7_intent_s64_{}.parquet'),
        's9': T('s9_results_2026-11-21/x/e4_s9_s60_{}.parquet'),
        's9b': T('s9_results_s61/x/e4_s9_s61_{}.parquet'),
        'dro': T('m3_results_2026-11-22/x/e4_e7_dro_s52_{}.parquet'),
        'aag': T('aa0_results_2026-11-24/x/e4_aa_g1_s97_{}.parquet'),
        'aagc': T('aa0_results_2026-11-24/x/e4_aa_g1c_s97_{}.parquet'),
        'ahg': T('ah0_results_2026-11-24/x/e4_ah_g1_s97_{}.parquet'),
        'boost': T('boost_results/x/e4_boost_cal_s66_{}.parquet'),
    },
    'FUSED (two circuits merged)': {
        'e5_gate': T('a100_e5_2026-11-21/x/e5_e5_gate_s26_{}.parquet'),
        'e5_fixed': T('a100_e5_2026-11-21/x/e5_e5_fixed_s26_{}.parquet'),
        'e7v2': T('h100_2026-11-21/e7v2/e5_e7v2_s28_{}.parquet'),
        'e7v3': T('h100_2026-11-21/e7v3/e5_e7v3_s29_{}.parquet'),
        'e8': T('e8_results_2026-11-24/x/e5_e8_s80_{}.parquet'),
        'e9': T('e9_results_2026-11-24/x/e5_e9_s29_{}.parquet'),
        's10': T('s10_results_2026-11-24/x/e5_s10_s70_{}.parquet'),
        'sf': T('sf_results/x/e5_sf398_s91_{}.parquet'),
        'e11': T('e11_results/x/e5_e11_s82_{}.parquet'),
        'e10': T('e10_results/x/e5_e10_s80_{}.parquet'),
    },
    'COLLAB (circuit with statistics)': {
        'e5c_gate': T('a100_e5_2026-11-21/x/e5c_e5_gate_s26_{}.parquet'),
        'e7v2c': T('h100_2026-11-21/e7v2/e5c_e7v2_s28_{}.parquet'),
        'e7v3c': T('h100_2026-11-21/e7v3/e5c_e7v3_s29_{}.parquet'),
        'e8c': T('e8_results_2026-11-24/x/e5c_e8_s80_{}.parquet'),
        'e9c': T('e9_results_2026-11-24/x/e5c_e9_s29_{}.parquet'),
        's10c': T('s10_results_2026-11-24/x/e5c_s10_s70_{}.parquet'),
        'sfc': T('sf_results/x/e5c_sf398_s91_{}.parquet'),
        'e11c': T('e11_results/x/e5c_e11_s82_{}.parquet'),
        'e10c': T('e10_results/x/e5c_e10_s80_{}.parquet'),
    },
    'FREE (circuit without statistics)': {
        'jxp5': O('h100_2026-11-21/jxp5/jx_joint_free_p5_s42_val.parquet'),
        'jx0': O('a100_goal_2026-11-19/artifacts/jx_joint_free_s17_val.parquet'),
        'sfr': 'SFR',
        'e5j_gate': T('a100_e5_2026-11-21/x/e5j_e5_gate_s26_{}.parquet'),
        'e7v2j': T('h100_2026-11-21/e7v2/e5j_e7v2_s28_{}.parquet'),
        'e7v3j': T('h100_2026-11-21/e7v3/e5j_e7v3_s29_{}.parquet'),
        'e8j': T('e8_results_2026-11-24/x/e5j_e8_s80_{}.parquet'),
        'e9j': T('e9_results_2026-11-24/x/e5j_e9_s29_{}.parquet'),
        's10j': T('s10_results_2026-11-24/x/e5j_s10_s70_{}.parquet'),
        'sfj': T('sf_results/x/e5j_sf398_s91_{}.parquet'),
        'e11j': T('e11_results/x/e5j_e11_s82_{}.parquet'),
        'e10j': T('e10_results/x/e5j_e10_s80_{}.parquet'),
    },
    'outside the library': {
        'p5_s40': T('l4_s397_2026-11-20/e4_stats_calibrated_p5_s40_{}.parquet'),
        'e5c_fixed': T('a100_e5_2026-11-21/x/e5c_e5_fixed_s26_{}.parquet'),
        'e5j_fixed': T('a100_e5_2026-11-21/x/e5j_e5_fixed_s26_{}.parquet'),
        'wb_s_s71': T('wb_results/x/e4_wb_s_s71_{}.parquet'),
        'sc_long_s74': T('wb_results/x/e4_sc_long_s74_{}.parquet'),
        'wb_c_s73': O('wb_results/x/jx_wb_c_s73_val.parquet'),
        'sprA': T('spring_results/x/sprA_{}.parquet'),
        'sprC': T('spring_results/x/sprC_{}.parquet'),
    },
}
IN96 = {'e7v3', 'e7v3j', 's9', 'dro', 'e9j'}
v = pl.concat(
    [
        pl.read_parquet(f, columns=['feed_id', 'user_id', 'timestamp', 'item_id', 'target'])
        for f in sorted(glob.glob(D + '/val/impressions/*.parquet'))
    ]
).sort('feed_id')
f = (
    v.select('feed_id', 'user_id', 'timestamp', pl.col('item_id').list.len().alias('M'))
    .sort('timestamp', 'feed_id')
    .with_columns(
        ((pl.col('user_id') == 0) | (pl.col('feed_id') == pl.col('feed_id').last().over('user_id'))).alias('keep')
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
cnt = np.bincount(code, minlength=n)
start = np.r_[0, np.cumsum(cnt)[:-1]]
npos = np.bincount(code, t, minlength=n).astype(int)
cs = np.r_[0, np.cumsum(1 / np.log2(np.arange(400) + 2))]
uid = f['user_id'].to_numpy().astype(np.int64)
ukey = np.where(uid == 0, -fid.astype(np.int64), uid)
has = npos > 0
short = keep & (Mf <= 60)
mid = keep & (Mf > 60) & (Mf <= 120)
long_ = keep & (Mf > 120)
tie = np.random.default_rng(0).random(len(code))


def order(x):
    o = np.lexsort((tie, -x, code))
    r = np.empty(len(code), np.int64)
    r[o] = np.arange(len(code)) - start[code[o]]
    return r


def ndcg_r(r):
    return np.bincount(code, t / np.log2(r + 2), minlength=n) / cs[npos]


def ndcg(x):
    return ndcg_r(order(x))


def zf(x):
    mu = np.bincount(code, x, minlength=n) / cnt
    sd = np.sqrt(np.maximum(np.bincount(code, (x - mu[code]) ** 2, minlength=n) / cnt, 0))
    return (x - mu[code]) / np.where(sd[code] > 0, sd[code], 1)


def col(path, allow_missing=False):
    d = pl.read_parquet(path)
    sc = [c for c in d.columns if c not in ('feed_id', 'item_id', 'target')][0]
    b = d.select(pl.col('feed_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32), pl.col(sc).alias('x'))
    j = (
        e.select(pl.col('feed_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32))
        .with_row_index('_r')
        .join(b, on=['feed_id', 'item_id'], how='left')
        .sort('_r')
    )
    if not allow_missing:
        assert j['x'].null_count() == 0, path
    return j['x'].to_numpy().astype(float)


def sfr():
    R = H + 'a100_export_2026-11-18/sfr_context_2026-11-18/runs/'
    z = 0
    for k in ('nearest', 'plain', 'random'):
        x = col(R + f'{k}_val.parquet', True)
        ok = np.isfinite(x)
        x = np.where(ok, x, 0.0)
        z = z + np.where(ok, zf(x), 0.0)
    return np.where(Mf[code] <= 40, z / 3, 0.0)


def corr(ra, rb):
    a = ra - (cnt[code] - 1) / 2
    b = rb - (cnt[code] - 1) / 2
    num = np.bincount(code, a * b, minlength=n)
    den = np.sqrt(np.bincount(code, a * a, minlength=n) * np.bincount(code, b * b, minlength=n))
    ok = keep & (cnt >= 5) & (den > 0)
    return float((num[ok] / den[ok]).mean())


lay = np.maximum(col('deliveries/f5t2/f5t2_val.parquet'), 0)
halves = []
for s_ in range(3):
    uu = np.unique(ukey)
    side = dict(zip(uu, np.random.default_rng(100 + s_).random(len(uu)) < 0.5))
    halves.append(np.array([side[u] for u in ukey]))
G = (0.03, 0.05, 0.1, 0.15, 0.2, 0.3)
RG = ('fresh', 'pub', 'priv')
ZB, RB, Z0, N0 = {}, {}, {}, {}
for rg, suf in zip(RG, SUF):
    ZB[rg] = zf(col(f'interface/base96_{suf}.parquet'))
    RB[rg] = order(ZB[rg])
    Z0[rg] = ZB[rg] + 0.3 * lay
    N0[rg] = ndcg(Z0[rg])


def line(nm, xs, tag=''):
    nd, out = [], []
    r1 = None
    for rg, x in zip(RG, xs):
        z = zf(x)
        r = order(z)
        q = ndcg_r(r)
        nd.append(q[keep].mean())
        if rg == 'pub':
            r1 = r
            qp = q
            top5 = np.bincount(code, t * (r < 5), minlength=n) > 0
        if rg in ('pub', 'priv'):
            g = {w: ndcg(Z0[rg] + w * z) - N0[rg] for w in G}
            reads = []
            for h in halves:
                for sd_ in (h, ~h):
                    w = max(G, key=lambda w_: g[w_][keep & sd_].mean())
                    reads.append(g[w][keep & ~sd_].mean())
            out.append(f'{np.mean(reads):+.5f} ({sum(q_ > 0 for q_ in reads)}/6)')
    print(
        f'{nm:12s}{tag:5s} | {nd[0]:.5f} {nd[1]:.5f} {nd[2]:.5f} | short {qp[short].mean():.4f} mid {qp[mid].mean():.4f} long {qp[long_].mean():.4f} | top5 {top5[keep & has].mean():.3f} | corr {corr(r1, RB["pub"]):.3f} | +alt05 pub {out[0]} priv {out[1]}',
        flush=True,
    )


print(
    f'scored feeds {int(keep.sum())}; short (M<=60) {int(short.sum())}, mid {int(mid.sum())}, long (M>120) {int(long_.sum())}'
)
print(
    'model            |  fresh   pub     priv   | NDCG by feed length (pub regime)     | click in top 5 | rank corr with #96 | honest gain as an extra member over alt05'
)
line('base #96', [ZB[r] for r in RG])
line('alt05 recipe', [Z0[r] for r in RG])
for fam, mem in LIB.items():
    print(f'--- {fam}')
    for nm, files in mem.items():
        if files == 'SFR':
            x = sfr()
            line(nm, [x, x, x])
            continue
        if not all(os.path.exists(H + p) for p in files):
            print(f'{nm:12s}      | files not delivered yet')
            continue
        xs = [col(H + files[0])]
        xs += [xs[0] if files[i] == files[0] else col(H + files[i]) for i in (1, 2)]
        line(nm, xs, ' *96' if nm in IN96 else '')
