import sys, os

sys.path.insert(0, 're')
from stackjudge import *

X = {
    'e10': H + 'e10_results/x/e5_e10_s80_{}.parquet',
    'e10j': H + 'e10_results/x/e5j_e10_s80_{}.parquet',
    'e10c': H + 'e10_results/x/e5c_e10_s80_{}.parquet',
    'e11': H + 'e11_results/x/e5_e11_s82_{}.parquet',
    'e11j': H + 'e11_results/x/e5j_e11_s82_{}.parquet',
    'sf': H + 'sf_results/x/e5_sf398_s91_{}.parquet',
    'sfj': H + 'sf_results/x/e5j_sf398_s91_{}.parquet',
    'e9j': H + 'e9_results_2026-11-24/x/e5j_e9_s29_{}.parquet',
    'e8': H + 'e8_results_2026-11-24/x/e5_e8_s80_{}.parquet',
    'e7v3': H + 'h100_2026-11-21/e7v3/e5_e7v3_s29_{}.parquet',
}
nsd = sys.argv[1] if len(sys.argv) > 1 else 'e8ns/results'
for a in ('T1', 'T0'):
    if os.path.exists(f'{nsd}/e5_ns_{a}_val.parquet'):
        X[f'ns_{a}'] = f'{nsd}/e5_ns_{a}' + '_{}.parquet'
Z = {k: member(p) for k, p in X.items()}
print('members:', list(Z), flush=True)


def mz(*ks):
    return {rg: zf(sum(Z[k][rg] for k in ks) / len(ks)) for rg in RG}


D = {
    'N1-new': {k: Z[k] for k in ('e10', 'e10j', 'e10c', 'ns_T1', 'ns_T0') if k in Z},
    'BLK': {'j4': mz('e9j', 'e10j', 'e11j', 'sfj'), 'f4': mz('e8', 'e10', 'e11', 'sf')},
    'SWD': {},
}
D['BLK']['f4j4'] = {rg: zf(D['BLK']['j4'][rg] + D['BLK']['f4'][rg]) for rg in RG}
D['SWD']['j4-e9j'] = {rg: D['BLK']['j4'][rg] - Z['e9j'][rg] for rg in RG}
f5 = mz('e7v3', 'e8', 'e10', 'sf')
D['SWD']['f5-e7v3'] = {rg: f5[rg] - Z['e7v3'][rg] for rg in RG}
WG = (0.03, 0.05, 0.1, 0.15, 0.2, 0.3)
for cls, dirs in D.items():
    var = {}
    for nm, d in dirs.items():
        for w in WG:
            var[f'{nm}@{w}'] = gains({rg: A[rg] + w * d[rg] for rg in RG})
    hon, picks = honest(var)
    print(
        f'\n== {cls}: honest read '
        + ' | '.join(f'{rg} {hon[rg][0]:+.5f} ({hon[rg][1]}/6)' for rg in RG)
        + f'; picks {picks}',
        flush=True,
    )
    rows = sorted(var, key=lambda k: -min(wm(var[k]['pub'], 'pub'), wm(var[k]['priv'], 'priv')))
    for k in rows[:6]:
        s = summary(var[k])
        ok = (
            s['pub'][0] > 0
            and s['pub'][4] >= 5
            and s['pub'][2] > 0
            and s['pub'][3] > 0
            and s['priv'][0] > 0
            and s['priv'][4] >= 5
            and s['fresh'][0] >= -0.0003
        )
        print(f'   {"PASS " if ok else "     "}{k:16s} {fmt(s)}', flush=True)
