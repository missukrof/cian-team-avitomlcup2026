import sys

sys.path.insert(0, 're')
import stackjudge as sj
from stackjudge import *
import wrake_alt, fastndcg

KISH = wrake_alt.install(sj)
fn = fastndcg.use(sj)
j10 = member(H + 'e10_results/x/e5j_e10_s80_{}.parquet')
e11j = member(H + 'e11_results/x/e5j_e11_s82_{}.parquet')
LONG = (Mf[code] > 120).astype(float)
S10 = {rg: B[rg] + 0.3 * LAY + 0.05 * j10[rg] + 0.2 * LONG * e11j[rg] for rg in RG}
N10 = {rg: fn(S10[rg]) for rg in RG}
D = 'deliveries/{0}/{0}_{{}}.parquet'
NEW3 = [
    H + 'e8kd_results/x/e5_e8kd_s80_{}.parquet',
    H + 's10_results_2026-11-24/x/e5_s10_s70_{}.parquet',
    H + 'sf_results/x/e5_sf398_s91_{}.parquet',
]
REC = {
    'A_ln_to4': [D.format('ln_t123s1')],
    'B_ln_ft2': [D.format('ln_ft2')],
    'C_ln_to4+ft2': [D.format('ln_t123s1'), D.format('ln_ft2')],
    'D_s1ft': [D.format('ln_s1ft')],
    'E_new3': NEW3,
    'F_C+E': [D.format('ln_t123s1'), D.format('ln_ft2')] + NEW3,
}
GATES = {'all': np.ones(len(code)), 'long': LONG, 'short': 1 - LONG}
W5 = (0.05, 0.1, 0.2, 0.3, 0.4)
SIDES = [h for hh in halves for h in (hh, ~hh)]
cache = {}


def zmean(paths):
    ms = []
    for p in paths:
        if p not in cache:
            cache[p] = member(p)
        ms.append(cache[p])
    return {rg: zf(np.mean([m[rg] for m in ms], 0)) for rg in RG}


print(f'judge v2 weights, Kish n {KISH}', flush=True)
for name, paths in REC.items():
    x = zmean(paths)
    opts = {'nothing': {rg: np.zeros(n) for rg in RG}}
    for g, G in GATES.items():
        for w in W5:
            opts[f'{g}@{w}'] = {rg: fn(S10[rg] + w * G * x[rg]) - N10[rg] for rg in RG}
    reads = {rg: [] for rg in RG}
    picks = []
    for i, sd in enumerate(SIDES):
        k = max(opts, key=lambda o: 0.3 * wm(opts[o]['pub'], 'pub', sd) + 0.7 * wm(opts[o]['priv'], 'priv', sd))
        picks.append(k)
        for rg in RG:
            reads[rg].append(wm(opts[k][rg], rg, SIDES[i ^ 1]))
    best = max(
        (o for o in opts if o != 'nothing'),
        key=lambda o: 0.3 * wm(opts[o]['pub'], 'pub') + 0.7 * wm(opts[o]['priv'], 'priv'),
    )
    b = opts[best]
    print(
        f'{name:14s} honest: '
        + ' | '.join(f'{rg} {np.mean(reads[rg]):+.5f} ({sum(r > 0 for r in reads[rg])}/6)' for rg in RG)
        + f' | picks {picks} | full-data best {best}: pub {wm(b["pub"], "pub"):+.5f}±{wse(b["pub"], "pub"):.5f} priv {wm(b["priv"], "priv"):+.5f}±{wse(b["priv"], "priv"):.5f}'
        + f' fresh {wm(b["fresh"], "fresh"):+.5f}',
        flush=True,
    )
