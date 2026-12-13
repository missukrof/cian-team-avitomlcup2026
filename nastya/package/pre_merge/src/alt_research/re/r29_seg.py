import sys

sys.path.insert(0, 're')
from stackjudge import *

X = {
    'e10j': H + 'e10_results/x/e5j_e10_s80_{}.parquet',
    'e10': H + 'e10_results/x/e5_e10_s80_{}.parquet',
    'e11j': H + 'e11_results/x/e5j_e11_s82_{}.parquet',
    'sfj': H + 'sf_results/x/e5j_sf398_s91_{}.parquet',
    'e8': H + 'e8_results_2026-11-24/x/e5_e8_s80_{}.parquet',
}
Mr = Mf[code]
SEG = {'short': (Mr <= 60).astype(float), 'long': (Mr > 120).astype(float)}
var = {}
for k, p in X.items():
    z = member(p)
    for sg, g in SEG.items():
        for w in (0.03, 0.05, 0.1, 0.15, 0.2, 0.3):
            var[f'{k}|{sg}@{w}'] = gains({rg: A[rg] + w * g * z[rg] for rg in RG})
hon, picks = honest(var)
print('== SEG: honest read ' + ' | '.join(f'{rg} {hon[rg][0]:+.5f} ({hon[rg][1]}/6)' for rg in RG) + f'; picks {picks}')
for k in sorted(var, key=lambda k: -min(wm(var[k]['pub'], 'pub'), wm(var[k]['priv'], 'priv')))[:8]:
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
    print(f'   {"PASS " if ok else "     "}{k:20s} {fmt(s)}', flush=True)
