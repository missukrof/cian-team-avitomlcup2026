import sys

sys.path.insert(0, 're')
from stackjudge import *

j10 = member(H + 'e10_results/x/e5j_e10_s80_{}.parquet')
e11j = member(H + 'e11_results/x/e5j_e11_s82_{}.parquet')
LONG = (Mf[code] > 120).astype(float)
A10 = {rg: A[rg] + 0.05 * j10[rg] + 0.2 * LONG * e11j[rg] for rg in RG}
N10 = {rg: ndcg(A10[rg]) for rg in RG}
csf = np.nan_to_num(vcs)[code]
e8 = member(H + 'e8_results_2026-11-24/x/e5_e8_s80_{}.parquet')
e8j = member(H + 'e8_results_2026-11-24/x/e5j_e8_s80_{}.parquet')
G = {'cs': csf, 'cs>0.45': (csf > 0.45).astype(float)}
var = {}
for mn, mz in (('e8', e8), ('e8j', e8j)):
    for gn, g in G.items():
        for w in (0.05, 0.1, 0.2, 0.3, 0.5):
            var[f'{mn}|{gn}@{w}'] = {rg: ndcg(A10[rg] + w * g * mz[rg]) - N10[rg] for rg in RG}
hon, picks = honest(var)
print('== CF: honest ' + ' | '.join(f'{rg} {hon[rg][0]:+.5f} ({hon[rg][1]}/6)' for rg in RG) + f'; picks {picks}')
for k in sorted(var, key=lambda k: -min(wm(var[k]['pub'], 'pub'), wm(var[k]['priv'], 'priv')))[:6]:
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
    print(f'   {"PASS " if ok else "     "}{k:18s} {fmt(s)}', flush=True)
