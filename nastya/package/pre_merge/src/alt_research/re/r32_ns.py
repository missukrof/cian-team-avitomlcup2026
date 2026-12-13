import sys

sys.path.insert(0, 're')
from stackjudge import *

j10 = member(H + 'e10_results/x/e5j_e10_s80_{}.parquet')
e11j = member(H + 'e11_results/x/e5j_e11_s82_{}.parquet')
LONG = (Mf[code] > 120).astype(float)
A10 = {rg: A[rg] + 0.05 * j10[rg] + 0.2 * LONG * e11j[rg] for rg in RG}
N10 = {rg: ndcg(A10[rg]) for rg in RG}
ns = member('e8ns/results/e5_ns_T1_{}.parquet')
var = {
    f'T1|{gn}@{w}': {rg: ndcg(A10[rg] + w * g * ns[rg]) - N10[rg] for rg in RG}
    for gn, g in (('all', 1.0), ('long', LONG))
    for w in (0.03, 0.05, 0.1, 0.2)
}
hon, picks = honest(var)
print('== NS: honest ' + ' | '.join(f'{rg} {hon[rg][0]:+.5f} ({hon[rg][1]}/6)' for rg in RG) + f'; picks {picks}')
for k in var:
    print(f'   {k:14s} {fmt(summary(var[k]))}')
