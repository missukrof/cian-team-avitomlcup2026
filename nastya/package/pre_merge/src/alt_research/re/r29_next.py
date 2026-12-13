import sys

sys.path.insert(0, 're')
import stackjudge as S
from stackjudge import *

j10 = member(H + 'e10_results/x/e5j_e10_s80_{}.parquet')
A9 = {rg: A[rg] + 0.05 * j10[rg] for rg in RG}
N9 = {rg: ndcg(A9[rg]) for rg in RG}
e11j = member(H + 'e11_results/x/e5j_e11_s82_{}.parquet')
g = (Mf[code] > 120).astype(float)
for w in (0.1, 0.15, 0.2, 0.3):
    d = {rg: ndcg(A9[rg] + w * g * e11j[rg]) - N9[rg] for rg in RG}
    print(f'alt09 + e11j|long@{w}: {fmt(summary(d))}', flush=True)
