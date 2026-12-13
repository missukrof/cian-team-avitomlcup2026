import sys

sys.path.insert(0, 're')
from stackjudge import *

d = member(H + 'e10_results/x/e5j_e10_s80_{}.parquet')
for w in (0.02, 0.03, 0.035, 0.04, 0.045, 0.05, 0.055, 0.06, 0.07, 0.08):
    s = summary(gains({rg: A[rg] + w * d[rg] for rg in RG}))
    print(f'e10j@{w:<6} ' + ' | '.join(f'{rg} {s[rg][0]:+.5f} ({s[rg][4]}/6)' for rg in RG), flush=True)
