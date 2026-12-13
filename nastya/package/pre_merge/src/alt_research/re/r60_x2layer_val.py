import sys

sys.path.insert(0, 're')
import numpy as np
import stackjudge as sj
from stackjudge import *
import wrake_alt, fastndcg

DIR = sys.argv[1]
PFX = sys.argv[2] if len(sys.argv) > 2 else 'x2gb'
KISH = wrake_alt.install(sj)
fn = fastndcg.use(sj)
j10 = member(H + 'e10_results/x/e5j_e10_s80_{}.parquet')
e11j = member(H + 'e11_results/x/e5j_e11_s82_{}.parquet')
LONG = (Mf[code] > 120).astype(float)
REST = {rg: B[rg] + 0.05 * j10[rg] + 0.2 * LONG * e11j[rg] for rg in RG}
S10 = {rg: REST[rg] + 0.3 * LAY for rg in RG}
N10 = {rg: fn(S10[rg]) for rg in RG}
L = {rg: col(f'{DIR}/{PFX}_{SUF[rg]}.parquet') for rg in RG}
for rg in RG:
    nz = L[rg] != 0
    print(
        f'{rg}: layer non-zero on {nz.mean():.4f} of rows, sd on them {L[rg][nz].std():.4f}, corr with f5t2 on rows where both are non-zero '
        f'{np.corrcoef(L[rg][nz & (LAY != 0)], LAY[nz & (LAY != 0)])[0, 1]:.3f}',
        flush=True,
    )
FORM = {'full': lambda x: x, 'pos': lambda x: np.maximum(x, 0)}
WS = (0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5)
opts = {'nothing': {rg: np.zeros(n) for rg in RG}}
for fname, f in FORM.items():
    for w in WS:
        opts[f'add:{fname}@{w}'] = {rg: fn(S10[rg] + w * f(L[rg])) - N10[rg] for rg in RG}
        opts[f'swap:{fname}@{w}'] = {rg: fn(REST[rg] + w * f(L[rg])) - N10[rg] for rg in RG}
SIDES = [h for hh in halves for h in (hh, ~hh)]
for o, d in opts.items():
    if o != 'nothing':
        print(
            f'  {o:16s} '
            + ' | '.join(
                f'{rg} {wm(d[rg], rg):+.5f}±{wse(d[rg], rg):.5f} (A {wm(d[rg], rg, dayA):+.5f} / B {wm(d[rg], rg, ~dayA):+.5f}; '
                f'{sum(wm(d[rg], rg, h) > 0 for h in SIDES)}/6)'
                for rg in RG
            ),
            flush=True,
        )


def honest_pick(keys):
    reads = {rg: [] for rg in RG}
    picks = []
    for i, sd in enumerate(SIDES):
        k = max(keys, key=lambda o: 0.3 * wm(opts[o]['pub'], 'pub', sd) + 0.7 * wm(opts[o]['priv'], 'priv', sd))
        picks.append(k)
        for rg in RG:
            reads[rg].append(wm(opts[k][rg], rg, SIDES[i ^ 1]))
    return (
        ' | '.join(f'{rg} {np.mean(reads[rg]):+.5f} ({sum(r > 0 for r in reads[rg])}/6)' for rg in RG)
        + f' | picks {picks}'
    )


print('HONEST all variants :', honest_pick(list(opts)), flush=True)
print('HONEST add only     :', honest_pick(['nothing'] + [k for k in opts if k.startswith('add')]), flush=True)
print('HONEST swap only    :', honest_pick(['nothing'] + [k for k in opts if k.startswith('swap')]), flush=True)
