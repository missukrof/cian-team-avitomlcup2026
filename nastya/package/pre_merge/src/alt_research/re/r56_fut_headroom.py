import sys

sys.path.insert(0, 're')
import numpy as np
import stackjudge as sj
from stackjudge import *
import wrake_alt, fastndcg

KISH = wrake_alt.install(sj)
fn = fastndcg.use(sj)
j10 = member(H + 'e10_results/x/e5j_e10_s80_{}.parquet')
e11j = member(H + 'e11_results/x/e5j_e11_s82_{}.parquet')
LONG = (Mf[code] > 120).astype(float)
REST = {rg: B[rg] + 0.05 * j10[rg] + 0.2 * LONG * e11j[rg] for rg in RG}
S10 = {rg: REST[rg] + 0.3 * LAY for rg in RG}
N10 = {rg: fn(S10[rg]) for rg in RG}
raw = {
    'f5t2': col('deliveries/f5t2/f5t2_val.parquet'),
    'P': col('deliveries/f5t2/extra/f5p_val.parquet'),
    'PD': col('deliveries/f5t2/extra/f5pd_val.parquet'),
}
cov = {k: float((v != 0).mean()) for k, v in raw.items()}
print('coverage (share of val rows with a non-zero layer):', {k: round(v, 4) for k, v in cov.items()}, flush=True)
m = raw['f5t2'] != 0
print(
    'corr on covered rows: f5t2~P %.3f, f5t2~PD %.3f, P~PD %.3f'
    % (
        np.corrcoef(raw['f5t2'][m], raw['P'][m])[0, 1],
        np.corrcoef(raw['f5t2'][m], raw['PD'][m])[0, 1],
        np.corrcoef(raw['P'][m], raw['PD'][m])[0, 1],
    ),
    flush=True,
)
pos = {k: np.maximum(v, 0) for k, v in raw.items()}
opts = {'nothing': {rg: np.zeros(n) for rg in RG}}


def put(name, score):
    opts[name] = {rg: fn(score[rg]) - N10[rg] for rg in RG}


for L in ('P', 'PD'):
    for w in (0.1, 0.2, 0.3):
        put(f'add:{L}@{w}', {rg: S10[rg] + w * pos[L] for rg in RG})
    put(f'swap:{L}', {rg: REST[rg] + 0.3 * pos[L] for rg in RG})
put('avg3', {rg: REST[rg] + 0.3 * np.maximum((raw['f5t2'] + raw['P'] + raw['PD']) / 3, 0) for rg in RG})
for w in (0.0, 0.15, 0.2, 0.4, 0.5, 0.7):
    put(f'f5w@{w}', {rg: REST[rg] + w * LAY for rg in RG})
SIDES = [h for hh in halves for h in (hh, ~hh)]
for o, d in opts.items():
    if o == 'nothing':
        continue
    print(
        f'  {o:12s} '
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


print(
    'HONEST new information (add / swap / avg3):',
    honest_pick(['nothing'] + [k for k in opts if k.startswith(('add', 'swap', 'avg3'))]),
    flush=True,
)
print(
    'HONEST weight of the f5t2 term           :',
    honest_pick(['nothing'] + [k for k in opts if k.startswith('f5w')]),
    flush=True,
)
