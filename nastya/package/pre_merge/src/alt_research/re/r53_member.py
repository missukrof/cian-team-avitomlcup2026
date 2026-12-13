import sys
from pathlib import Path
import numpy as np, polars as pl

sys.path.insert(0, 're')
import stackjudge as sj
from stackjudge import *
import wrake_alt, fastndcg

args = sys.argv[1:]
name, tsv = args[0], args[1]
rest = args[2:]
runs = rest[: rest.index('--ref')] if '--ref' in rest else rest
refs = rest[rest.index('--ref') + 1 :] if '--ref' in rest else []
KISH = wrake_alt.install(sj)
fn = fastndcg.use(sj)
j10 = member(H + 'e10_results/x/e5j_e10_s80_{}.parquet')
e11j = member(H + 'e11_results/x/e5j_e11_s82_{}.parquet')
LONG = (Mf[code] > 120).astype(float)
S10 = {rg: B[rg] + 0.3 * LAY + 0.05 * j10[rg] + 0.2 * LONG * e11j[rg] for rg in RG}
N10 = {rg: fn(S10[rg]) for rg in RG}
REG = {'fresh': 'fresh', 'pub': 'k4', 'priv': 'k7'}
_perm = {}


def load(run, rg):
    run = Path(run)
    if run.parent not in _perm:
        z = np.load(run.parent / 'rows_val.npz')
        k = pl.DataFrame(
            {'feed_id': z['feed_id'].astype(np.int64), 'item_id': z['item_id'].astype(np.int64)}
        ).with_columns(pl.Series('_s', np.arange(len(z['feed_id']))))
        j = K.join(k, on=['feed_id', 'item_id'], how='left').sort('_r')
        assert j['_s'].null_count() == 0
        _perm[run.parent] = j['_s'].to_numpy()
    f = run / f'val_{REG[rg]}.npy'
    if not f.exists():
        f = run / 'val_fresh.npy'
    return zf(np.load(f).astype(np.float64)[_perm[run.parent]])


def pool(rs):
    return {rg: zf(np.mean([load(r, rg) for r in rs], 0)) for rg in RG}


x = pool(runs)
single = {rg: wm(fn(x[rg]), rg) for rg in RG}
base = {rg: wm(N10[rg], rg) for rg in RG}
rho = float(np.corrcoef(zf(S10['pub']), x['pub'])[0, 1])
rho_ref = float(np.corrcoef(pool(refs)['pub'], x['pub'])[0, 1]) if refs else float('nan')
gap = base['pub'] - single['pub']
law = 0.019 * (1 - rho) - 0.38 * gap
print(f'== {name} ({len(runs)} run(s)); judge v2, Kish n { ({k: round(v) for k, v in KISH.items()}) }')
print(
    f'single fresh {single["fresh"]:.5f} pub {single["pub"]:.5f} priv {single["priv"]:.5f} | alt10 {base["fresh"]:.5f} {base["pub"]:.5f} {base["priv"]:.5f}'
)
print(f'corr with alt10 (pub) {rho:.4f} | corr with the reference pool {rho_ref:.4f} | blend law {law:+.5f}')
GATES = {'all': np.ones(len(code)), 'long': LONG, 'short': 1 - LONG}
opts = {'nothing': {rg: np.zeros(n) for rg in RG}}
for g, G in GATES.items():
    for w in (0.05, 0.1, 0.2, 0.3, 0.4):
        opts[f'{g}@{w}'] = {rg: fn(S10[rg] + w * G * x[rg]) - N10[rg] for rg in RG}
for o in [k for k in opts if k.startswith('all@')]:
    d = opts[o]
    print(
        f'  {o:9s} '
        + ' | '.join(
            f'{rg} {wm(d[rg], rg):+.5f}±{wse(d[rg], rg):.5f} ({sum(wm(d[rg], rg, h) > 0 for hh in halves for h in (hh, ~hh))}/6)'
            for rg in RG
        )
    )
SIDES = [h for hh in halves for h in (hh, ~hh)]
reads = {rg: [] for rg in RG}
picks = []
for i, sd in enumerate(SIDES):
    k = max(opts, key=lambda o: 0.3 * wm(opts[o]['pub'], 'pub', sd) + 0.7 * wm(opts[o]['priv'], 'priv', sd))
    picks.append(k)
    for rg in RG:
        reads[rg].append(wm(opts[k][rg], rg, SIDES[i ^ 1]))
hon = {rg: (float(np.mean(reads[rg])), sum(r > 0 for r in reads[rg])) for rg in RG}
ok = hon['pub'][0] > 0.0002 and hon['priv'][0] > 0.0002 and hon['pub'][1] >= 4 and hon['priv'][1] >= 4
print(
    'HONEST: '
    + ' | '.join(f'{rg} {hon[rg][0]:+.5f} ({hon[rg][1]}/6)' for rg in RG)
    + f' | picks {picks} -> rule {"PASSED" if ok else "not passed"}'
)
new = not Path(tsv).exists()
with open(tsv, 'a') as fh:
    if new:
        fh.write(
            'name\truns\tfresh\tpub\tpriv\tcorr_alt10\tcorr_ref\tlaw\tall@0.2_pub\tall@0.2_priv\thonest_pub\thonest_priv\thalves_pub\thalves_priv\trule\n'
        )
    d = opts['all@0.2']
    fh.write(
        f'{name}\t{len(runs)}\t{single["fresh"]:.5f}\t{single["pub"]:.5f}\t{single["priv"]:.5f}\t{rho:.4f}\t{rho_ref:.4f}\t{law:+.5f}\t'
        f'{wm(d["pub"], "pub"):+.5f}\t{wm(d["priv"], "priv"):+.5f}\t{hon["pub"][0]:+.5f}\t{hon["priv"][0]:+.5f}\t{hon["pub"][1]}\t{hon["priv"][1]}\t{"PASS" if ok else "no"}\n'
    )
