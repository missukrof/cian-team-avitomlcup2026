from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, 're')
import r66lib as L


OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
SPECS = dict(x.split('=', 1) for x in sys.argv[2:])
log = lambda *x: L.say(*x, fh=OUT / 'top3_judge.log')
J = L.Judge(log)
sj = J.sj


def view_pattern(p: str, view: str) -> str:
    marker = '/e5_'
    if marker not in p:
        raise ValueError(f'fused pattern must contain {marker!r}: {p}')
    return p.replace(marker, f'/{view}_', 1)


V = {tag: {v: sj.member(view_pattern(p, v)) for v in ('e5', 'e5c', 'e5j')} for tag, p in SPECS.items()}
for tag, views in V.items():
    for v, z in views.items():
        score = {rg: sj.wm(J.fn(z[rg]), rg) for rg in sj.RG}
        rho = np.corrcoef(z['pub'], J.Z10['pub'])[0, 1]
        log(f'member {tag}/{v}: ' + ' '.join(f'{rg} {score[rg]:.5f}' for rg in sj.RG) + f' corr_alt10 {rho:.3f}')


def zmean(arrays):
    return {rg: sum(x[rg] for x in arrays) / len(arrays) for rg in sj.RG}


POOLS = {
    'fused': zmean([V[t]['e5'] for t in V]),
    'collab': zmean([V[t]['e5c'] for t in V]),
    'content': zmean([V[t]['e5j'] for t in V]),
    'balanced': zmean([zmean([V[t]['e5'], V[t]['e5c'], V[t]['e5j']]) for t in V]),
}

report = {'members': list(V), 'standalone': {}, 'honest': {}}
for name, z in POOLS.items():
    score = {rg: sj.wm(J.fn(z[rg]), rg) for rg in sj.RG}
    report['standalone'][name] = score
    log(f'STANDALONE {name}: ' + ' '.join(f'{rg} {score[rg]:.5f}' for rg in sj.RG))


opts = {}
for name, z in POOLS.items():
    for w in (0.25, 0.5, 0.75, 1.0):
        opts[f'{name}@{w}'] = {rg: J.S10[rg] + w * z[rg] for rg in sj.RG}
res, ok = J.run('TOP3 pool', opts, OUT / 'top3_honest.json')
report['honest'], report['pass'] = res, ok


for label, treatment, control in (
    ('position_nuisance', 'pg_s82', 'base_s82'),
    ('x2', 'rdx_s82', 'rd_s82'),
):
    if treatment not in V or control not in V:
        continue
    d = {rg: J.fn(V[treatment]['e5'][rg]) - J.fn(V[control]['e5'][rg]) for rg in sj.RG}
    paired = {rg: {'delta': float(sj.wm(d[rg], rg)), 'se': float(sj.wse(d[rg], rg))} for rg in sj.RG}
    report[f'paired_{label}'] = paired
    log(f'PAIRED {label} NDCG: {paired}')

(OUT / 'top3_report.json').write_text(json.dumps(report, indent=1))
log(f'TOP3 RULE: {"PASS" if ok else "not passed"}')
