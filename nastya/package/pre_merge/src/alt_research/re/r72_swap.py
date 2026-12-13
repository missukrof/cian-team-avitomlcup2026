import json, sys

sys.path.insert(0, 're')
from pathlib import Path
import numpy as np
import r66lib as L

DIR = Path(sys.argv[1])
X, T = (sys.argv[2], sys.argv[3]) if len(sys.argv) > 3 else ('e11x_s82', 'e11c0_s82')
OUT = DIR / f'r72_{X}'
OUT.mkdir(exist_ok=True)
log = lambda *a: L.say(*a, fh=OUT / 'r72.log')
J = L.Judge(log)
sj = J.sj
LONG = (sj.Mf[sj.code] > 120).astype(float)
e11j = J.members['e11j']
BASE = {rg: J.S10[rg] - 0.2 * LONG * e11j[rg] for rg in sj.RG}
Z = {
    f'{who}_{v}': sj.member(str(DIR / f'{v}_{run}_{{}}.parquet'))
    for who, run in (('x', X), ('t', T))
    for v in ('e5j', 'e5')
}
for k in Z:
    log(f'{k}: corr with e11j (pub) {np.corrcoef(Z[k]["pub"], e11j["pub"])[0, 1]:.3f}')
res = {}
for who in ('x', 't'):
    sc = {
        f'{who}_{v}:long@{w}': {rg: BASE[rg] + w * LONG * Z[f'{who}_{v}'][rg] for rg in sj.RG}
        for v in ('e5j', 'e5')
        for w in (0.15, 0.2, 0.3)
    }
    res[who] = J.run(f'SWAP_{who}', sc, OUT / f'r72_{who}.json')

d = {rg: J.fn(BASE[rg] + 0.2 * LONG * Z['x_e5j'][rg]) - J.fn(BASE[rg] + 0.2 * LONG * Z['t_e5j'][rg]) for rg in sj.RG}
log(J.line('PAIR x_e5j@0.2 - t_e5j@0.2', d))
log(f'RULE R72a (file): SWAP_x honest > +0.0002 pub and priv, >= 4/6 -> {"PASS" if res["x"][1] else "not passed"}')
(OUT / 'r72.json').write_text(json.dumps({k: v[0] for k, v in res.items()}, indent=1, default=float))
