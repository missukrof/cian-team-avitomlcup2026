import sys

sys.path.insert(0, 're')
from pathlib import Path
import numpy as np
import r66lib as L

DIR = Path(sys.argv[1])
log = lambda *a: L.say(*a, fh=DIR / 'r75.log')
J = L.Judge(log)
sj = J.sj
NEW = {k: sj.member(str(DIR / f't96{k}_{{}}.parquet')) for k in ('p1', 'p2')}
for k in NEW:
    log(f'{k}: corr z(new96) with z(base96) (pub) {np.corrcoef(NEW[k]["pub"], sj.B["pub"])[0, 1]:.4f}')
    d = {rg: J.fn(NEW[k][rg]) - J.fn(sj.B[rg]) for rg in sj.RG}
    log(J.line(f'#96 alone: {k} - #96', d))
sc = {f'T_{k}': {rg: J.S10[rg] - sj.B[rg] + NEW[k][rg] for rg in sj.RG} for k in NEW}
res, ok = J.run('R75', sc, DIR / 'r75.json')
log(f'RULE R75 (file alt17): {"PASS" if ok else "not passed"}')
