import json, sys

sys.path.insert(0, 're')
from pathlib import Path
import numpy as np
import polars as pl
import r66lib as L

CORE, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
POOL = dict(a.split('=', 1) for a in sys.argv[3:])
log = lambda *a: L.say(*a, fh=OUT / 'r77.log')
J = L.Judge(log)
sj = J.sj
W = json.loads((CORE / 'fm_w.json').read_text())
W0, CLIP, DOSE = W['FM_W'][0], W['clip'], W['dose']
cols = {}
for rg in sj.RG:
    d = pl.read_parquet(CORE / f'b96parts_{sj.SUF[rg]}.parquet', columns=['feed_id', 'item_id', 'zform', 'zm5', 'fm'])
    cols[rg] = J.align(d['feed_id'], d['item_id'], {c: d[c].to_numpy() for c in ('zform', 'zm5', 'fm')})
    assert not any(np.isnan(v).any() for v in cols[rg].values()), rg
zc = lambda x: np.clip(sj.zf(x), -CLIP, CLIP)


def core96(rg, zm, fm_scale=1.0):
    c = cols[rg]
    return sj.zf((1 - DOSE) * c['zform'] + DOSE * zc((1 + W0) * zm + fm_scale * c['fm']))


for rg in sj.RG:
    err = np.abs(core96(rg, cols[rg]['zm5']) - sj.B[rg]).max()
    log(f'control {rg}: core rebuilt from zm5 vs z(base96): max |diff| {err:.2e}')
    assert err < 1e-6, 'the core rebuild does not reproduce #96'
LONG = (sj.Mf[sj.code] > 120).astype(float)
REST = {rg: 0.3 * sj.LAY + 0.05 * J.members['e10j'][rg] + 0.2 * LONG * J.members['e11j'][rg] for rg in sj.RG}
Z = {k: sj.member(v) for k, v in POOL.items()}
for k in Z:
    single = {rg: sj.wm(J.fn(Z[k][rg]), rg) for rg in sj.RG}
    rho = np.corrcoef(Z[k]['pub'], cols['pub']['zm5'])[0, 1]
    log(
        f'member {k}: single fresh {single["fresh"]:.5f} pub {single["pub"]:.5f} priv {single["priv"]:.5f}; corr with the old core (pub) {rho:.3f}'
    )
n = len(Z)
zp = {rg: sum(Z[k][rg] for k in Z) / n for rg in sj.RG}
FORMS = {
    'REPL': lambda rg: zp[rg],
    'MIX': lambda rg: (5 * cols[rg]['zm5'] + n * zp[rg]) / (5 + n),
    'HALF': lambda rg: 0.5 * cols[rg]['zm5'] + 0.5 * zp[rg],
}
sc = {f'{f}:fm{s}': {rg: core96(rg, FORMS[f](rg), s) + REST[rg] for rg in sj.RG} for f in FORMS for s in (1.0, 0.5)}
for f in FORMS:
    d = {rg: J.fn(core96(rg, FORMS[f](rg))) - J.fn(sj.B[rg]) for rg in sj.RG}
    log(J.line(f'#96 alone: {f} - #96', d))
res, ok = J.run('R77 ' + '+'.join(POOL), sc, OUT / 'r77.json')
log(f'RULE R77 (pool over alt10): {"PASS" if ok else "not passed"}')
