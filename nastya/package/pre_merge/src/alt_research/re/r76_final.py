import json, sys

sys.path.insert(0, 're')
from pathlib import Path
import numpy as np
import polars as pl
import r66lib as L

OUT = Path(sys.argv[1])
OUT.mkdir(exist_ok=True)
log = lambda *a: L.say(*a, fh=OUT / 'r76.log')
J = L.Judge(log)
sj = J.sj
LONG = (sj.Mf[sj.code] > 120).astype(float)
j10, e11j = J.members['e10j'], J.members['e11j']
S = {'96': {rg: sj.B[rg] for rg in sj.RG}}
S['alt05'] = {rg: S['96'][rg] + 0.3 * sj.LAY for rg in sj.RG}
S['alt09'] = {rg: S['alt05'][rg] + 0.05 * j10[rg] for rg in sj.RG}
S['alt10'] = {rg: S['alt09'][rg] + 0.2 * LONG * e11j[rg] for rg in sj.RG}
N = {k: {rg: J.fn(v[rg]) for rg in sj.RG} for k, v in S.items()}
assert all(abs(sj.wm(N['alt10'][rg] - J.N10[rg], rg)) < 1e-12 for rg in sj.RG), "alt10 rebuild differs from the judge's"
STEPS = {
    'd1_f5t2': ('96', 'alt05'),
    'd2_e10j': ('alt05', 'alt09'),
    'd3_e11j': ('alt09', 'alt10'),
    'all': ('96', 'alt10'),
}
D = {s: {rg: N[b][rg] - N[a][rg] for rg in sj.RG} for s, (a, b) in STEPS.items()}
H = 3600.0
vts = sj.f['timestamp'].to_numpy().astype(float)
vtte = (vts.max() - vts) / H
tts = sj.te['timestamp'].to_numpy().astype(float)
ttte = (tts.max() - tts) / H
pub = tts <= 1790497920
EDG = [0, 24, 48, 1e9]
NAMES_B = ['B(0-24)', 'mid(24-48)', 'A(>=48)']
vb = np.digitize(vtte, EDG[1:-1])
tb = np.digitize(ttte, EDG[1:-1])
log(
    f'val time to end: max {vtte.max():.1f} h; feeds per bin (scored) '
    + str(np.bincount(vb[sj.keep], minlength=3).tolist())
)
log(
    f'test scored feeds per bin: Public {np.bincount(tb[pub], minlength=3).tolist()} | Private {np.bincount(tb[~pub], minlength=3).tolist()}'
)

lay_rows = sj.LAY > 0
cov_v = [float(lay_rows[(vb[sj.code] == b)].mean()) if (vb == b).any() else float('nan') for b in range(3)]
ft = (
    pl.read_parquet('deliveries/f5t2/f5t2_test.parquet') if Path('deliveries/f5t2/f5t2_test.parquet').exists() else None
)
log('f5t2 coverage (rows with layer > 0) by bin, val: ' + ' '.join(f'{NAMES_B[b]} {cov_v[b]:.3f}' for b in range(3)))


def wstat(d, rg, m):
    w = sj.W[rg] * m * sj.keep
    if w.sum() == 0:
        return float('nan'), float('nan')
    ww = w / w.sum()
    mu = float((d * ww).sum())
    return mu, float(np.sqrt(((d - mu) ** 2 * ww**2).sum()))


res = {}
for s in STEPS:
    res[s] = {}
    for rg in sj.RG:
        per = [wstat(D[s][rg], rg, (vb == b).astype(float)) for b in range(3)]
        flat = wstat(D[s][rg], rg, np.ones(len(vb)))
        sh_pub = np.bincount(tb[pub], minlength=3) / pub.sum()
        sh_prv = np.bincount(tb[~pub], minlength=3) / (~pub).sum()
        mus = np.array([p[0] for p in per])
        ses = np.array([p[1] for p in per])
        mus_f, ses_f = mus.copy(), ses.copy()
        mus_f[1] = (mus[0] + mus[2]) / 2
        ses_f[1] = np.sqrt(ses[0] ** 2 + ses[2] ** 2) / 2
        fc = {
            nm: (float((sh * mus_f).sum()), float(np.sqrt(((sh * ses_f) ** 2).sum())))
            for nm, sh in (('Public', sh_pub), ('Private', sh_prv))
        }
        res[s][rg] = {'flat': flat, 'bins': per, 'forecast': fc}
        log(
            f'{s:8s} {rg:5s} flat {flat[0]:+.5f}±{flat[1]:.5f} | '
            + ' '.join(f'{NAMES_B[b]} {per[b][0]:+.5f}' for b in range(3))
            + f' || forecast Public {fc["Public"][0]:+.5f}±{fc["Public"][1]:.5f}  Private {fc["Private"][0]:+.5f}±{fc["Private"][1]:.5f}'
        )

day = ((tts + 10800) // 86400).astype(int)
for dd in np.unique(day):
    m = day == dd
    log(
        f'test day {dd}: scored feeds {int(m.sum())}, Public {int((m & pub).sum())}, time to end {ttte[m].min():.1f}-{ttte[m].max():.1f} h'
    )
(OUT / 'r76.json').write_text(json.dumps(res, indent=1, default=float))
