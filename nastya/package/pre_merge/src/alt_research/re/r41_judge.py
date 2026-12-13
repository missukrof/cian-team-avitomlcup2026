import sys

sys.path.insert(0, 're')
from stackjudge import *

OOF = sys.argv[1].rstrip('/') + '/e4_boost_oof_s66_{}.parquet'
CAL = H + 'boost_results/x/e4_boost_cal_s66_{}.parquet'
j10 = member(H + 'e10_results/x/e5j_e10_s80_{}.parquet')
e11j = member(H + 'e11_results/x/e5j_e11_s82_{}.parquet')
LONG = (Mf[code] > 120).astype(float)
S = {rg: A[rg] + 0.05 * j10[rg] + 0.2 * LONG * e11j[rg] for rg in RG}
N10 = {rg: ndcg(S[rg]) for rg in RG}
res = {}
for nm, pf in (('oof', OOF), ('cal', CAL)):
    x = member(pf)
    raw = {rg: col(pf.format(SUF[rg])) for rg in RG}
    print(
        f'{nm}: single fresh {wm(ndcg(raw["fresh"]), "fresh"):.5f} | pub {wm(ndcg(raw["pub"]), "pub"):.5f} | priv {wm(ndcg(raw["priv"]), "priv"):.5f} | corr with alt10 (pub) {np.corrcoef(zf(S["pub"]), x["pub"])[0, 1]:.3f}'
    )
    var = {}
    for g_nm, g in (('all', 1.0), ('long', LONG)):
        for w in (0.05, 0.1, 0.2, 0.3):
            var[f'{nm}_{g_nm}@{w}'] = {rg: ndcg(S[rg] + w * g * x[rg]) - N10[rg] for rg in RG}
    best = max(var, key=lambda k: min(wm(var[k]['pub'], 'pub'), wm(var[k]['priv'], 'priv')))
    for k in sorted(var, key=lambda k: -min(wm(var[k]['pub'], 'pub'), wm(var[k]['priv'], 'priv')))[:4]:
        print(f'   {k:16s} {fmt(summary(var[k]))}')
    h, picks = honest(var)
    res[nm] = (h, best, var[best])
    print(f'   honest class {nm}:', {rg: (round(h[rg][0], 5), h[rg][1]) for rg in RG}, picks)
d_pub = res['oof'][0]['pub'][0] - res['cal'][0]['pub'][0]
d_priv = res['oof'][0]['priv'][0] - res['cal'][0]['priv'][0]
print(
    f'H: honest(oof) - honest(cal): pub {d_pub:+.5f}, priv {d_priv:+.5f} -> {"CONFIRMED" if d_pub >= 0.0002 and d_priv >= 0.0002 else "NOT confirmed"} (needs >= +0.0002 in both)'
)
h, best, v = res['oof']
s = summary(v)
ok = (
    h['pub'][0] > 0
    and h['priv'][0] > 0
    and s['pub'][0] > 0
    and s['pub'][4] >= 5
    and s['pub'][2] > 0
    and s['pub'][3] > 0
    and s['priv'][0] > 0
    and s['priv'][4] >= 5
    and s['fresh'][0] >= -0.0003
    and s['pub'][0] / s['pub'][1] >= 0.5
)
print(
    f'file rule: best {best}: {fmt(s)} | z pub {s["pub"][0] / s["pub"][1]:.2f} -> {"FILE alt12" if ok else "NO FILE"}'
)
