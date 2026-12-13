import sys

sys.path.insert(0, 're')
from stackjudge import *

j10 = member(H + 'e10_results/x/e5j_e10_s80_{}.parquet')
e11j = member(H + 'e11_results/x/e5j_e11_s82_{}.parquet')
LONG = (Mf[code] > 120).astype(float)


def stack(w, gamma, x):
    return {
        rg: B[rg] + gamma * 0.3 * LAY + 0.05 * j10[rg] + 0.2 * LONG * e11j[rg] + (w * x[rg] if w else 0.0) for rg in RG
    }


S = stack(0.0, 1.0, None)
N10 = {rg: ndcg(S[rg]) for rg in RG}
print('alt10 on the judge: ' + ' | '.join(f'{rg} {wm(N10[rg], rg):.5f}' for rg in RG))
pf = [p.rstrip('_') + '_{}.parquet' for p in sys.argv[1:]]
ms = [member(p) for p in pf]
x = {rg: zf(np.mean([m[rg] for m in ms], 0)) for rg in RG}
raw = {rg: ndcg(x[rg]) for rg in RG}
rho = np.corrcoef(zf(S['pub']), x['pub'])[0, 1]
print(
    f'member ({len(ms)} file sets): single fresh {wm(raw["fresh"], "fresh"):.5f} | pub {wm(raw["pub"], "pub"):.5f} | priv {wm(raw["priv"], "priv"):.5f} | corr of z with alt10 (pub) {rho:.3f}'
)
for nm, long_ in (('short M<=40', Mf <= 40), ('mid 41-120', (Mf > 40) & (Mf <= 120)), ('long M>120', Mf > 120)):
    print(f'   {nm:12s} member pub {wm(raw["pub"], "pub", long_):.5f} vs alt10 {wm(N10["pub"], "pub", long_):.5f}')
res = {}
for cls, gam in (('gamma', True), ('plain', False)):
    var = {
        f'{cls}@{w}': {rg: ndcg(stack(w, 1.0 + w if gam else 1.0, x)[rg]) - N10[rg] for rg in RG}
        for w in (0.1, 0.2, 0.3, 0.4)
    }
    for k in var:
        print(f'   {k:10s} {fmt(summary(var[k]))}')
    h, picks = honest(var)
    best = max(var, key=lambda k: min(wm(var[k]['pub'], 'pub'), wm(var[k]['priv'], 'priv')))
    res[cls] = (h, best, var[best])
    print(f'   honest class {cls}:', {rg: (round(h[rg][0], 5), h[rg][1]) for rg in RG}, picks)
h, best, v = res['gamma']
s = summary(v)
ok = (
    h['pub'][0] > 0
    and h['priv'][0] > 0
    and h['pub'][1] >= 4
    and h['priv'][1] >= 4
    and s['pub'][0] > 0
    and s['priv'][0] > 0
)
print(
    f'R42-D: best {best}: {fmt(s)} | z pub {s["pub"][0] / s["pub"][1]:.2f}, z priv {s["priv"][0] / s["priv"][1]:.2f} | corr {rho:.3f} -> {"PASS (hand to the feature pipeline judge)" if ok else "NOT passed"}'
)
