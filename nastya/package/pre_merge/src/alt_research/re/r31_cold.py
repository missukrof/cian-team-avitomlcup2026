import sys

sys.path.insert(0, 're')
from stackjudge import *

j10 = member(H + 'e10_results/x/e5j_e10_s80_{}.parquet')
e11j = member(H + 'e11_results/x/e5j_e11_s82_{}.parquet')
LONG = (Mf[code] > 120).astype(float)
A10 = {rg: A[rg] + 0.05 * j10[rg] + 0.2 * LONG * e11j[rg] for rg in RG}
N10 = {rg: ndcg(A10[rg]) for rg in RG}
c = pl.read_parquet(PER.format('val'), columns=['feed_id', 'item_id', 'cold_train']).select(
    pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), pl.col('cold_train').cast(pl.Float64)
)
COLD = K.join(c, on=['feed_id', 'item_id'], how='left').sort('_r')['cold_train'].fill_null(0).to_numpy()
print(f'cold rows {COLD.mean():.3f}')
X = {
    'e10j': 'e10_results/x/e5j_e10_s80_{}.parquet',
    'e11j': 'e11_results/x/e5j_e11_s82_{}.parquet',
    'sfj': 'sf_results/x/e5j_sf398_s91_{}.parquet',
    'e9j': 'e9_results_2026-11-24/x/e5j_e9_s29_{}.parquet',
    'e8j': 'e8_results_2026-11-24/x/e5j_e8_s80_{}.parquet',
    'e10': 'e10_results/x/e5_e10_s80_{}.parquet',
    'e11': 'e11_results/x/e5_e11_s82_{}.parquet',
}
Z = {k: member(H + p) for k, p in X.items()}
for cls, g in (('CR', COLD), ('WR', 1 - COLD)):
    var = {
        f'{k}@{w}': {rg: ndcg(A10[rg] + w * g * Z[k][rg]) - N10[rg] for rg in RG}
        for k in Z
        for w in (0.05, 0.1, 0.15, 0.2, 0.3)
    }
    hon, picks = honest(var)
    print(
        f'== {cls}: honest ' + ' | '.join(f'{rg} {hon[rg][0]:+.5f} ({hon[rg][1]}/6)' for rg in RG) + f'; picks {picks}',
        flush=True,
    )
    for k in sorted(var, key=lambda k: -min(wm(var[k]['pub'], 'pub'), wm(var[k]['priv'], 'priv')))[:5]:
        s = summary(var[k])
        ok = (
            s['pub'][0] > 0
            and s['pub'][4] >= 5
            and s['pub'][2] > 0
            and s['pub'][3] > 0
            and s['priv'][0] > 0
            and s['priv'][4] >= 5
            and s['fresh'][0] >= -0.0003
        )
        print(f'   {"PASS " if ok else "     "}{k:10s} {fmt(s)}', flush=True)
