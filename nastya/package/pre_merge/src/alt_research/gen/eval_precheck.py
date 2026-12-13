import sys, numpy as np, polars as pl

sys.path.insert(0, 'analysis')
import p3_resid as R
from pathlib import Path

C = Path(__file__).resolve().parents[1] / 'analysis/cache'
z = np.load(C / 'gen_val_scores.npz')
assert (z['feed_id'] == R.e['feed_id'].to_numpy()).all(), 'row order mismatch'
keep = R.keep
nb = R.nb
zb = R.zb
ukey = R.ukey
TG = z['tgrid']
nd = lambda s: R.ndcg(s)[keep].mean()


def honest(v, grid=(0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5)):
    g = {w: R.ndcg(zb + w * v) - nb for w in grid}
    reads = []
    for s in range(3):
        uu = np.unique(ukey)
        side = dict(zip(uu, np.random.default_rng(100 + s).random(len(uu)) < 0.5))
        h = np.array([side[u] for u in ukey])
        for sd in (h, ~h):
            w = max(grid, key=lambda w_: g[w_][keep & sd].mean())
            reads.append(g[w][keep & ~sd].mean())
    bw = max(grid, key=lambda w_: g[w_][keep].mean())
    return np.mean(reads), sum(r > 0 for r in reads), bw, g[bw][keep].mean()


Lc, Le, Lt, Ld = (z['L_' + m].astype(np.float64) for m in ['click11', 'exp_rand', 'exp_train', 'deep20'])
print('random 0.2890 | base', round(nb[keep].mean(), 5))
print('t      : ' + '  '.join(f'{t:6.2f}' for t in TG))
for nm, a in [
    ('-L_click', -Lc),
    ('-L_exp_rand', -Le),
    ('ratio rand: L_exp-L_click', Le - Lc),
    ('ratio train: L_expT-L_click', Lt - Lc),
    ('deep: L_exp-L_deep', Le - Ld),
    ('prod prior: L_expR-L_expT', Le - Lt),
]:
    print(f'{nm:28s} ' + '  '.join(f'{nd(a[:, j]):.4f}' for j in range(len(TG))))
print(
    'cos(mean_click, c)',
    round(nd(z['cos_click11'].astype(float)), 4),
    '| cos(mean_exp, c)',
    round(nd(z['cos_exp_rand'].astype(float)), 4),
    '| cos diff',
    round(nd(z['cos_click11'].astype(float) - z['cos_exp_rand'].astype(float)), 4),
)
cands = {
    'ratio_all_t': sum(R.zf(Le[:, j] - Lc[:, j]) for j in range(len(TG))),
    'ratio_mid_t': sum(R.zf(Le[:, j] - Lc[:, j]) for j in range(2, 6)),
    'click_all_t': sum(R.zf(-Lc[:, j]) for j in range(len(TG))),
    'deep_all_t': sum(R.zf(Le[:, j] - Ld[:, j]) for j in range(len(TG))),
    'cos_click': z['cos_click11'].astype(float),
    'prodprior_all_t': sum(R.zf(Le[:, j] - Lt[:, j]) for j in range(len(TG))),
    'exp_all_t': sum(R.zf(-Le[:, j]) for j in range(len(TG))),
}
for k, s in cands.items():
    zs = R.zf(s)
    m, pos, bw, bg = honest(zs)
    print(
        f'{k:14s} alone {nd(s):.5f} | corr-with-base {np.corrcoef(zs, zb)[0, 1]:.3f} | blend in-sample w {bw} {bg:+.5f} | HONEST {m:+.5f} ({pos}/6)',
        flush=True,
    )
