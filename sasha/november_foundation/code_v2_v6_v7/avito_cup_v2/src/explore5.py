import numpy as np
from cup import load_part, ndcg_flat

D = './tmp/cup2/data'
R = './tmp/cup2/runs'
v = load_part(D, 'val')
off = v['c_off']
y = np.asarray(v['c_target'])
n = len(off) - 1
M = np.diff(off)
H = np.diff(v['h_off'])
uid = v['user_id']
npos = np.add.reduceat(y.astype(np.int64), off[:-1])
rng = np.random.default_rng(0)
nd = {
    k: ndcg_flat(np.load(f'{R}/{r}/val_zs.npy'), y, off)
    for k, r in [('P2', 'P2_joint256_lm2'), ('R1', 'R1_dec256_lm4'), ('L1', 'L1_dec256_sm'), ('gb3', 'gb3_lm')]
}
nd['rand'] = ndcg_flat(rng.random(len(y)), y, off)


def tab(name, key, bins):
    print(f'--- by {name}')
    for lo, hi in bins:
        m = (key >= lo) & (key <= hi)
        if m.sum() == 0:
            continue
        print(
            f'{lo:>5}-{hi:<6} n={m.sum():5d} share={m.mean():.3f} '
            + ' '.join(f'{k}={a[m].mean():.4f}' for k, a in nd.items())
            + f' | lift P2/rand={nd["P2"][m].mean() / nd["rand"][m].mean():.3f} | contribution to mean P2={nd["P2"][m].sum() / n:.4f}'
        )


tab('M', M, [(5, 10), (11, 25), (26, 50), (51, 100), (101, 200), (201, 300)])
tab('H', H, [(0, 0), (1, 10), (11, 50), (51, 150), (151, 255), (256, 256)])
tab('npos', npos, [(1, 1), (2, 2), (3, 5), (6, 100)])
tab('user0', (uid == 0).astype(int), [(0, 0), (1, 1)])
day = (v['ts'].astype(np.int64) + 3 * 3600) // 86400
hour = ((v['ts'].astype(np.int64) + 3 * 3600) // 3600) % 24
tab('hour', hour, [(0, 5), (6, 11), (12, 17), (18, 23)])
# paired noise: std of per-feed diff between P2 and R1
d = nd['P2'] - nd['R1']
print('P2-R1 mean diff', d.mean(), 'se', d.std() / np.sqrt(n))
print('P2 se of mean', nd['P2'].std() / np.sqrt(n))
