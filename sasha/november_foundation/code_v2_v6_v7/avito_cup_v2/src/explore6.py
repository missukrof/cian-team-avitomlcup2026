import numpy as np
from cup import load_part, ndcg_flat

D = './tmp/cup2/data'
R = './tmp/cup2/runs'
v = load_part(D, 'val')
t = load_part(D, 'test')
off = v['c_off']
y = np.asarray(v['c_target'])
n = len(off) - 1
M = np.diff(off)
H = np.diff(v['h_off'])
nd = {
    k: ndcg_flat(np.load(f'{R}/{r}/val_zs.npy'), y, off)
    for k, r in [('P2', 'P2_joint256_lm2'), ('L1(h128)', 'L1_dec256_sm'), ('L2(h256)', 'L2_dec384_h256')]
}
for lo, hi in [(0, 64), (65, 128), (129, 200), (201, 255), (256, 256)]:
    m = (H >= lo) & (H <= hi)
    print(f'H {lo}-{hi} n={m.sum()} ' + ' '.join(f'{k}={a[m].mean():.4f}' for k, a in nd.items()))
# reweight val to test M distribution (and test early 30% by time)
tM = np.diff(t['c_off'])
tts = t['ts']
tH = np.diff(t['h_off'])
order = np.argsort(tts, kind='stable')
pub = np.zeros(len(tM), bool)
pub[order[: int(0.3 * len(tM))]] = True
bins = np.array([5, 8, 11, 16, 21, 31, 41, 51, 71, 91, 111, 131, 161, 191, 221, 251, 281, 301])


def hist(x):
    return np.histogram(x, bins)[0] / len(x)


hv = hist(M)
for name, mask in [('test all', np.ones(len(tM), bool)), ('test public(early30%)', pub), ('test private', ~pub)]:
    ht = hist(tM[mask])
    w = (ht / np.maximum(hv, 1e-9))[np.clip(np.digitize(M, bins) - 1, 0, len(bins) - 2)]
    print(
        name,
        'mean M',
        tM[mask].mean(),
        'mean H',
        tH[mask].mean(),
        '| P2 val reweighted to this M-dist:',
        (nd['P2'] * w).sum() / w.sum(),
        'vs val',
        nd['P2'].mean(),
    )
print('val mean M', M.mean(), 'mean H', H.mean())
import datetime as dt

print(
    'public time range',
    dt.datetime.utcfromtimestamp(int(tts[pub].min()) + 3 * 3600),
    dt.datetime.utcfromtimestamp(int(tts[pub].max()) + 3 * 3600),
)
