import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_final8 import Split, ROOT, np, moscow_day, ndcg_pessimistic_per_feed, json, zfeed
from scipy.optimize import minimize

v = Split('val')
out = ROOT / 'analysis/late6'
f = np.load(out / 'f6.npz')
prev = np.load(out / 'paired.npz')
for k in ('feed_id', 'item_id'):
    np.testing.assert_array_equal(f[k], v.keys[k].to_numpy())
idx = np.load(ROOT / 'r6_prelim_work/store/val/cand.npz')['eidx']
emb = np.memmap(ROOT / 'data/val/item_embeddings/data.memmap', mode='r', dtype='int8').reshape(-1, 128)
assert idx.max() < len(emb)
day = moscow_day(v.ts)
early = day < day.min() + 2
late = v.keep & ~early
np.testing.assert_array_equal(prev['feed_id'], v.fid[late])
assert len(np.unique(prev['cluster'])) == late.sum()
half = v.ts[late] < 1790240400
y = (v.y.numpy() > 0.5).astype(float)
n = np.add.reduceat(y, v.off[:-1]).astype(int)
idcg = np.cumsum(1 / np.log2(np.arange(n.max()) + 2))
tr = early & (n > 0)
row = tr[v.code]
lens = v.m[tr]
off = np.r_[0, np.cumsum(lens)[:-1]]
target = y[row] / np.repeat(idcg[n[tr] - 1], lens)
mass = np.add.reduceat(target, off)
regs = ['pub_k4', 'priv_k7']
xs = {}
for r in regs:
    z = zfeed(v.code, f[r])
    blocks = []
    for a, b in zip(v.off, v.off[1:]):
        e = emb[np.maximum(0, idx[a:b])].astype('f')
        e[idx[a:b] < 0] = 0
        e /= np.maximum(1, np.linalg.norm(e, axis=1, keepdims=True))
        cos = e @ e.T
        c = v.cat[a:b]
        same = c[:, None] == c
        np.fill_diagonal(same, False)
        p = v.f[a:b, 3]
        pack = same & (abs(p[:, None] - p) < 0.003)
        s = z[a:b]
        better = s[None, :] > s[:, None]
        features = [s] + [np.maximum(0, s - t) for t in (-1, 0, 1, 2)]
        for g in (same, pack, same & (cos > 0.85), same & (cos > 0.95), pack & (cos > 0.85)):
            count = np.log1p(g.sum(1))
            ahead = np.log1p((g & better).sum(1))
            features.extend([count, ahead, np.minimum(1, ahead * 2), count * np.clip(s, -2, 2) / 2])
        blocks.append(np.column_stack(features).astype('f'))
    xs[r] = np.concatenate(blocks)
    print('features', r, flush=True)
train = [xs[r][row].astype(float) for r in regs]


def obj(w):
    loss = 0.0
    grad = np.zeros_like(w)
    for X in train:
        s = X @ w
        s -= np.repeat(np.maximum.reduceat(s, off), lens)
        den = np.add.reduceat(np.exp(s), off)
        loss += mass @ np.log(den) - target @ s
        grad += X.T @ (np.exp(s) * np.repeat(mass / den, lens) - target)
    reg = np.r_[np.full(5, 2.0), np.full(len(w) - 5, 100.0)]
    return (loss + 0.5 * w @ (reg * w)) / len(mass), (grad + reg * w) / len(mass)


w = np.zeros(train[0].shape[1])
w[0] = 1
fit = minimize(obj, w, jac=True, method='L-BFGS-B', options={'maxiter': 250, 'ftol': 1e-11})
assert fit.success, fit.message
raw = {'feed_id': prev['feed_id'], 'weights': fit.x}
report = {}
for r, X in xs.items():
    s = X[:, :5] @ fit.x[:5] + 0.5 * (X[:, 5:] @ fit.x[5:])
    d = ndcg_pessimistic_per_feed(v.code, y, s)[late] - prev[r + '_base']
    raw[r] = d
    report[r] = {}
    for label, x in [('base', d), ('pack', d - prev[r + '_pack'])]:
        rng = np.random.default_rng(6282)
        draws = np.concatenate([x[rng.integers(len(x), size=(100, len(x)))].mean(1) for _ in range(100)])
        report[r][label] = dict(
            mean=x.mean(),
            first=x[half].mean(),
            second=x[~half].mean(),
            simultaneous95=np.quantile(draws, [0.025 / 4, 1 - 0.025 / 4]).tolist(),
        )
report['pass'] = all(min(q['first'], q['second'], q['simultaneous95'][0]) > 0 for r in regs for q in report[r].values())
np.savez_compressed(out / 'competition6.npz', **raw)
(out / 'competition6.json').write_text(json.dumps(report, indent=2))
