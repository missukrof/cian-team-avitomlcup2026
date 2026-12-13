import numpy as np

P = "work/tmp/avito_claude/packed/train"
nc = np.minimum(np.load(f"{P}/n_cand.npy"), 384).astype(np.int64)
nh = np.maximum(np.load(f"{P}/n_hist.npy").astype(np.int64), 1)
n = len(nc)
B = 64
print(
    "n_hist pct", np.percentile(nh, [10, 25, 50, 75, 90, 99]).tolist(), "max", nh.max()
)
print("n_cand pct", np.percentile(nc, [10, 25, 50, 75, 90, 99]).tolist())
real = (nc + nh + 1).sum()


def cost(order, attn=False):
    tok = att = 0
    for s in range(0, n, B):
        b = order[s : s + B]
        L = nc[b].max() + nh[b].max() + 1
        tok += len(b) * L
        att += len(b) * L * L
    return tok, att


rng = np.random.default_rng(0)
order = rng.permutation(n)


def chunked(key):
    parts = []
    for s in range(0, n, B * 64):
        c = order[s : s + B * 64]
        parts.append(c[np.argsort(key[c], kind="stable")])
    return np.concatenate(parts)


ra = ((nc + nh + 1) ** 2).sum()
for name, o in [
    ("random", order),
    ("current: sort by n_cand", chunked(nc)),
    ("sort by n_cand+n_hist", chunked(nc + nh)),
    ("sort by n_hist then n_cand", chunked(nh * 1000 + nc)),
]:
    t, a = cost(o)
    print(
        f"{name:30s} token efficiency {real / t:.3f}  attention efficiency {ra / a:.3f}"
    )
