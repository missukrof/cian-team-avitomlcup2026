import numpy as np

P = "work/tmp/avito_claude/packed/train"
nc = np.minimum(np.load(f"{P}/n_cand.npy"), 384).astype(np.int64)
nh = np.maximum(np.load(f"{P}/n_hist.npy").astype(np.int64), 1)
n = len(nc)
B = 64
real = (nc + nh + 1).sum()
rng = np.random.default_rng(0)
order = rng.permutation(n)


def eff(o):
    t = 0
    for s in range(0, n, B):
        b = o[s : s + B]
        t += len(b) * (nc[b].max() + nh[b].max() + 1)
    return real / t


def chunked(chunk, keyf):
    parts = []
    for s in range(0, n, chunk):
        c = order[s : s + chunk]
        parts.append(c[keyf(c)])
    return np.concatenate(parts)


def two_level(chunk, group):
    # sort by n_cand, then inside consecutive groups of `group` feeds sort by n_hist
    def k(c):
        o = c[np.argsort(nc[c], kind="stable")]
        out = []
        for g in range(0, len(o), group):
            gg = o[g : g + group]
            out.append(gg[np.argsort(nh[gg], kind="stable")])
        return np.concatenate(out)

    parts = [k(order[s : s + chunk]) for s in range(0, n, chunk)]
    return np.concatenate(parts)


def grid(chunk, qc):
    def k(c):
        return np.lexsort((nc[c], nh[c] // 64, nc[c] // qc))

    return chunked(chunk, k)


print(
    "current (chunk 4096, n_cand)",
    round(eff(chunked(B * 64, lambda c: np.argsort(nc[c], kind="stable"))), 3),
)
print(
    "chunk 16384, n_cand",
    round(eff(chunked(B * 256, lambda c: np.argsort(nc[c], kind="stable"))), 3),
)
for ch in [B * 64, B * 256]:
    for g in [256, 512, 1024]:
        print(
            f"chunk {ch} n_cand then n_hist in groups of {g}",
            round(eff(two_level(ch, g)), 3),
        )
    for qc in [16, 32]:
        print(f"chunk {ch} grid n_cand//{qc}, n_hist//64", round(eff(grid(ch, qc)), 3))
