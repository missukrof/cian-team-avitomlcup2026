import numpy as np


def use(sj):
    P = np.flatnonzero(sj.t > 0)
    pr = np.repeat(np.arange(len(P)), sj.cnt[sj.code[P]])
    rr = np.concatenate([np.arange(sj.start[sj.code[p]], sj.start[sj.code[p]] + sj.cnt[sj.code[p]]) for p in P])
    pp = P[pr]
    fp = sj.code[P]
    tie, cs, npos, n = sj.tie, sj.cs, sj.npos, sj.n

    def ndcg(x):
        a, b = x[rr], x[pp]
        ahead = (a > b) | ((a == b) & (tie[rr] < tie[pp]))
        return np.bincount(fp, 1 / np.log2(np.bincount(pr, ahead, minlength=len(P)) + 2), minlength=n) / cs[npos]

    x = sj.B['pub'] + 0.3 * sj.LAY
    for y in (x, np.round(x, 1)):
        assert np.allclose(sj.ndcg(y), ndcg(y), atol=1e-12, equal_nan=True), 'fast ndcg differs'
    return ndcg
