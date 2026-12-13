import os
import time
from pathlib import Path
import numpy as np

t0 = time.time()


def log(m):
    print(f'[{time.time() - t0:5.1f}s] {m}', flush=True)


C3 = Path(os.environ['CUP3_DATA_DIR'])


def load(split):
    D = C3 / split
    M = np.load(D / 'c_len.npy').astype(np.int64)
    ce = np.load(D / 'c_eidx.npy').astype(np.int64)
    ci = np.load(D / 'c_item.npy').astype(np.int64)
    he = np.load(D / 'h_eidx.npy').astype(np.int64)
    hl = np.load(D / 'h_len.npy').astype(np.int64)
    y = np.load(D / 'c_y.npy') if (D / 'c_y.npy').exists() else None
    return M, ce, ci, he, hl, y


for split in ['val', 'test']:
    M, ce, ci, he, hl, y = load(split)
    NF = len(M)
    N = len(ce)
    st = np.zeros(NF + 1, np.int64)
    st[1:] = np.cumsum(M)
    fid = np.repeat(np.arange(NF), M)
    log(
        f'--- {split}: feeds={NF:,} rows={N:,} | c_eidx min={ce.min()} max={ce.max()} | h_eidx min={he[he >= 0].min() if (he >= 0).any() else -1} max={he.max()}'
    )

    valid = ce >= 0
    print(f'  share c_eidx == -1: {100 * (~valid).mean():.3f}%')

    o = np.lexsort((ce, fid))
    rank = np.empty(N, np.int64)
    rank[o] = np.arange(N) - st[fid[o]]
    relr = rank / np.maximum(M[fid] - 1, 1)

    mn = np.minimum.reduceat(ce, st[:-1])
    mx = np.maximum.reduceat(ce, st[:-1])
    contig = mx - mn + 1 == M
    print(
        f'  feeds whose c_eidx form a contiguous block of size M: {100 * contig.mean():.2f}% | median span/M = {np.median((mx - mn + 1) / M):.2f}'
    )

    print(f'  corr(feed index, min c_eidx) = {np.corrcoef(np.arange(NF), mn)[0, 1]:+.4f}')

    if y is not None:
        y = (y > 0.5).astype(np.float64)
        print(f'  corr(rel_rank_of_eidx, y) = {np.corrcoef(relr, y)[0, 1]:+.5f}')
        for lo, hi in [(0, 0.05), (0.05, 0.1), (0.1, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 0.95), (0.95, 1.01)]:
            m = (relr >= lo) & (relr < hi)
            print(f'    rel_rank in [{lo:.2f},{hi:.2f}) n={m.sum():>8,} CTR={100 * y[m].mean():.3f}%')
        for k in range(6):
            m = rank == k
            print(f'    abs rank {k}: n={m.sum():,} CTR={100 * y[m].mean():.3f}%')

        def ndcg_by(score):
            tot = 0.0
            cnt = 0
            oo = np.lexsort((-score, fid))
            ys = y[oo]
            ff = fid[oo]
            pos_in = np.arange(N) - st[ff]
            disc = 1 / np.log2(pos_in + 2)
            dcg = np.bincount(ff, weights=ys * disc, minlength=NF)
            npos = np.bincount(fid, weights=y, minlength=NF).astype(int)
            cum = np.concatenate([[0], np.cumsum(1 / np.log2(np.arange(300) + 2))])
            idcg = cum[npos]
            ok = npos > 0
            return (dcg[ok] / idcg[ok]).mean()

        print(
            f'  NDCG rank by -eidx (low first): {ndcg_by(-ce.astype(float)):.5f} | by +eidx: {ndcg_by(ce.astype(float)):.5f} | random: {ndcg_by(np.random.default_rng(0).random(N)):.5f}'
        )
log('DONE')
