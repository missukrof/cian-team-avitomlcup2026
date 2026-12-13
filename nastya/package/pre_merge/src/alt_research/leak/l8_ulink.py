import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import polars as pl

from lib import load


def links_emb(D, thr):
    U = D['uemb'].astype(np.float32)
    nrm = np.linalg.norm(U, axis=1)
    ok = nrm > 0
    Un = U / np.maximum(nrm, 1e-6)[:, None]
    n = len(U)
    out = []
    for a in range(0, n, 2048):
        S = Un[a : a + 2048] @ Un.T
        ii, jj = np.nonzero(S >= thr)
        ii = ii + a
        m = (ii != jj) & ok[ii] & ok[jj]
        out.append(np.column_stack([ii[m], jj[m], S[ii[m] - a, jj[m]]]))
    return np.concatenate(out)


def links_rare(D, k, maxfreq=5):
    C = pl.DataFrame({'g': D['code'], 'it': D['item'].astype(np.int64)})
    fr = C.group_by('it').len().filter(pl.col('len') <= maxfreq)
    C = C.join(fr.select('it'), on='it')
    P = C.join(C, on='it', suffix='_b').filter(pl.col('g') != pl.col('g_b')).group_by(['g', 'g_b']).len()
    return P.filter(pl.col('len') >= k).select('g', 'g_b', 'len').to_numpy()


def evaluate(D, pairs, label, scoredmask=None):
    ts = D['ts'].astype(np.int64)
    uid = D['user_id']
    pairs = pairs[ts[pairs[:, 1].astype(int)] > ts[pairs[:, 0].astype(int)]]
    A = pairs[:, 0].astype(int)
    Bf = pairs[:, 1].astype(int)
    nrow = len(D['item'])
    inhist = np.zeros(nrow, bool)
    recand = np.zeros(nrow, bool)
    for a, b in zip(A, Bf):
        ca, cb = D['coff'][a], D['coff'][a + 1]
        items = D['item'][ca:cb]
        inhist[ca:cb] |= np.isin(items, D['h_item'][D['hoff'][b] : D['hoff'][b + 1]])
        recand[ca:cb] |= np.isin(items, D['item'][D['coff'][b] : D['coff'][b + 1]])
    diffu = uid[A] != uid[Bf]
    msg = f'{label}: A feeds {len(np.unique(A))} (diff uid {len(np.unique(A[diffu]))}, uid0 A {len(np.unique(A[uid[A] == 0]))})'
    if scoredmask is not None:
        msg += f', SCORED A {scoredmask[np.unique(A)].sum()} (diff-uid scored {scoredmask[np.unique(A[diffu])].sum()})'
    if 'tgt' in D:
        y = D['tgt']
        msg += f' | in-B-hist rows {inhist.sum()} CTR {y[inhist].mean() if inhist.any() else float("nan"):.3f} | re-cand rows {recand.sum()} CTR {y[recand].mean() if recand.any() else float("nan"):.4f}'

        ih2 = np.zeros(nrow, bool)
        rc2 = np.zeros(nrow, bool)
        for a, b in zip(A[diffu], Bf[diffu]):
            ca, cb = D['coff'][a], D['coff'][a + 1]
            items = D['item'][ca:cb]
            ih2[ca:cb] |= np.isin(items, D['h_item'][D['hoff'][b] : D['hoff'][b + 1]])
            rc2[ca:cb] |= np.isin(items, D['item'][D['coff'][b] : D['coff'][b + 1]])
        msg += f' || diff-uid: in-hist {ih2.sum()} CTR {y[ih2].mean() if ih2.any() else float("nan"):.3f}, re-cand {rc2.sum()} CTR {y[rc2].mean() if rc2.any() else float("nan"):.4f}'
    print(msg, flush=True)


V = load('val')
T = load('test')
tdf = pl.DataFrame({'i': np.arange(len(T['M'])), 'u': T['user_id'], 'ts': T['ts']})
sc = T['user_id'] == 0
sc[tdf.filter(pl.col('u') > 0).sort('ts').group_by('u').agg(pl.col('i').last())['i'].to_numpy()] = True
for thr in (0.999, 0.99, 0.97, 0.95):
    for nm, D, smask in (('val', V, None), ('test', T, sc)):
        evaluate(D, links_emb(D, thr), f'{nm} uemb cos>={thr}', smask)
for k in (2, 3, 5):
    for nm, D, smask in (('val', V, None), ('test', T, sc)):
        evaluate(D, links_rare(D, k), f'{nm} rare-cand shared>={k}', smask)
