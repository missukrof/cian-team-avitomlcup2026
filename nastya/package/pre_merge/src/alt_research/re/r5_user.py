import numpy as np, polars as pl, sys, glob

sys.path.insert(0, 'analysis')
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HC = ['history__item_id__embedding_idx', 'history__event_type', 'history__event_source']


def load(p):
    v = pl.read_parquet(
        str(ROOT / f'data/{p}/impressions/*.parquet'),
        columns=['feed_id', 'timestamp', 'user_id', 'user_embedding'] + HC,
    ).sort('feed_id')
    E = np.fromfile(ROOT / f'data/{p}/item_embeddings/data.memmap', dtype=np.int8).reshape(-1, 128)
    return v, E


def phi(v, E):
    n = v.height
    H = v[HC[0]].list.len().to_numpy().astype(np.int64)
    rows = np.repeat(np.arange(n), H)
    off = np.r_[0, np.cumsum(H)[:-1]]
    k = np.arange(H.sum()) - off[rows]
    ei = v[HC[0]].explode().drop_nulls().to_numpy()
    ty = v[HC[1]].explode().drop_nulls().to_numpy()
    ok = ei >= 0
    X = E[np.maximum(ei, 0)].astype(np.float32) / 256 * ok[:, None]

    def agg(w):
        out = np.zeros((n, 128), np.float32)
        np.add.at(out, rows, X * w[:, None])
        nrm = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(nrm, 1e-6)

    fs = [
        agg(np.ones(len(k), np.float32)),
        agg((k < 5).astype(np.float32)),
        agg((k < 20).astype(np.float32)),
        agg((k < 64).astype(np.float32)),
        agg((0.9 ** np.minimum(k, 200)).astype(np.float32)),
        agg((0.97 ** np.minimum(k, 250)).astype(np.float32)),
        agg((ty == 1).astype(np.float32)),
        agg((ty != 1).astype(np.float32)),
        agg(((ty == 1) & (k < 20)).astype(np.float32)),
    ]
    U = (
        np.stack(v['user_embedding'].to_numpy()).astype(np.float32)
        if False
        else np.array(v['user_embedding'].to_list(), dtype=np.float32)
    )
    U /= np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-6)
    return np.concatenate(fs, 1), U, H


vv, Ev = load('val')
Xv, Uv, Hv = phi(vv, Ev)
vt, Et = load('test')
Xt, Ut, Ht = phi(vt, Et)

uid = vv['user_id'].to_numpy().astype(float)
nz = uid > 0
print(
    'val: corr(user_id, H) %.4f, corr(user_id, ts) %.4f | zero user_embedding share %.4f'
    % (
        np.corrcoef(uid[nz], Hv[nz])[0, 1],
        np.corrcoef(uid[nz], vv['timestamp'].to_numpy()[nz])[0, 1],
        (np.abs(Uv).sum(1) == 0).mean(),
    )
)

mt = Ht >= 5
A = Xt[mt]
lam = 1.0
W = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1], dtype=np.float32), A.T @ Ut[mt])
P = Xv @ W
mv = Hv >= 5
cosr = (P * Uv).sum(1) / np.maximum(np.linalg.norm(P, axis=1), 1e-6)
print(
    'ridge reconstruction of user_embedding from visible history (fit test -> val): median cos %.4f, q10 %.4f | R2 %.4f'
    % (
        np.median(cosr[mv]),
        np.quantile(cosr[mv], 0.1),
        1 - ((P[mv] - Uv[mv]) ** 2).sum() / ((Uv[mv] - Uv[mv].mean(0)) ** 2).sum(),
    )
)
for nm, sl in [('mean all', slice(0, 128)), ('decay 0.9', slice(512, 640))]:
    c = (Xv[:, sl] * Uv).sum(1)
    print(f'   cos(user_emb, {nm}) median {np.median(c[mv]):.4f}')

import p3_resid as R

e = R.e
fid = vv['feed_id'].to_numpy()
assert (fid == R.fid).all()
code = R.code
ce = Ev[np.maximum(e['eidx'].to_numpy(), 0)].astype(np.float32) / 256
Pn = P / np.maximum(np.linalg.norm(P, axis=1, keepdims=True), 1e-6)
res = Uv - Pn
resn = res / np.maximum(np.linalg.norm(res, axis=1, keepdims=True), 1e-6)
s_u = (ce * Uv[code]).sum(1)
s_p = (ce * Pn[code]).sum(1)
s_r = (ce * resn[code]).sum(1)


def feed_auc(x):
    df = pl.DataFrame({'c': code, 'x': x, 't': R.t}).with_columns(pl.col('x').rank().over('c').alias('rk'))
    g = (
        df.group_by('c')
        .agg(pl.len().alias('m'), pl.col('t').sum().alias('p'), (pl.col('rk') * pl.col('t')).sum().alias('sr'))
        .sort('c')
    )
    m, p, sr = g['m'].to_numpy(), g['p'].to_numpy(), g['sr'].to_numpy()
    ok = (p > 0) & (m > p) & R.keep & mv
    return ((sr - p * (p + 1) / 2) / (p * (m - p) + 1e-9))[ok].mean()


print(
    'within-feed AUC: cos(user_emb, cand) %.4f | cos(reconstruction, cand) %.4f | cos(residual, cand) %.4f | NDCG alone: %.4f / %.4f / %.4f'
    % (
        feed_auc(s_u),
        feed_auc(s_p),
        feed_auc(s_r),
        R.ndcg(s_u)[R.keep].mean(),
        R.ndcg(s_p)[R.keep].mean(),
        R.ndcg(s_r)[R.keep].mean(),
    )
)


def honest(x, grid=(0.02, 0.05, 0.1, 0.2, 0.3)):
    g = {w: R.ndcg(R.zb + w * x) - R.nb for w in grid}
    reads = []
    for s in range(3):
        uu = np.unique(R.ukey)
        side = dict(zip(uu, np.random.default_rng(100 + s).random(len(uu)) < 0.5))
        hh = np.array([side[u] for u in R.ukey])
        for sd in (hh, ~hh):
            w = max(grid, key=lambda w_: g[w_][R.keep & sd].mean())
            reads.append(g[w][R.keep & ~sd].mean())
    return np.mean(reads), sum(r > 0 for r in reads)


for nm, x in [('cos(residual,cand)', R.zf(s_r)), ('cos(user_emb,cand)', R.zf(s_u))]:
    m, pos = honest(x)
    print(f'layer over base: {nm:20s} HONEST {m:+.5f} ({pos}/6)', flush=True)

for lo, hi in [(5, 20), (20, 100), (100, 256), (256, 257)]:
    seg = (Hv >= lo) & (Hv < hi)
    df = pl.DataFrame({'c': code, 'x': s_r, 't': R.t}).with_columns(pl.col('x').rank().over('c').alias('rk'))
    g = (
        df.group_by('c')
        .agg(pl.len().alias('m'), pl.col('t').sum().alias('p'), (pl.col('rk') * pl.col('t')).sum().alias('sr'))
        .sort('c')
    )
    m, p, sr = g['m'].to_numpy(), g['p'].to_numpy(), g['sr'].to_numpy()
    ok = (p > 0) & (m > p) & R.keep & seg
    print(
        f'   H {lo}-{hi}: feeds {ok.sum()} residual AUC {((sr - p * (p + 1) / 2) / (p * (m - p) + 1e-9))[ok].mean():.4f}'
    )

tr = pl.read_parquet(
    sorted(glob.glob(str(ROOT / 'data/train/impressions/*.parquet')))[7], columns=['feed_id', 'pos', 'target']
)
tr = tr.with_columns(
    pl.col('pos').list.len().alias('M'),
    pl.col('pos').list.max().alias('mx'),
    pl.col('pos').list.eval(pl.element().filter(pl.element().is_in([0]) | True)).alias('p'),
)
x = tr.explode(['pos', 'target']).with_columns(
    (pl.col('pos') == pl.col('pos').max().over('feed_id')).alias('is_last'),
    (pl.col('pos').max().over('feed_id') - pl.col('pos')).alias('from_end'),
)
lastclick = (
    x.filter(pl.col('target') == 1)
    .group_by('feed_id')
    .agg(pl.col('from_end').min().alias('tail_after_last_click'), pl.len().alias('npos'))
)
q = lastclick['tail_after_last_click'].to_numpy()
print(
    'train sample: positions logged after the last click: share 0 %.3f, <=2 %.3f, <=5 %.3f, <=10 %.3f, median %d | feeds without click %.4f'
    % (
        (q == 0).mean(),
        (q <= 2).mean(),
        (q <= 5).mean(),
        (q <= 10).mean(),
        np.median(q),
        1 - lastclick.height / tr.height,
    )
)
gaps = tr.select(((pl.col('mx') + 1 - pl.col('M')) / (pl.col('mx') + 1)).alias('gs'))['gs'].to_numpy()
print(
    '   gap share per feed: mean %.4f median %.4f, feeds with no gaps %.3f'
    % (gaps.mean(), np.median(gaps), (gaps == 0).mean())
)
