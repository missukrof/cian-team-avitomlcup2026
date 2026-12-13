import sys

sys.path.insert(0, 're')
from pathlib import Path
import numpy as np
import polars as pl
import lightgbm as lgb
import r66lib as L

OUT = Path(L.WORK)
OUT.mkdir(parents=True, exist_ok=True)
LOG = OUT / 'r68.log'
log = lambda *a: L.say(*a, fh=LOG)
FN = [
    'd_f1',
    'd_f2',
    'd_f3',
    'd_f4',
    'd_f5',
    'd_f5miss',
    'd_cu',
    'd_hmax',
    'd_hmax8',
    's_cos',
    's_adf4',
    's_samecat',
    's_logM',
]


NEAR_DUP_COS = 0.98
ANTISYM_SIGN = np.array([-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)


def build_near_dup_pairs(V, ok, f, cu, Hv, H8, cat, M):
    m = len(ok)
    iu, ju = np.triu_indices(m, k=1)
    valid = ok[iu] & ok[ju]
    if not valid.any():
        return None
    iu, ju = iu[valid], ju[valid]
    cos_u = np.sum(V[iu] * V[ju], axis=1)
    hit = cos_u > NEAR_DUP_COS
    if not hit.any():
        return None
    iu, ju, cos_u = iu[hit], ju[hit], cos_u[hit]
    a = np.concatenate((iu, ju))
    b = np.concatenate((ju, iu))
    s_ab = np.concatenate((cos_u, cos_u))
    ord_p = np.lexsort((b, a))
    a, b, s_ab = a[ord_p], b[ord_p], s_ab[ord_p]

    active = np.unique(np.concatenate((iu, ju)))
    hm = np.zeros(m, dtype=np.float64)
    h8 = np.zeros(m, dtype=np.float64)
    if Hv is not None and len(Hv):
        hm[active] = np.max(V[active] @ Hv.T, axis=1)
        h8[active] = np.max(V[active] @ H8.T, axis=1)

    df = f[a] - f[b]
    f5_zero_diff = (f[a, 4] == 0).astype(np.float64) - (f[b, 4] == 0).astype(np.float64)
    X = np.column_stack(
        (
            df[:, 0],
            df[:, 1],
            df[:, 2],
            df[:, 3],
            df[:, 4],
            f5_zero_diff,
            cu[a] - cu[b],
            hm[a] - hm[b],
            h8[a] - h8[b],
            s_ab,
            np.abs(df[:, 3]),
            (cat[a] == cat[b]).astype(np.float64),
            np.full(len(a), np.log(M)),
        )
    )
    return a, b, X, hm


def scan(st, T, feeds, want_all_pairs):
    """feeds: indices into the store -> list of (feed index, a, b, X, hm)"""
    out = []
    he_all, hoff = st['h_eidx'], st['h_off_']
    for i in feeds:
        lo, hi = st['c_off'][i], st['c_off'][i + 1]
        e = st['eidx'][lo:hi]
        ok = e >= 0
        if ok.sum() < 2:
            continue
        V = L.gather_unit(T, e)
        u = L.unit(st['uemb'][i].astype(np.float32))
        cu = V @ u
        he = he_all[hoff[i] : hoff[i + 1]]
        he = he[he >= 0]
        Hv = L.gather_unit(T, he) if len(he) else None
        H8 = Hv[:8] if Hv is not None else None
        r = build_near_dup_pairs(V, ok, st['f'][lo:hi], cu, Hv, H8, st['cat'][lo:hi], hi - lo)
        if r is None:
            continue
        a, b, X, hm = r
        if not want_all_pairs:
            y = st['tgt'][lo:hi]
            m = y[a] != y[b]
            if not m.any():
                continue
            a, b, X = a[m], b[m], X[m]
        out.append((i, a, b, X, hm))
    return out


rp = np.load(f'{L.A}/code5/ln/assets/rand_p.npz')
rp_ = pl.DataFrame({'feed_id': rp['feed_id'].astype(np.int64), 'p': rp['p']})
T = np.asarray(L.table('train'))
log(f'train table in memory {T.shape}')
XS, YS, GS, n_feeds, n_tw_rows = [], [], [], 0, 0
for tag in L.TAGS:
    st = L.load_store(tag, hist=True)
    p = (
        pl.DataFrame({'feed_id': st['feed_id']})
        .with_row_index('r')
        .join(rp_, on='feed_id', how='left')
        .sort('r')['p']
        .fill_null(0)
        .to_numpy()
    )
    feeds = np.flatnonzero((p > 0.5) & (st['M'] >= 20))
    res = scan(st, T, feeds, want_all_pairs=False)
    for i, a, b, X, _ in res:
        lo = st['c_off'][i]
        XS.append(X)
        YS.append(st['tgt'][lo + a].astype(float))
        GS.append(np.full(len(a), st['feed_id'][i]))
    n_feeds += len(feeds)
    log(f'{tag}: random-order feeds {len(feeds)}, feeds with an informative twin pair {len(res)}')
    del st
del T
X = np.concatenate(XS)
Y = np.concatenate(YS)
G = np.concatenate(GS)
with np.errstate(over='ignore'):
    hold = ((G.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(40)) % np.uint64(5) == 0
log(
    f'ordered informative pairs {len(Y)} (both orders), feeds {len(np.unique(G))} of {n_feeds}; held-out {hold.mean():.3f}'
)


def binary_roc_auc(score, yy):
    from scipy.stats import rankdata

    ranks = rankdata(score, method='ordinal').astype(np.float64)
    pos = yy > 0
    n_pos = float(pos.sum())
    n_neg = float((~pos).sum())
    return float((ranks[pos].sum() - n_pos * (n_pos + 1.0) * 0.5) / (n_pos * n_neg))


params = dict(
    objective='binary',
    learning_rate=0.05,
    num_leaves=31,
    min_data_in_leaf=200,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=10.0,
    verbose=-1,
    num_threads=24,
    seed=7,
)
dtr = lgb.Dataset(X[~hold], Y[~hold], feature_name=FN)
dva = lgb.Dataset(X[hold], Y[hold], reference=dtr)
mdl = lgb.train(params, dtr, 2000, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])


def antisym_margin(Xp):
    return 0.5 * (mdl.predict(Xp, raw_score=True) - mdl.predict(Xp * ANTISYM_SIGN, raw_score=True))


g_h = antisym_margin(X[hold])
log(
    f'pair model: {mdl.best_iteration} trees; held-out train pair AUC {binary_roc_auc(g_h, Y[hold]):.4f} | max history cos alone '
    f'{binary_roc_auc(X[hold, 7], Y[hold]):.4f} | cos to user {binary_roc_auc(X[hold, 6], Y[hold]):.4f} | f1 {binary_roc_auc(X[hold, 0], Y[hold]):.4f} | f5 {binary_roc_auc(X[hold, 4], Y[hold]):.4f}'
)
imp = mdl.feature_importance('gain')
log('gain: ' + ', '.join(f'{a} {b / imp.sum():.3f}' for a, b in sorted(zip(FN, imp), key=lambda x: -x[1])))


J = L.Judge(log)
sj = J.sj
v = L.load_store('val', hist=True)
TV = np.asarray(L.table('val'))
res = scan(v, TV, np.arange(len(v['feed_id'])), want_all_pairs=True)
adj = np.zeros(len(v['item']))
pa, pb, pg = [], [], []
for i, a, b, Xp, _ in res:
    lo = v['c_off'][i]
    g = antisym_margin(Xp)
    np.add.at(adj, lo + a, g)
    cnt = np.bincount(a, minlength=v['M'][i])
    adj[lo : lo + v['M'][i]] /= np.maximum(cnt, 1)
    pa.append(lo + a)
    pb.append(lo + b)
    pg.append(g)
pa, pb, pg = np.concatenate(pa), np.concatenate(pb), np.concatenate(pg)
log(f'val: rows with a near-dup {np.mean(adj != 0):.4f}, ordered pairs {len(pa)}')
al = J.align(v['feed_id'][v['code']], v['item'], {'adj': adj, 'row': np.arange(len(v['item']), dtype=float)})
ADJ = al['adj']
assert np.isfinite(ADJ).all()

row2j = np.empty(len(v['item']), np.int64)
row2j[al['row'].astype(np.int64)] = np.arange(len(ADJ))
ya, yb = v['tgt'][pa], v['tgt'][pb]
m = ya != yb
z10 = J.Z10['fresh']
log(
    f'val informative near-dup pairs {m.sum()}: AUC pair {binary_roc_auc(pg[m], ya[m]):.4f} | alt10 {binary_roc_auc(z10[row2j[pa[m]]] - z10[row2j[pb[m]]], ya[m]):.4f} | '
    f'alt10 + pair {binary_roc_auc(z10[row2j[pa[m]]] - z10[row2j[pb[m]]] + pg[m], ya[m]):.4f}'
)
sc = {f'pair@{lam}': {rg: J.Z10[rg] + lam * ADJ for rg in sj.RG} for lam in (0.1, 0.2, 0.3, 0.5, 0.75, 1.0)}
J.run('TWINS', sc, OUT / 'r68.json')
log('R68 DONE')
