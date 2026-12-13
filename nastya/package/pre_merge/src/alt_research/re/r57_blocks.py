import os
import glob
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import polars as pl
import torch

D = os.environ.get('AVITO_RAW', 'data/competition')
TRAIN_ITEMS = os.path.join(os.environ.get('WORK_ROOT', '.'), 'r55_work/train_items.parquet')
CUT = {'fresh': 1 << 30, 'k4': 20712, 'k7': 20709}
RG = tuple(CUT)
PUB_TS = 1790497920
AGE_PROX_TOL = 0.003
KEY = [
    'cos_user',
    'h_max',
    'h_newest',
    'h_max8',
    'f1_z',
    'f2_z',
    'f3_z',
    'f4_z',
    'f5_z',
    'cat_share',
    'expo_z0',
    'nd_max',
]
T0 = time.time()


def log(*a):
    print(f'[{time.time() - T0:7.0f}s]', *a, flush=True)


def open_emb_memmap(part):
    emb_dir = Path(D) / part / 'item_embeddings'
    with (emb_dir / 'data.meta').open('r', encoding='utf-8') as fh:
        shape = tuple(json.load(fh)['shape'])
    return np.memmap(str(emb_dir / 'data.memmap'), dtype=np.int8, mode='r', shape=shape)


def unit(x):
    x = np.asarray(x, np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)


def gather_unit(mm, idx):
    """unit vectors of the table rows idx (any order; -1 -> zero vector)"""
    idx = np.asarray(idx, np.int64)
    out = np.zeros((len(idx), 128), np.float32)
    ok = idx >= 0
    if ok.any():
        u, inv = np.unique(idx[ok], return_inverse=True)
        out[ok] = unit(mm[u])[inv]
    return out


def rowdot(a, b, chunk=400_000):
    out = np.empty(len(a), np.float32)
    for s in range(0, len(a), chunk):
        out[s : s + chunk] = np.einsum('ij,ij->i', a[s : s + chunk], b[s : s + chunk])
    return out


def read(part, cols):
    return pl.concat([pl.read_parquet(f, columns=cols) for f in sorted(glob.glob(f'{D}/{part}/impressions/*.parquet'))])


def grp_rank(G, x):
    """Centered mid-rank share within group G (self included); 0 without group mates."""
    deg = G.sum(axis=1)
    lt = (G & (x[None, :] < x[:, None])).sum(axis=1)
    le = (G & (x[None, :] <= x[:, None])).sum(axis=1)
    mid_below = 0.5 * (lt + le)
    return np.where(deg > 0, (mid_below + 0.5) / (deg + 1.0) - 0.5, 0.0)


def grp_gap(G, x):
    """Best group mate minus self; 0 without group mates."""
    masked = np.where(G, x[None, :], np.nan)
    has_mate = G.any(axis=1)
    best = np.where(has_mate, np.nanmax(np.where(has_mate[:, None], masked, 0.0), axis=1), x)
    return np.where(has_mate, best - x, 0.0)


def scan_train(args):
    f, upath = args
    users = pl.Series('u', np.load(upath))
    d = pl.read_parquet(
        f,
        columns=[
            'timestamp',
            'user_id',
            'item_id',
            'target',
            'pos',
            'history__item_id',
            'history__item_id__embedding_idx',
        ],
    )
    d = d.filter(pl.col('user_id').cast(pl.Int64).is_in(users)).with_columns(
        ((pl.col('timestamp').cast(pl.Int64) + 10800) // 86400).alias('day'),
        pl.col('user_id').cast(pl.Int64).alias('uid'),
        pl.col('timestamp').cast(pl.Int64).alias('ts'),
    )
    if d.height == 0:
        return None, None
    c = d.select('uid', 'day', 'ts', 'item_id', 'target', 'pos').explode(['item_id', 'target', 'pos'])
    s = c.group_by('uid', pl.col('item_id').cast(pl.Int64).alias('it'), 'day').agg(
        pl.len().alias('n'),
        pl.col('target').cast(pl.Int32).sum().alias('clk'),
        pl.col('pos').cast(pl.Int32).min().alias('minpos'),
        pl.col('ts').max().alias('lastts'),
    )
    h = (
        d.select('uid', 'day', 'history__item_id', 'history__item_id__embedding_idx')
        .explode(['history__item_id', 'history__item_id__embedding_idx'])
        .drop_nulls('history__item_id')
    )
    h = h.group_by('uid', pl.col('history__item_id').cast(pl.Int64).alias('it'), 'day').agg(
        pl.len().alias('nev'), pl.col('history__item_id__embedding_idx').cast(pl.Int64).max().alias('e')
    )
    return s, h


def main():
    FEATS, W = Path(sys.argv[1]), Path(sys.argv[2])
    QUICK = len(sys.argv) > 3 and sys.argv[3] == 'quick'
    W.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(16)

    cols = [
        'feed_id',
        'timestamp',
        'user_id',
        'item_id',
        'item_id__embedding_idx',
        'category_id',
        'f1',
        'f2',
        'f4',
        'f5',
        'target',
        'user_embedding',
        'history__item_id',
        'history__item_id__embedding_idx',
    ]
    v = read('val', cols).with_columns(
        pl.col('history__item_id').list.eval(pl.element().fill_null(0)),
        pl.col('history__item_id__embedding_idx').list.eval(pl.element().fill_null(-1)),
    )
    nf = v.height
    Mv = v['item_id'].list.len().to_numpy().astype(np.int64)
    stv = np.r_[0, np.cumsum(Mv)[:-1]]
    N = int(Mv.sum())
    code = np.repeat(np.arange(nf), Mv)
    fidv = v['feed_id'].cast(pl.Int64).to_numpy()
    uidv = v['user_id'].cast(pl.Int64).to_numpy()
    tsv = v['timestamp'].cast(pl.Int64).to_numpy()
    lc = ['item_id', 'item_id__embedding_idx', 'category_id', 'f1', 'f2', 'f4', 'f5', 'target']
    cand = v.select(*lc).explode(lc)
    it = cand['item_id'].cast(pl.Int64).to_numpy()
    ce = cand['item_id__embedding_idx'].cast(pl.Int64).fill_null(-1).to_numpy()
    cat = cand['category_id'].cast(pl.Int32).fill_null(0).to_numpy()
    f1, f2, f4, f5 = (cand[c].cast(pl.Float64).fill_null(float('nan')).to_numpy() for c in ('f1', 'f2', 'f4', 'f5'))
    y_p = cand['target'].cast(pl.Float64).fill_null(0).to_numpy()
    assert len(it) == N
    his = v['history__item_id'].to_list()
    hes = v['history__item_id__embedding_idx'].to_list()
    ue = unit(np.array(v['user_embedding'].to_list(), np.float32))
    log(f'val: {nf} feeds, {N} rows, named users {len(np.unique(uidv[uidv > 0]))}')

    TV = np.asarray(open_emb_memmap('val'))
    Vc = gather_unit(TV, ce)
    cu = rowdot(Vc, ue[code])
    cu[ce < 0] = 0

    ti = pl.read_parquet(TRAIN_ITEMS).select(
        pl.col('it').cast(pl.Int64), pl.col('t0').cast(pl.Int64), pl.col('e').cast(pl.Int64)
    )
    j = pl.DataFrame({'it': it}).with_row_index('r').join(ti, on='it', how='left').sort('r')
    etr = j['e'].fill_null(-1).to_numpy()
    t0day = (j['t0'].fill_null(1 << 40).to_numpy() + 10800) // 86400
    TT = open_emb_memmap('train')
    Vt = gather_unit(TT, etr)
    log(f'D: val rows whose item has a train vector {np.mean(etr >= 0):.4f}')

    hm = np.zeros(N, np.float32)
    hm_old = np.zeros(N, np.float32)
    A = np.zeros((N, 13), np.float32)
    Anames = [
        'a_tw_n',
        'a_slot_n',
        'a_f4c_n',
        'a_tw_r_f1',
        'a_tw_r_f2',
        'a_tw_r_f5',
        'a_tw_r_h',
        'a_tw_r_u',
        'a_tw_gap_h',
        'a_tw_gap_f1',
        'a_slot_r_f1',
        'a_f4c_r_f1',
        'a_f4c_r_h',
    ]
    nz = lambda x: np.nan_to_num(x, nan=0.0)
    pairs_tw = pairs_slot = 0
    win = []
    for i in range(nf):
        a, b = stv[i], stv[i] + Mv[i]
        V = Vc[a:b]
        ok = ce[a:b] >= 0
        he = np.asarray(hes[i] if hes[i] is not None else [], np.int64)
        he = he[he >= 0]
        if len(he):
            Hv = unit(TV[he])
            hm[a:b] = np.where(ok, (V @ Hv.T).max(1), 0)
            hm_old[a:b] = np.where(etr[a:b] >= 0, (Vt[a:b] @ Hv.T).max(1), 0)
        okp = ok[:, None] & ok[None, :]
        np.fill_diagonal(okp, False)
        tw = ((V @ V.T) > 0.98) & okp
        ff4 = f4[a:b]
        same4 = np.abs(ff4[:, None] - ff4[None, :]) <= AGE_PROX_TOL
        np.fill_diagonal(same4, False)
        c4 = same4 & (cat[a:b][:, None] == cat[a:b][None, :])
        slot = tw & same4
        pairs_tw += tw.sum()
        pairs_slot += slot.sum()
        x1, x2, x5, xh, xu = (
            nz(f1[a:b]),
            nz(f2[a:b]),
            nz(f5[a:b]),
            hm[a:b].astype(np.float64),
            cu[a:b].astype(np.float64),
        )
        A[a:b] = np.stack(
            [
                np.log1p(tw.sum(1)),
                np.log1p(slot.sum(1)),
                np.log1p(c4.sum(1)),
                grp_rank(tw, x1),
                grp_rank(tw, x2),
                grp_rank(tw, x5),
                grp_rank(tw, xh),
                grp_rank(tw, xu),
                grp_gap(tw, xh),
                grp_gap(tw, x1),
                grp_rank(slot, x1),
                grp_rank(c4, x1),
                grp_rank(c4, xh),
            ],
            1,
        )
        yy = y_p[a:b]
        if yy.any():
            for p in np.flatnonzero(yy > 0):
                for q in np.flatnonzero(tw[p] & (yy == 0)):
                    win.append(float(xh[p] > xh[q]) + 0.5 * float(xh[p] == xh[q]))
    log(
        f'A: rows with a twin (cos > 0.98) {np.mean(A[:, 0] > 0):.4f}, with a same-f4 twin {np.mean(A[:, 1] > 0):.4f}, same f4 + category '
        f'{np.mean(A[:, 2] > 0):.4f}; twin pairs with the same f4 {pairs_slot / max(pairs_tw, 1):.4f}; positive above its negative twin by '
        f'history cos {np.mean(win) if win else float("nan"):.3f} ({len(win)} pairs)'
    )

    cosd = rowdot(Vc, Vt)
    cu_old = rowdot(Vt, ue[code])
    Dn = ['d_drift', 'd_changed', 'd_hgap', 'd_ugap']
    Dr = {}
    for r, cut in CUT.items():
        val_ = (etr >= 0) & (ce >= 0) & (t0day < cut)
        Dr[r] = np.stack(
            [(1 - cosd) * val_, (cosd < 0.995) * val_, (hm_old - hm) * val_, (cu_old - cu) * val_], 1
        ).astype(np.float32)
    chg = Dr['fresh'][:, 1] > 0
    log(
        f'D: val rows changed (cos < 0.995) {chg.mean():.4f}; CTR changed {y_p[chg].mean() if chg.any() else 0:.4f} vs rest '
        f'{y_p[~chg].mean():.4f}; median cos of changed {np.median(cosd[chg]) if chg.any() else 1:.4f}'
    )
    del Vt

    t = read('test', ['feed_id', 'timestamp', 'user_id', 'item_id', 'item_id__embedding_idx'])
    Mt = t['item_id'].list.len().to_numpy().astype(np.int64)
    tcode = np.repeat(np.arange(t.height), Mt)
    tuid = t['user_id'].cast(pl.Int64).to_numpy()
    tpub = (t['timestamp'].cast(pl.Int64).to_numpy() <= PUB_TS)[tcode]
    tc = t.select('item_id', 'item_id__embedding_idx').explode(['item_id', 'item_id__embedding_idx'])
    tit = tc['item_id'].cast(pl.Int64).to_numpy()
    tce = tc['item_id__embedding_idx'].cast(pl.Int64).fill_null(-1).to_numpy()
    jt = pl.DataFrame({'it': tit}).with_row_index('r').join(ti, on='it', how='left').sort('r')
    tetr = jt['e'].fill_null(-1).to_numpy()
    TE = open_emb_memmap('test')
    tchg = np.zeros(len(tit), bool)
    for s in range(0, len(tit), 500_000):
        sl = slice(s, s + 500_000)
        c_ = rowdot(gather_unit(TE, tce[sl]), gather_unit(TT, tetr[sl]))
        tchg[sl] = (c_ < 0.995) & (tetr[sl] >= 0) & (tce[sl] >= 0)
    log(
        f'D fidelity: changed rows val {chg.mean():.4f} | test Public {tchg[tpub].mean():.4f} Private {tchg[~tpub].mean():.4f}'
    )
    D_fid = all(0.5 <= tchg[m].mean() / max(chg.mean(), 1e-9) <= 2 for m in (tpub, ~tpub))

    users = np.unique(np.r_[uidv[uidv > 0], tuid[tuid > 0]])
    np.save(W / 'users.npy', users)
    sp, hp = W / ('shows_q.parquet' if QUICK else 'shows.parquet'), W / ('hist_q.parquet' if QUICK else 'hist.parquet')
    if not (sp.exists() and hp.exists()):
        files = sorted(glob.glob(f'{D}/train/impressions/*.parquet'))
        if QUICK:
            files = files[::32]
        with get_context('spawn').Pool(20) as pool:
            res = pool.map(scan_train, [(f, str(W / 'users.npy')) for f in files], chunksize=2)
        pl.concat([r[0] for r in res if r[0] is not None]).write_parquet(sp)
        pl.concat([r[1] for r in res if r[1] is not None]).write_parquet(hp)
        del res
    shows, hist = pl.read_parquet(sp), pl.read_parquet(hp)
    log(f'B: train rows of val/test users: shows {shows.height}, history (user, item, day) {hist.height}')
    vrows = pl.DataFrame({'r': np.arange(N), 'uid': np.where(uidv[code] > 0, uidv[code], -1), 'it': it})

    hv = hist.filter((pl.col('e') >= 0) & pl.col('uid').is_in(pl.Series(np.unique(uidv[uidv > 0]))))
    E_all = np.unique(hv['e'].to_numpy())
    U_all = gather_unit(TT, E_all)
    Bn = ['b_shown', 'b_clk', 'b_pos', 'b_gap', 'b_oldhist', 'b_rest_max', 'b_rest_gap']
    Br = {}
    for r, cut in CUT.items():
        s = (
            shows.filter(pl.col('day') < cut)
            .group_by('uid', 'it')
            .agg(pl.col('n').sum(), pl.col('clk').sum(), pl.col('minpos').min(), pl.col('lastts').max())
        )
        h = hist.filter(pl.col('day') < cut).group_by('uid', 'it').agg(pl.col('nev').sum())
        jj = vrows.join(s, on=['uid', 'it'], how='left').join(h, on=['uid', 'it'], how='left').sort('r')
        n_ = jj['n'].fill_null(0).to_numpy().astype(np.float64)
        clk = jj['clk'].fill_null(0).to_numpy()
        mp = jj['minpos'].fill_null(10_000).to_numpy().astype(np.float64)
        lt = jj['lastts'].fill_null(0).to_numpy()
        nev = jj['nev'].fill_null(0).to_numpy().astype(np.float64)
        sh = n_ > 0
        b_gap = np.where(sh, 1.0 / (1.0 + np.maximum(tsv[code] - lt, 0) / 86400.0), 0.0)
        rmax = np.zeros(N, np.float32)
        hr = hv.filter(pl.col('day') < cut).group_by('uid', 'it').agg(pl.col('e').max()).sort('uid')
        hu, hit, he_ = hr['uid'].to_numpy(), hr['it'].to_numpy(), hr['e'].to_numpy()
        nrest = 0
        for i in np.flatnonzero(uidv > 0):
            lo, hi = np.searchsorted(hu, uidv[i], 'left'), np.searchsorted(hu, uidv[i], 'right')
            if hi == lo:
                continue
            keep = ~np.isin(hit[lo:hi], np.asarray(his[i] if his[i] is not None else [], np.int64))
            if not keep.any():
                continue
            R = U_all[np.searchsorted(E_all, he_[lo:hi][keep])]
            a, b = stv[i], stv[i] + Mv[i]
            rmax[a:b] = np.where(ce[a:b] >= 0, (Vc[a:b] @ R.T).max(1), 0)
            nrest += 1
        Br[r] = np.stack(
            [
                np.log1p(n_),
                (clk > 0).astype(np.float64),
                np.where(sh, 1.0 / (1.0 + mp / 10.0), 0.0),
                b_gap,
                np.log1p(nev),
                rmax,
                np.maximum(rmax - hm, 0),
            ],
            1,
        ).astype(np.float32)
        if r == 'fresh':
            oh = nev > 0
            g = (rmax - hm) > 0
            log(
                f'B fresh: rows shown before {sh.mean():.4f} (CTR {y_p[sh].mean() if sh.any() else 0:.4f}, of them clicked before '
                f'{np.mean(clk[sh] > 0) if sh.any() else 0:.4f}) | in old history {oh.mean():.4f} (CTR {y_p[oh].mean() if oh.any() else 0:.4f}) | '
                f'feeds with dropped-out events {nrest}, rows closer to them than to the visible history {g.mean():.4f} '
                f'(CTR {y_p[g].mean() if g.any() else 0:.4f}) | all rows CTR {y_p.mean():.4f}'
            )

    tk = pl.DataFrame({'uid': np.where(tuid[tcode] > 0, tuid[tcode], -1), 'it': tit}).with_row_index('r')
    s_all = shows.group_by('uid', 'it').agg(pl.col('n').sum())
    h_all = hist.group_by('uid', 'it').agg(pl.col('nev').sum())
    vsh = (
        pl.DataFrame({'uid': np.where(uidv[code] > 0, uidv[code], -1), 'it': it})
        .filter(pl.col('uid') > 0)
        .unique()
        .with_columns(pl.lit(1).alias('vs'))
    )
    vh = (
        pl.DataFrame({'uid': uidv, 'it': v['history__item_id']})
        .explode('it')
        .drop_nulls('it')
        .with_columns(pl.col('it').cast(pl.Int64))
        .filter(pl.col('uid') > 0)
        .unique()
        .with_columns(pl.lit(1).alias('vh'))
    )
    jt = (
        tk.join(s_all, on=['uid', 'it'], how='left')
        .join(h_all, on=['uid', 'it'], how='left')
        .join(vsh, on=['uid', 'it'], how='left')
        .join(vh, on=['uid', 'it'], how='left')
        .sort('r')
    )
    t_sh = jt['n'].is_not_null().to_numpy()
    t_oh = jt['nev'].is_not_null().to_numpy()
    t_sh2 = t_sh | jt['vs'].is_not_null().to_numpy()
    t_oh2 = t_oh | jt['vh'].is_not_null().to_numpy()
    v_sh, v_oh = Br['fresh'][:, 0] > 0, Br['fresh'][:, 4] > 0
    for nm, vv, a1, a2 in (('shown before', v_sh, t_sh, t_sh2), ('in old history', v_oh, t_oh, t_oh2)):
        log(
            f'B fidelity {nm}: val {vv.mean():.4f} | test train-only Public {a1[tpub].mean():.4f} Private {a1[~tpub].mean():.4f} | '
            f'test train+val Public {a2[tpub].mean():.4f} Private {a2[~tpub].mean():.4f}'
        )
    B_fid = all(
        0.5 <= a[m].mean() / max(vv.mean(), 1e-9) <= 2
        for vv, a in ((v_sh, t_sh2), (v_oh, t_oh2))
        for m in (tpub, ~tpub)
    )
    del U_all, Vc, TV

    names = json.loads((FEATS / 'names.json').read_text())
    a82 = [i for i, s in enumerate(names) if not s.startswith('fs_')]
    z = np.load(FEATS / 'rows_val.npz')
    sfid, siid = z['feed_id'].astype(np.int64), z['item_id'].astype(np.int64)
    kp = (
        pl.DataFrame({'feed_id': fidv[code], 'it': it})
        .with_row_index('p')
        .with_columns(pl.col('p').cum_count().over(['feed_id', 'it']).alias('occ'))
    )
    ks = (
        pl.DataFrame({'feed_id': sfid, 'it': siid})
        .with_row_index('s')
        .with_columns(pl.col('s').cum_count().over(['feed_id', 'it']).alias('occ'))
    )
    perm = ks.join(kp, on=['feed_id', 'it', 'occ'], how='left').sort('s')['p']
    assert perm.null_count() == 0 and len(perm) == N, 'store rows do not match the parquet rows'
    perm = perm.to_numpy().astype(np.int64)
    y = y_p[perm]
    new = np.r_[True, sfid[1:] != sfid[:-1]]
    fcode = np.cumsum(new) - 1
    start = np.flatnonzero(new)
    n = np.diff(np.r_[start, N])
    fe = pl.DataFrame({'feed_id': sfid[start]}).join(
        pl.DataFrame({'feed_id': fidv, 'user_id': uidv, 'timestamp': tsv}), on='feed_id', how='left'
    )
    uid, ts = fe['user_id'].to_numpy(), fe['timestamp'].to_numpy()
    o = np.lexsort((ts, uid))
    last = np.zeros(len(uid), bool)
    last[o[np.r_[uid[o][1:] != uid[o][:-1], True]]] = True
    scored = last | (uid == 0)
    grp = np.where(uid == 0, -sfid[start], uid)
    ug = np.unique(grp)
    fd = dict(zip(ug.tolist(), np.random.default_rng(2027).integers(0, 5, len(ug)).tolist()))
    fold = np.array([fd[g] for g in grp.tolist()])
    has = np.bincount(fcode, y, minlength=len(n)) > 0
    cs = np.r_[0, np.cumsum(1 / np.log2(np.arange(int(n.max())) + 2))]
    hour = (((ts + 10800) % 86400) / 3600.0)[fcode]
    hs, hc = np.sin(2 * np.pi * hour / 24).astype(np.float32), np.cos(2 * np.pi * hour / 24).astype(np.float32)
    X82 = {r: np.load(FEATS / f'X_val_{r}.npy')[:, a82] for r in RG}
    n82 = [names[i] for i in a82]
    ki = [n82.index(k) for k in KEY]
    BL = {
        'A': {r: A[perm] for r in RG},
        'B': {r: Br[r][perm] for r in RG},
        'D': {r: Dr[r][perm] for r in RG},
        'C1': {r: np.concatenate([X82[r][:, ki] * hs[:, None], X82[r][:, ki] * hc[:, None]], 1) for r in RG},
    }
    BN = {'A': Anames, 'B': Bn, 'D': Dn, 'C1': [f'{k}_x_{w}' for w in ('hsin', 'hcos') for k in KEY]}
    np.savez(W / 'blocks_val_store_order.npz', **{f'{b}_{r}': BL[b][r] for b in ('A', 'B', 'D') for r in RG}, perm=perm)
    del A, Br, Dr

    def ndcg_feeds(s):
        oo = np.lexsort((-s, fcode))
        rank = np.empty(N, np.int64)
        rank[oo] = np.arange(N) - start[fcode[oo]]
        dcg = np.bincount(fcode, y / np.log2(rank + 2), minlength=len(n))
        k = np.bincount(fcode, y, minlength=len(n)).astype(int)
        return np.where(k > 0, dcg / np.maximum(cs[k], 1e-12), 1.0)

    def expand_feed_rows(feeds):
        lens = n[feeds]
        total = int(lens.sum())
        if total == 0:
            return np.empty(0, dtype=np.int64)
        base = np.repeat(start[feeds], lens)
        offs = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(lens) - lens, lens)
        return base + offs

    steps = 30 if QUICK else 300

    def fit(Xtr, ytr, sizes):
        Xt = torch.from_numpy(Xtr.astype(np.float32))
        mu, sd = Xt.mean(0), Xt.std(0) + 1e-4
        Xt = ((Xt - mu) / sd).clamp(-6, 6)
        c = torch.from_numpy(np.repeat(np.arange(len(sizes)), sizes))
        yt = torch.from_numpy(ytr.astype(np.float32))
        w = torch.zeros(Xt.shape[1], requires_grad=True)
        opt = torch.optim.Adam([w], lr=0.05)
        F = len(sizes)
        npos = torch.zeros(F).index_add_(0, c, yt)
        for _ in range(steps):
            s = Xt @ w
            mx = torch.zeros(F).index_reduce_(0, c, s.detach(), 'amax', include_self=False)
            lse = torch.log(torch.zeros(F).index_add_(0, c, torch.exp(s - mx[c]))) + mx
            loss = -(torch.zeros(F).index_add_(0, c, yt * s) / npos - lse).mean() + 1e-4 * (w**2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return w.detach(), mu, sd

    def probe(Xs):
        oof = {r: np.zeros(N) for r in RG}
        for k in range(5):
            tr = np.flatnonzero((fold != k) & has)
            ho = np.flatnonzero(fold == k)
            rt = expand_feed_rows(tr)
            w, mu, sd = fit(Xs['fresh'][rt], y[rt], n[tr])
            rh = expand_feed_rows(ho)
            for r in RG:
                oof[r][rh] = (((torch.from_numpy(Xs[r][rh].astype(np.float32)) - mu) / sd).clamp(-6, 6) @ w).numpy()
        return {r: ndcg_feeds(oof[r]) for r in RG}

    sc = np.flatnonzero(scored)
    base = probe(X82)
    log('A82 (R44-FULL read 0.36771 / 0.36725 / 0.36667): ' + ' '.join(f'{r} {base[r][sc].mean():.5f}' for r in RG))
    sets = ['A', 'B'] if QUICK else ['A', 'B', 'C1', 'D', 'ALL']
    fid_ok = {'A': True, 'B': B_fid, 'C1': True, 'D': D_fid, 'ALL': True}
    for nm in sets:
        parts = ['A', 'B', 'C1', 'D'] if nm == 'ALL' else [nm]
        Xs = {r: np.concatenate([X82[r]] + [BL[p][r] for p in parts], 1) for r in RG}
        res = probe(Xs)
        g = {r: res[r][sc].mean() - base[r][sc].mean() for r in RG}
        pf = {
            r: [res[r][sc][fold[sc] == k].mean() - base[r][sc][fold[sc] == k].mean() for k in range(5)]
            for r in ('fresh', 'k7')
        }
        ok = g['fresh'] >= 0.0010 and g['k7'] >= 0.0010 and sum(x > 0 for x in pf['fresh']) >= 4 and fid_ok[nm]
        print(
            f'  {nm:4s} gain '
            + ' '.join(f'{r} {g[r]:+.5f}' for r in RG)
            + ' | folds fresh '
            + ' '.join(f'{x:+.4f}' for x in pf['fresh'])
            + ' | k7 '
            + ' '.join(f'{x:+.4f}' for x in pf['k7'])
            + f' | fidelity {"ok" if fid_ok[nm] else "NO"} -> '
            + ('PASS' if ok else 'not passed')
            + (' (reference only)' if nm == 'ALL' else ''),
            flush=True,
        )
        del Xs
    for b in ('A', 'B', 'D'):
        for i, s in enumerate(BN[b]):
            x = BL[b]['fresh'][:, i].astype(np.float64)
            if np.all(x == 0):
                print(f'    single {s:14s} all zero')
                continue
            print(
                f'    single {s:14s} nonzero {np.mean(x != 0):.4f}  NDCG +x {ndcg_feeds(x)[sc].mean():.5f}  -x {ndcg_feeds(-x)[sc].mean():.5f}'
            )
    log('done')


if __name__ == '__main__':
    main()
