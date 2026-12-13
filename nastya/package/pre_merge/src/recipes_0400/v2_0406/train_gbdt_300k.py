from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from ln import data as LN_D
from recipes_0400.common.constants import CUT_DAYS, scored_feed_mask
from recipes_0400.common.metrics import break_ties_fp32, ndcg_pessimistic_per_feed
from recipes_0400.r1_unified_fusion.agepop_12d import CausalAgePopTable
from recipes_0400.r1_unified_fusion.train_r1 import _user_oof_mask
from recipes_0400.v2_0406.module_d_graph_svd import build_graph_features_for_store


def _group_z(code: np.ndarray, x: np.ndarray, nf: int) -> np.ndarray:
    x = np.nan_to_num(x.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    cnt = np.bincount(code, minlength=nf).astype(np.float64)
    mean = np.bincount(code, weights=x, minlength=nf) / np.maximum(cnt, 1.0)
    diff = x - mean[code]
    std = np.sqrt(np.maximum(np.bincount(code, weights=diff * diff, minlength=nf) / np.maximum(cnt, 1.0), 1e-12))
    return np.clip(diff / std[code], -6.0, 6.0).astype(np.float32)


def _extract_feed_slice_features(
    store: Path,
    tag: str,
    feed_mask: np.ndarray | None,
    pop_tbl: CausalAgePopTable,
    cut_day: int,
    x2_name: str = 'xcand_x2ext.npy',
    cf_name: str = 'xcand_cf18.npy',
    moda_name: str = 'modA_v2.npy',
    graph_name: str = 'graph_svd8.npy',
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    st = store / tag
    with np.load(st / 'feeds.npz') as f:
        fid = f['feed_id'].astype(np.int64)
        uid = f['user_id'].astype(np.int64)
        ts = f['ts'].astype(np.int64)
        coff = f['c_off'].astype(np.int64)
        hoff = f['h_off'].astype(np.int64)
    with np.load(st / 'cand.npz') as c:
        item = c['item'].astype(np.int64)
        cat = c['cat'].astype(np.int32)
        ff = c['f'].astype(np.float32)
        tgt = c['tgt'].astype(np.float32) if 'tgt' in c else np.zeros(len(item), dtype=np.float32)

    sel = np.arange(len(fid), dtype=np.int64) if feed_mask is None else np.flatnonzero(feed_mask)
    M_all = np.diff(coff)
    H_all = np.diff(hoff)
    M = M_all[sel]
    H = H_all[sel]
    nf = len(sel)
    c_idx = np.concatenate([np.arange(coff[fi], coff[fi + 1]) for fi in sel]) if nf else np.zeros(0, np.int64)
    code = np.repeat(np.arange(nf, dtype=np.int64), M)

    s_item = item[c_idx]
    s_cat = cat[c_idx]
    s_f = ff[c_idx]
    s_tgt = tgt[c_idx]
    day = (ts[sel] // 86400).astype(np.int32)
    pop = pop_tbl.lookup(s_item, day, np.r_[0, np.cumsum(M)], max_cut_day=cut_day).astype(np.float32)
    x2 = np.asarray(np.load(st / x2_name, mmap_mode='r')[c_idx], dtype=np.float32)
    cf = np.asarray(np.load(st / cf_name, mmap_mode='r')[c_idx], dtype=np.float32)
    moda = np.asarray(np.load(st / moda_name, mmap_mode='r')[c_idx], dtype=np.float32)
    gr = (
        np.asarray(np.load(st / graph_name, mmap_mode='r')[c_idx], dtype=np.float32)
        if (st / graph_name).exists()
        else np.zeros((len(c_idx), 8), np.float32)
    )

    core = np.column_stack(
        [
            s_f,
            _group_z(code, s_f[:, 0], nf),
            _group_z(code, s_f[:, 2], nf),
            _group_z(code, s_f[:, 3], nf),
            _group_z(code, s_f[:, 4], nf),
            pop[:, :6],
            _group_z(code, pop[:, 0], nf),
            x2[:, :16],
            x2[:, -6:],
            cf[:, :8],
            _group_z(code, cf[:, 0], nf),
            moda[:, :12],
            moda[:, 22:30],
            _group_z(code, moda[:, 22], nf),
            gr,
            np.repeat(np.log1p(M).astype(np.float32), M),
            np.repeat(np.log1p(H).astype(np.float32), M),
            np.repeat((uid[sel] == 0).astype(np.float32), M),
        ]
    ).astype(np.float32)
    return core, s_tgt, M, fid[sel], uid[sel], s_item


def train_gbdt_300k(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument('--store', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--tag', default='gbdt_300k_s82')
    ap.add_argument('--seed', type=int, default=82)
    ap.add_argument('--inj-k', type=int, default=16, help='Anti-Berkson deep-pool negatives injected per train feed')
    args = ap.parse_args(argv)

    t0 = time.time()
    store = Path(args.store)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tr_tags = LN_D.train_tags()
    print(f'[gbdt_300k] start tag={args.tag} store={store}', flush=True)
    build_graph_features_for_store(store, tr_tags)
    print('[gbdt_300k] graph features ready, loading age-pop', flush=True)
    pop_tbl = CausalAgePopTable(store, tr_tags)

    X_l, y_l, M_l, fid_l, uid_l = [], [], [], [], []
    for tg in tr_tags:
        st = store / tg
        dom = np.load(st / 'dom_e11.npy')
        hold = np.load(st / 'hold_e11.npy').astype(bool)
        with np.load(st / 'cand.npz') as c:
            tgt_all = c['tgt']
        with np.load(st / 'feeds.npz') as f:
            coff = f['c_off']
        has_clk = np.add.reduceat(tgt_all, coff[:-1]) > 0
        sel_m = (dom > 0.5) & (~hold) & has_clk
        if not sel_m.any():
            continue
        Xt, yt, Mt, fidt, uidt, _ = _extract_feed_slice_features(
            store,
            tg,
            sel_m,
            pop_tbl,
            CUT_DAYS['fresh'],
            x2_name='xcand_x2ext_e0.npy',
            moda_name='modA_v2_e0.npy',
        )
        X_l.append(Xt)
        y_l.append(yt)
        M_l.append(Mt)
        fid_l.append(fidt)
        uid_l.append(uidt)

    X_tr = np.vstack(X_l)
    y_tr = (np.concatenate(y_l) > 0.5).astype(int)
    M_tr = np.concatenate(M_l)
    fid_tr = np.concatenate(fid_l)
    uid_tr = np.concatenate(uid_l)
    print(f'[gbdt_300k] Randomized train feeds: {len(M_tr)} ({len(y_tr)} rows)', flush=True)

    rng = np.random.default_rng(args.seed)
    if args.inj_k > 0:
        neg_pool = np.flatnonzero(y_tr == 0)
        starts = np.r_[0, np.cumsum(M_tr)]
        X_inj_l, y_inj_l, M_inj_l = [], [], []
        for i, m in enumerate(M_tr):
            a, b = starts[i], starts[i + 1]
            k = min(args.inj_k, max(4, m // 3))
            samp = rng.choice(neg_pool, size=k, replace=False)
            X_inj_l.append(np.vstack([X_tr[a:b], X_tr[samp]]))
            y_inj_l.append(np.r_[y_tr[a:b], np.zeros(k, dtype=int)])
            M_inj_l.append(m + k)
        X_fit = np.vstack(X_inj_l)
        y_fit = np.concatenate(y_inj_l)
        M_fit = np.array(M_inj_l, dtype=np.int64)
        print(f'[gbdt_300k] After Anti-Berkson DeepNegInject: {len(y_fit)} rows', flush=True)
    else:
        X_fit, y_fit, M_fit = X_tr, y_tr, M_tr

    X_vf, y_vf, M_vf, fid_vf, uid_vf, item_vf = _extract_feed_slice_features(
        store, 'val', None, pop_tbl, CUT_DAYS['fresh']
    )
    X_vk4, _, _, _, _, _ = _extract_feed_slice_features(
        store, 'val', None, pop_tbl, CUT_DAYS['k4'], x2_name='xcand_x2ext_k4.npy', graph_name='graph_svd8_k4.npy'
    )
    X_vk7, _, _, _, _, _ = _extract_feed_slice_features(
        store, 'val', None, pop_tbl, CUT_DAYS['k7'], x2_name='xcand_x2ext_k7.npy', graph_name='graph_svd8_k7.npy'
    )
    X_te, _, M_te, fid_te, _, item_te = _extract_feed_slice_features(store, 'test', None, pop_tbl, CUT_DAYS['fresh'])

    fold0 = _user_oof_mask(uid_tr, fid_tr, 0)
    starts_f = np.r_[0, np.cumsum(M_fit)]
    starts_c = np.r_[0, np.cumsum(M_tr)]
    p_vf = np.zeros(len(X_vf), dtype=np.float64)
    p_vk4 = np.zeros(len(X_vf), dtype=np.float64)
    p_vk7 = np.zeros(len(X_vf), dtype=np.float64)
    p_te = np.zeros(len(X_te), dtype=np.float64)
    best_iters = []
    n_jobs = max(1, min(16, os.cpu_count() or 8))

    for fk in (0, 1):
        tr_m = fold0 if fk == 1 else ~fold0
        va_m = ~tr_m
        f_idx = np.flatnonzero(tr_m)
        r_idx = np.concatenate([np.arange(starts_f[i], starts_f[i + 1]) for i in f_idx])

        va_f_idx = np.flatnonzero(va_m)[:40000]
        va_r_idx = np.concatenate([np.arange(starts_c[i], starts_c[i + 1]) for i in va_f_idx])
        rk = lgb.LGBMRanker(
            objective='rank_xendcg',
            n_estimators=1500,
            learning_rate=0.03,
            num_leaves=63,
            max_depth=8,
            min_child_samples=200,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.70,
            reg_alpha=5.0,
            reg_lambda=15.0,
            n_jobs=n_jobs,
            random_state=args.seed + fk,
            verbose=-1,
        )
        rk.fit(
            X_fit[r_idx],
            y_fit[r_idx],
            group=M_fit[f_idx].tolist(),
            eval_set=[(X_tr[va_r_idx], y_tr[va_r_idx])],
            eval_group=[M_tr[va_f_idx].tolist()],
            eval_at=[10],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        bi = int(getattr(rk, 'best_iteration_', 0) or rk.n_estimators)
        best_iters.append(bi)
        print(f'[gbdt_300k] fold {fk}: best_iteration={bi}', flush=True)
        p_vf += 0.5 * rk.predict(X_vf)
        p_vk4 += 0.5 * rk.predict(X_vk4)
        p_vk7 += 0.5 * rk.predict(X_vk7)
        p_te += 0.5 * rk.predict(X_te)

    with np.load(store / 'val/feeds.npz') as f:
        va_ts = f['ts']
    va_sc = scored_feed_mask(fid_vf, uid_vf, va_ts)
    va_code = np.repeat(np.arange(len(fid_vf), dtype=np.int64), M_vf)
    metrics = {}
    for rname, pr in (('val', p_vf), ('val_k4', p_vk4), ('val_k7', p_vk7)):
        fids = np.repeat(fid_vf, M_vf)
        clean = break_ties_fp32(fids, item_vf, pr)
        pl.DataFrame({'feed_id': fids, 'item_id': item_vf, 'score': clean}).write_parquet(
            out_dir / f'{args.tag}_{rname}.parquet'
        )
        metrics[rname] = round(float(ndcg_pessimistic_per_feed(va_code, y_vf, clean)[va_sc].mean()), 6)

    fids_t = np.repeat(fid_te, M_te)
    clean_t = break_ties_fp32(fids_t, item_te, p_te)
    pl.DataFrame({'feed_id': fids_t, 'item_id': item_te, 'score': clean_t}).write_parquet(
        out_dir / f'{args.tag}_test.parquet'
    )

    res = {
        'tag': args.tag,
        'best_iterations': best_iters,
        'metrics': metrics,
        'elapsed_sec': round(time.time() - t0, 1),
    }
    (out_dir / f'result_{args.tag}.json').write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2), flush=True)
    return res


if __name__ == '__main__':
    train_gbdt_300k()
