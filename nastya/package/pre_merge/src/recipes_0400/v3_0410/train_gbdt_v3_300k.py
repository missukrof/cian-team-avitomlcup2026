from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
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


def _group_z(code: np.ndarray, x: np.ndarray, nf: int) -> np.ndarray:
    x = np.nan_to_num(x.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    cnt = np.bincount(code, minlength=nf).astype(np.float64)
    mean = np.bincount(code, weights=x, minlength=nf) / np.maximum(cnt, 1.0)
    diff = x - mean[code]
    std = np.sqrt(np.maximum(np.bincount(code, weights=diff * diff, minlength=nf) / np.maximum(cnt, 1.0), 1e-12))
    return np.clip(diff / std[code], -6.0, 6.0).astype(np.float32)


def _group_gap_max(code: np.ndarray, x: np.ndarray, nf: int) -> np.ndarray:
    x = np.nan_to_num(x.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    mx = np.full(nf, -1e9, dtype=np.float64)
    np.maximum.at(mx, code, x)
    return np.clip(x - mx[code], -20.0, 0.0).astype(np.float32)


def _within_cat_z(code: np.ndarray, cat: np.ndarray, x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(x.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    key = code.astype(np.int64) * 1000003 + (cat.astype(np.int64) & 0xFFFFF)
    _, inv = np.unique(key, return_inverse=True)
    ng = int(inv.max()) + 1 if len(inv) else 0
    return _group_z(inv, x, ng)


def _join_oof_scores(
    fids_row: np.ndarray,
    items_row: np.ndarray,
    parquet_paths: list[Path],
) -> np.ndarray:
    """Align external (feed_id, item_id, score) parquet(s) onto (fids_row, items_row)."""
    dfs = [pl.read_parquet(p, columns=['feed_id', 'item_id', 'score']) for p in parquet_paths if p.exists()]
    if not dfs:
        return np.zeros(len(fids_row), dtype=np.float32)
    src = pl.concat(dfs, how='vertical').unique(subset=['feed_id', 'item_id'], keep='last')
    base = pl.DataFrame({'feed_id': fids_row.astype(np.int64), 'item_id': items_row.astype(np.int64)})
    joined = base.join(src, on=['feed_id', 'item_id'], how='left')
    sc = joined['score'].fill_null(0.0).to_numpy().astype(np.float32)
    return np.nan_to_num(sc, nan=0.0, posinf=0.0, neginf=0.0)


def build_oof_feature_block(
    code: np.ndarray,
    cat: np.ndarray,
    nf: int,
    scores: list[np.ndarray],
) -> np.ndarray:
    """For each external OOF neural score vector, build [raw, z_feed, gap_max, z_cat]."""
    if not scores:
        return np.zeros((len(code), 0), dtype=np.float32)
    cols = []
    for s in scores:
        s32 = np.nan_to_num(s.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        cols.append(s32)
        cols.append(_group_z(code, s32, nf))
        cols.append(_group_gap_max(code, s32, nf))
        cols.append(_within_cat_z(code, cat, s32))
    return np.column_stack(cols).astype(np.float32)


def _extract_v3_slice(
    store: Path,
    tag: str,
    feed_mask: np.ndarray | None,
    pop_tbl: CausalAgePopTable,
    cut_day: int,
    *,
    x2_name: str = 'xcand_x2ext.npy',
    cf_name: str = 'xcand_cf18.npy',
    moda_name: str = 'modA_v2.npy',
    hawkes_name: str = 'f5_hawkes_28d.npy',
    svd_name: str = 'svd64_16d.npy',
    x2_off: bool = False,
    oof_paths_list: list[list[Path]] | None = None,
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
    M = np.diff(coff)[sel]
    H = np.diff(hoff)[sel]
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
    hawkes = np.asarray(np.load(st / hawkes_name, mmap_mode='r')[c_idx], dtype=np.float32)
    svd64 = np.asarray(np.load(st / svd_name, mmap_mode='r')[c_idx], dtype=np.float32)

    if x2_off:
        x2[:, 6:] = 0.0
        moda[:, 10:22] = 0.0
        hawkes[:, 8:28] = 0.0

    f2_personal = moda[:, 4]
    f2_personal_z = _group_z(code, f2_personal, nf)
    f2_cat_z = _within_cat_z(code, s_cat, f2_personal)

    cols = [
        s_f,
        _group_z(code, s_f[:, 0], nf),
        _group_z(code, s_f[:, 1], nf),
        _group_z(code, s_f[:, 2], nf),
        _group_z(code, s_f[:, 3], nf),
        _group_z(code, s_f[:, 4], nf),
        f2_personal_z,
        f2_cat_z,
        pop[:, :6],
        _group_z(code, pop[:, 0], nf),
        x2[:, :16],
        x2[:, -6:],
        cf[:, :10],
        _group_z(code, cf[:, 0], nf),
        moda,
        _group_z(code, moda[:, 22], nf),
        hawkes,
        _group_z(code, hawkes[:, 24], nf),
        _group_z(code, hawkes[:, 27], nf),
        svd64,
        _group_z(code, svd64[:, 0], nf),
        np.repeat(np.log1p(M).astype(np.float32), M),
        np.repeat(np.log1p(H).astype(np.float32), M),
        np.repeat((uid[sel] == 0).astype(np.float32), M),
    ]
    if oof_paths_list:
        fids_row = np.repeat(fid[sel], M)
        sc_list = [_join_oof_scores(fids_row, s_item, plist) for plist in oof_paths_list]
        cols.append(build_oof_feature_block(code, s_cat, nf, sc_list))

    X = np.column_stack(cols).astype(np.float32)
    np.nan_to_num(X, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return X, s_tgt, M, fid[sel], uid[sel], s_item


def _rank_z_per_feed(code: np.ndarray, sc: np.ndarray, nf: int) -> np.ndarray:
    return _group_z(code, sc, nf).astype(np.float64)


def _fit_predict_family(
    family: str,
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    M_fit: np.ndarray,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    M_tr: np.ndarray,
    fold0: np.ndarray,
    eval_mats: dict[str, np.ndarray],
    seed: int,
    n_jobs: int,
) -> tuple[dict[str, np.ndarray], np.ndarray, list[int]]:
    """Train 2-fold user-OOF ranker for one family (lgbm | catboost | xgb) and return (eval_preds, oof_tr, best_iters)."""
    starts_f = np.r_[0, np.cumsum(M_fit)]
    starts_c = np.r_[0, np.cumsum(M_tr)]
    eval_preds = {k: np.zeros(len(mat), dtype=np.float64) for k, mat in eval_mats.items()}
    oof_tr = np.zeros(len(X_tr), dtype=np.float64)
    best_iters: list[int] = []

    for fk in (0, 1):
        tr_m = fold0 if fk == 1 else ~fold0
        va_m = ~tr_m
        f_idx = np.flatnonzero(tr_m)
        r_idx = np.concatenate([np.arange(starts_f[i], starts_f[i + 1]) for i in f_idx])
        va_f_all = np.flatnonzero(va_m)
        va_f_es = va_f_all[:35000]
        va_r_es = np.concatenate([np.arange(starts_c[i], starts_c[i + 1]) for i in va_f_es])
        va_r_all = np.concatenate([np.arange(starts_c[i], starts_c[i + 1]) for i in va_f_all])

        t_f = time.time()
        if family == 'lgbm':
            rk = lgb.LGBMRanker(
                objective='rank_xendcg',
                n_estimators=2000,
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
                random_state=seed + fk,
                verbose=-1,
            )
            rk.fit(
                X_fit[r_idx],
                y_fit[r_idx],
                group=M_fit[f_idx].tolist(),
                eval_set=[(X_tr[va_r_es], y_tr[va_r_es])],
                eval_group=[M_tr[va_f_es].tolist()],
                eval_at=[10],
                callbacks=[lgb.early_stopping(60, verbose=False)],
            )
            bi = int(getattr(rk, 'best_iteration_', 0) or rk.n_estimators)
            oof_tr[va_r_all] = rk.predict(X_tr[va_r_all])
            for k, mat in eval_mats.items():
                eval_preds[k] += 0.5 * rk.predict(mat)

        elif family == 'catboost':
            from catboost import CatBoostRanker, Pool

            tr_gid = np.repeat(np.arange(len(f_idx), dtype=np.int32), M_fit[f_idx])
            va_gid = np.repeat(np.arange(len(va_f_es), dtype=np.int32), M_tr[va_f_es])
            tr_pool = Pool(data=X_fit[r_idx], label=y_fit[r_idx].astype(np.float32), group_id=tr_gid)
            va_pool = Pool(data=X_tr[va_r_es], label=y_tr[va_r_es].astype(np.float32), group_id=va_gid)
            rk = CatBoostRanker(
                loss_function='YetiRank',
                eval_metric='NDCG:top=10',
                iterations=2500,
                learning_rate=0.045,
                depth=6,
                l2_leaf_reg=10.0,
                random_seed=seed + fk,
                thread_count=n_jobs,
                task_type='CPU',
                verbose=250,
            )
            rk.fit(tr_pool, eval_set=va_pool, early_stopping_rounds=80, use_best_model=True)
            bi = int(rk.get_best_iteration() or rk.tree_count_)
            oof_tr[va_r_all] = rk.predict(X_tr[va_r_all])
            for k, mat in eval_mats.items():
                eval_preds[k] += 0.5 * rk.predict(mat)
            del tr_pool, va_pool

        elif family == 'xgb':
            import xgboost as xgb

            tr_qid = np.repeat(np.arange(len(f_idx), dtype=np.int32), M_fit[f_idx])
            va_qid = np.repeat(np.arange(len(va_f_es), dtype=np.int32), M_tr[va_f_es])
            rk = xgb.XGBRanker(
                objective='rank:ndcg',
                eval_metric='ndcg@10',
                tree_method='hist',
                n_estimators=2000,
                learning_rate=0.03,
                max_depth=7,
                min_child_weight=50.0,
                subsample=0.80,
                colsample_bytree=0.70,
                reg_alpha=5.0,
                reg_lambda=15.0,
                early_stopping_rounds=60,
                n_jobs=n_jobs,
                random_state=seed + fk,
            )
            rk.fit(
                X_fit[r_idx],
                y_fit[r_idx].astype(np.float32),
                qid=tr_qid,
                eval_set=[(X_tr[va_r_es], y_tr[va_r_es].astype(np.float32))],
                eval_qid=[va_qid],
                verbose=200,
            )
            bi = int(getattr(rk, 'best_iteration', 0) or rk.n_estimators)
            oof_tr[va_r_all] = rk.predict(X_tr[va_r_all])
            for k, mat in eval_mats.items():
                eval_preds[k] += 0.5 * rk.predict(mat)
        else:
            raise ValueError(f'Unknown family: {family}')

        best_iters.append(bi)
        print(f'[gbdt_v3:{family}] fold {fk}: best_iter={bi} elapsed={time.time() - t_f:.1f}s', flush=True)
        gc.collect()

    return eval_preds, oof_tr, best_iters


def parse_oof_specs(spec_list: list[str]) -> dict[str, list[list[Path]]]:
    """Parse --oof-spec entries: 'oof0,oof1|val|val_k4|val_k7|val_k7_x2off|test|test_x2off'."""
    out: dict[str, list[list[Path]]] = {
        k: [] for k in ('train', 'val', 'val_k4', 'val_k7', 'val_k7_x2off', 'test', 'test_x2off')
    }
    for raw in spec_list:
        parts = raw.split('|')
        if len(parts) != 7:
            raise ValueError(f"--oof-spec must have 7 '|'-separated fields, got {len(parts)}: {raw}")
        out['train'].append([Path(p) for p in parts[0].split(',') if p])
        for key, val in zip(('val', 'val_k4', 'val_k7', 'val_k7_x2off', 'test', 'test_x2off'), parts[1:]):
            out[key].append([Path(val)])
    return out


def train_gbdt_v3_300k(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument('--store', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--tag', default='gbdt_v3_300k_s82')
    ap.add_argument('--seed', type=int, default=82)
    ap.add_argument('--inj-k', type=int, default=8, help='Anti-Berkson deep-pool negatives per train feed')
    ap.add_argument('--families', default='lgbm,catboost,xgb', help='Comma-separated families to train')
    ap.add_argument('--n-jobs', type=int, default=16)
    ap.add_argument(
        '--oof-spec',
        action='append',
        default=[],
        help='Optional Stage-2 OOF spec: oof0,oof1|val|val_k4|val_k7|val_k7_x2off|test|test_x2off',
    )
    ap.add_argument('--gdrive-dir', default='')
    args = ap.parse_args(argv)

    t0 = time.time()
    store = Path(args.store)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tr_tags = LN_D.train_tags()
    families = [f.strip() for f in args.families.split(',') if f.strip()]
    oof_map = (
        parse_oof_specs(args.oof_spec)
        if args.oof_spec
        else {k: None for k in ('train', 'val', 'val_k4', 'val_k7', 'val_k7_x2off', 'test', 'test_x2off')}
    )
    n_jobs = max(1, min(args.n_jobs, os.cpu_count() or 8))

    print(
        f'[gbdt_v3] Starting {args.tag} families={families} n_jobs={n_jobs} oof_models={len(args.oof_spec)}', flush=True
    )
    pop_tbl = CausalAgePopTable(store, tr_tags)

    X_l, y_l, M_l, fid_l, uid_l, item_l = [], [], [], [], [], []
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
        Xt, yt, Mt, fidt, uidt, itemt = _extract_v3_slice(
            store,
            tg,
            sel_m,
            pop_tbl,
            CUT_DAYS['fresh'],
            x2_name='xcand_x2ext_e0.npy',
            moda_name='modA_v2_e0.npy',
            hawkes_name='f5_hawkes_28d_e0.npy',
            svd_name='svd64_16d.npy',
            oof_paths_list=oof_map['train'],
        )
        X_l.append(Xt)
        y_l.append(yt)
        M_l.append(Mt)
        fid_l.append(fidt)
        uid_l.append(uidt)
        item_l.append(itemt)

    X_tr = np.vstack(X_l)
    y_tr = (np.concatenate(y_l) > 0.5).astype(int)
    M_tr = np.concatenate(M_l)
    fid_tr = np.concatenate(fid_l)
    uid_tr = np.concatenate(uid_l)
    item_tr = np.concatenate(item_l)
    del X_l, y_l, M_l, fid_l, uid_l, item_l
    gc.collect()
    print(f'[gbdt_v3] Randomized train feeds: {len(M_tr)} ({len(y_tr)} rows, {X_tr.shape[1]}D)', flush=True)

    rng = np.random.default_rng(args.seed)
    if args.inj_k > 0:
        neg_pool = np.flatnonzero(y_tr == 0)
        starts = np.r_[0, np.cumsum(M_tr)]
        X_inj_l, y_inj_l, M_inj_l = [], [], []
        for i, m in enumerate(M_tr):
            a, b = starts[i], starts[i + 1]
            k = min(args.inj_k, max(3, int(m) // 4))
            samp = rng.choice(neg_pool, size=k, replace=False)
            X_inj_l.append(np.vstack([X_tr[a:b], X_tr[samp]]))
            y_inj_l.append(np.r_[y_tr[a:b], np.zeros(k, dtype=int)])
            M_inj_l.append(int(m) + k)
        X_fit = np.vstack(X_inj_l)
        y_fit = np.concatenate(y_inj_l)
        M_fit = np.array(M_inj_l, dtype=np.int64)
        del X_inj_l, y_inj_l, M_inj_l
        gc.collect()
        print(f'[gbdt_v3] After Anti-Berkson DeepNegInject: {len(y_fit)} rows', flush=True)
    else:
        X_fit, y_fit, M_fit = X_tr, y_tr, M_tr

    X_vf, y_vf, M_vf, fid_vf, uid_vf, item_vf = _extract_v3_slice(
        store,
        'val',
        None,
        pop_tbl,
        CUT_DAYS['fresh'],
        oof_paths_list=oof_map['val'],
    )
    X_vk4, _, _, _, _, _ = _extract_v3_slice(
        store,
        'val',
        None,
        pop_tbl,
        CUT_DAYS['k4'],
        x2_name='xcand_x2ext_k4.npy',
        hawkes_name='f5_hawkes_28d_k4.npy',
        svd_name='svd64_16d_k4.npy',
        oof_paths_list=oof_map['val_k4'],
    )
    X_vk7, _, _, _, _, _ = _extract_v3_slice(
        store,
        'val',
        None,
        pop_tbl,
        CUT_DAYS['k7'],
        x2_name='xcand_x2ext_k7.npy',
        hawkes_name='f5_hawkes_28d_k7.npy',
        svd_name='svd64_16d_k7.npy',
        oof_paths_list=oof_map['val_k7'],
    )
    X_voff, _, _, _, _, _ = _extract_v3_slice(
        store,
        'val',
        None,
        pop_tbl,
        CUT_DAYS['k7'],
        x2_name='xcand_x2ext_k7.npy',
        hawkes_name='f5_hawkes_28d_k7.npy',
        svd_name='svd64_16d_k7.npy',
        x2_off=True,
        oof_paths_list=oof_map['val_k7_x2off'],
    )
    X_te, _, M_te, fid_te, _, item_te = _extract_v3_slice(
        store,
        'test',
        None,
        pop_tbl,
        CUT_DAYS['fresh'],
        oof_paths_list=oof_map['test'],
    )
    X_te_off, _, _, _, _, _ = _extract_v3_slice(
        store,
        'test',
        None,
        pop_tbl,
        CUT_DAYS['fresh'],
        x2_off=True,
        oof_paths_list=oof_map['test_x2off'],
    )
    eval_mats = {
        'val': X_vf,
        'val_k4': X_vk4,
        'val_k7': X_vk7,
        'val_k7_x2off': X_voff,
        'test': X_te,
        'test_x2off': X_te_off,
    }

    with np.load(store / 'val/feeds.npz') as f:
        va_ts = f['ts']
    va_sc = scored_feed_mask(fid_vf, uid_vf, va_ts)
    va_code = np.repeat(np.arange(len(fid_vf), dtype=np.int64), M_vf)
    te_code = np.repeat(np.arange(len(fid_te), dtype=np.int64), M_te)
    tr_code = np.repeat(np.arange(len(fid_tr), dtype=np.int64), M_tr)
    fids_va_row = np.repeat(fid_vf, M_vf)
    fids_te_row = np.repeat(fid_te, M_te)
    fids_tr_row = np.repeat(fid_tr, M_tr)

    fold0 = _user_oof_mask(uid_tr, fid_tr, 0)

    all_metrics: dict[str, dict[str, float]] = {}
    all_iters: dict[str, list[int]] = {}
    blend_eval = {k: np.zeros(len(mat), dtype=np.float64) for k, mat in eval_mats.items()}
    blend_oof = np.zeros(len(X_tr), dtype=np.float64)

    for fam in families:
        epreds, oof_p, biters = _fit_predict_family(
            fam,
            X_fit,
            y_fit,
            M_fit,
            X_tr,
            y_tr,
            M_tr,
            fold0,
            eval_mats,
            args.seed,
            n_jobs,
        )
        all_iters[fam] = biters
        fam_m: dict[str, float] = {}
        for rname, pr in epreds.items():
            fids_r = fids_va_row if rname.startswith('val') else fids_te_row
            items_r = item_vf if rname.startswith('val') else item_te
            code_r = va_code if rname.startswith('val') else te_code
            nf_r = len(fid_vf) if rname.startswith('val') else len(fid_te)
            clean = break_ties_fp32(fids_r, items_r, pr)
            pl.DataFrame({'feed_id': fids_r, 'item_id': items_r, 'score': clean}).write_parquet(
                out_dir / f'{args.tag}_{fam}_{rname}.parquet'
            )
            blend_eval[rname] += _rank_z_per_feed(code_r, pr, nf_r) / float(len(families))
            if rname.startswith('val'):
                fam_m[rname] = round(float(ndcg_pessimistic_per_feed(va_code, y_vf, clean)[va_sc].mean()), 6)
        clean_oof = break_ties_fp32(fids_tr_row, item_tr, oof_p)
        pl.DataFrame({'feed_id': fids_tr_row, 'item_id': item_tr, 'score': clean_oof}).write_parquet(
            out_dir / f'{args.tag}_{fam}_train_oof.parquet'
        )
        blend_oof += _rank_z_per_feed(tr_code, oof_p, len(fid_tr)) / float(len(families))
        all_metrics[fam] = fam_m
        print(f'[gbdt_v3:{fam}] metrics={fam_m}', flush=True)
        if args.gdrive_dir:
            subprocess.run(
                ['rclone', 'copy', str(out_dir), args.gdrive_dir, '--transfers', '4', '--quiet'],
                timeout=180,
                check=False,
            )

    blend_m: dict[str, float] = {}
    for rname, pr in blend_eval.items():
        fids_r = fids_va_row if rname.startswith('val') else fids_te_row
        items_r = item_vf if rname.startswith('val') else item_te
        clean = break_ties_fp32(fids_r, items_r, pr)
        pl.DataFrame({'feed_id': fids_r, 'item_id': items_r, 'score': clean}).write_parquet(
            out_dir / f'{args.tag}_blend_{rname}.parquet'
        )
        if rname.startswith('val'):
            blend_m[rname] = round(float(ndcg_pessimistic_per_feed(va_code, y_vf, clean)[va_sc].mean()), 6)
    clean_boof = break_ties_fp32(fids_tr_row, item_tr, blend_oof)
    pl.DataFrame({'feed_id': fids_tr_row, 'item_id': item_tr, 'score': clean_boof}).write_parquet(
        out_dir / f'{args.tag}_blend_train_oof.parquet'
    )
    all_metrics['blend'] = blend_m

    res = {
        'tag': args.tag,
        'families': families,
        'n_features': int(X_tr.shape[1]),
        'n_oof_models': len(args.oof_spec),
        'best_iterations': all_iters,
        'metrics': all_metrics,
        'elapsed_sec': round(time.time() - t0, 1),
    }
    (out_dir / f'result_{args.tag}.json').write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2), flush=True)
    if args.gdrive_dir:
        subprocess.run(
            ['rclone', 'copy', str(out_dir), args.gdrive_dir, '--transfers', '4', '--quiet'], timeout=300, check=False
        )
    return res


if __name__ == '__main__':
    train_gbdt_v3_300k()
