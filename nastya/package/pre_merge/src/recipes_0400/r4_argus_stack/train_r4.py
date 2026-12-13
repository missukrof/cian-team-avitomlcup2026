from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from ln import data as LN_D

from recipes_0400.common.constants import CUT_DAYS, scored_feed_mask
from recipes_0400.common.metrics import break_ties_fp32, ndcg_pessimistic_per_feed, zfeed
from recipes_0400.r1_unified_fusion.agepop_12d import CausalAgePopTable
from recipes_0400.r1_unified_fusion.causal_cfcand import build_causal_cf_for_store
from recipes_0400.r1_unified_fusion.train_r1 import _load_extra_concat
from recipes_0400.r1_unified_fusion.x2_hist_ext import build_x2_extended_for_store
from recipes_0400.r4_argus_stack.features_argus import (
    GeometryProjector,
    audit_feature_drift,
    build_argus_feature_matrix,
    compute_val_oof_ctr,
)
from recipes_0400.r4_argus_stack.models_argus import (
    fit_pos_offset_baseline,
    train_catboost_qsm,
    train_lgbm_xendcg,
)
from recipes_0400.r4_argus_stack.tabm_ranker import predict_tabm, train_tabm_ranker


def _load_stage1_aligned(
    parquet_paths: dict[str, str], feed_ids: np.ndarray, item_ids: np.ndarray
) -> dict[str, np.ndarray]:
    """Align Stage-1 parquet predictions strictly to (feed_id, item_id) order of a split."""
    key_df = pl.DataFrame({'feed_id': feed_ids.astype(np.int64), 'item_id': item_ids.astype(np.int64)}).with_row_index(
        '_r'
    )
    out = {}
    for name, path in parquet_paths.items():
        d = pl.read_parquet(path).select(
            pl.col('feed_id').cast(pl.Int64),
            pl.col('item_id').cast(pl.Int64),
            pl.col('score').cast(pl.Float64).alias('s'),
        )
        j = key_df.join(d, on=['feed_id', 'item_id'], how='left').sort('_r')
        out[name] = j['s'].fill_null(0.0).to_numpy().astype(np.float64)
    return out


def _gather_unit_embs(tables: LN_D.Tables, eidx: torch.Tensor) -> np.ndarray:
    v, _ = tables.unit(eidx)
    return v.cpu().numpy().astype(np.float32)


def run_recipe4(argv=None) -> dict:
    ap = argparse.ArgumentParser(description='Recipe 4: ARGUS-Stack on Train (CatBoost + LightGBM + TabM)')
    ap.add_argument('--data', required=True)
    ap.add_argument('--store', required=True)
    ap.add_argument('--dom-table', required=True)
    ap.add_argument('--train-tags', default='')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--tag', default='r4_argus')
    ap.add_argument(
        '--stage1-json',
        default='',
        help='Optional JSON mapping family->{train_oof, val, val_k4, val_k7, test} parquets',
    )
    ap.add_argument('--max-rand-feeds', type=int, default=290000)
    ap.add_argument('--max-prod-feeds', type=int, default=310000)
    ap.add_argument('--cb-iters', type=int, default=1200)
    ap.add_argument('--lgb-iters', type=int, default=1200)
    ap.add_argument('--tabm-epochs', type=int, default=3)
    ap.add_argument('--tabm-steps', type=int, default=0)
    ap.add_argument('--tabm-k', type=int, default=16)
    ap.add_argument('--use-val-ctr', type=int, default=1)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args(argv)

    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    data_dir, store_dir, out_dir = Path(args.data), Path(args.store), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_tags = args.train_tags.split(',') if args.train_tags else LN_D.train_tags()

    if not (store_dir / 'x2cand_x2ext.json').exists():
        build_x2_extended_for_store(
            store_dir, train_tags, Path(args.dom_table), out_name='x2ext', draws=2, device='cpu'
        )
    if not (store_dir / 'cfcand_cf18.json').exists():
        build_causal_cf_for_store(store_dir, train_tags, out_name='cf18', device='cpu')

    cpu = torch.device('cpu')
    tables = LN_D.Tables(data_dir, ['train', 'val', 'test'], device=cpu)
    tr = LN_D.Split(store_dir, train_tags, tables.off['train'], cpu, with_items=True, with_hitem=False)
    va = LN_D.Split(store_dir, ['val'], tables.off['val'], cpu, with_items=True, with_hitem=False)
    te = LN_D.Split(store_dir, ['test'], tables.off['test'], cpu, with_items=True, with_hitem=False)

    dom_tr = np.concatenate([np.load(store_dir / t / 'dom_e11.npy') for t in train_tags]).astype(np.float32)
    hold_tr = np.concatenate([np.load(store_dir / t / 'hold_e11.npy') for t in train_tags]).astype(np.bool_)

    avail = np.flatnonzero(~hold_tr)
    rand_f = avail[dom_tr[avail] > 0.5]
    prod_f = avail[dom_tr[avail] <= 0.5]
    if len(rand_f) > args.max_rand_feeds:
        rand_f = rng.choice(rand_f, size=args.max_rand_feeds, replace=False)
    if len(prod_f) > args.max_prod_feeds:
        prod_f = rng.choice(prod_f, size=args.max_prod_feeds, replace=False)
    sel_feeds = np.sort(np.concatenate([rand_f, prod_f]))

    tr_tgt_all = tr.c_tgt.numpy()
    sel_feeds = np.array(
        [f for f in sel_feeds if (tr_tgt_all[tr.c_off_np[f] : tr.c_off_np[f + 1]] > 0).any()], dtype=np.int64
    )

    sel_rows = tr.rows_of(sel_feeds)
    sel_hrows = np.concatenate([np.arange(int(tr.h_off[f]), int(tr.h_off[f]) + int(tr.H_np[f])) for f in sel_feeds])
    c_off_tr = np.r_[0, np.cumsum(tr.M_np[sel_feeds])]
    h_off_tr = np.r_[0, np.cumsum(tr.H_np[sel_feeds])]
    tr_fids_row = np.repeat(tr.feed_id[sel_feeds], tr.M_np[sel_feeds])
    tr_items_row = tr.item[sel_rows]

    c_emb_tr = _gather_unit_embs(tables, tr.c_eidx[sel_rows])
    h_emb_tr = _gather_unit_embs(tables, tr.h_eidx[sel_hrows])
    u_emb_tr = tr.uemb[sel_feeds].numpy().astype(np.float32)
    u_emb_tr /= np.maximum(np.linalg.norm(u_emb_tr, axis=1, keepdims=True), 1e-6)
    geom = GeometryProjector.fit(c_emb_tr, tr.c_cat[sel_rows].numpy(), k_reg=16, seed=args.seed)

    agepop = CausalAgePopTable(store_dir, train_tags)
    pop_tr_full = agepop.lookup(tr.item, tr.day_np, tr.c_off_np, sample_lag_rng=rng)
    pop_tr = pop_tr_full[sel_rows]
    pop_va_f = agepop.lookup(va.item, va.day_np, va.c_off_np, max_cut_day=CUT_DAYS['fresh'])
    pop_va_k4 = agepop.lookup(va.item, va.day_np, va.c_off_np, max_cut_day=CUT_DAYS['k4'])
    pop_va_k7 = agepop.lookup(va.item, va.day_np, va.c_off_np, max_cut_day=CUT_DAYS['k7'])
    pop_te = agepop.lookup(te.item, te.day_np, te.c_off_np, max_cut_day=CUT_DAYS['fresh'])

    x2_tr = _load_extra_concat(store_dir, train_tags, 'xcand_x2ext_e0.npy')[sel_rows]
    x2_va_f = np.asarray(np.load(store_dir / 'val' / 'xcand_x2ext.npy'), np.float16)
    x2_va_k4 = np.asarray(np.load(store_dir / 'val' / 'xcand_x2ext_k4.npy'), np.float16)
    x2_va_k7 = np.asarray(np.load(store_dir / 'val' / 'xcand_x2ext_k7.npy'), np.float16)
    x2_te = np.asarray(np.load(store_dir / 'test' / 'xcand_x2ext.npy'), np.float16)

    cf_tr = _load_extra_concat(store_dir, train_tags, 'xcand_cf18.npy')[sel_rows]
    cf_va = np.asarray(np.load(store_dir / 'val' / 'xcand_cf18.npy'), np.float16)
    cf_te = np.asarray(np.load(store_dir / 'test' / 'xcand_cf18.npy'), np.float16)

    va_fids_row = np.repeat(va.feed_id, va.M_np)
    te_fids_row = np.repeat(te.feed_id, te.M_np)
    if args.stage1_json and Path(args.stage1_json).exists():
        s1_cfg = json.loads(Path(args.stage1_json).read_text())
        s1_tr = _load_stage1_aligned({k: v['train_oof'] for k, v in s1_cfg.items()}, tr_fids_row, tr_items_row)
        s1_va_f = _load_stage1_aligned({k: v['val'] for k, v in s1_cfg.items()}, va_fids_row, va.item)
        s1_va_k4 = _load_stage1_aligned({k: v['val_k4'] for k, v in s1_cfg.items()}, va_fids_row, va.item)
        s1_va_k7 = _load_stage1_aligned({k: v['val_k7'] for k, v in s1_cfg.items()}, va_fids_row, va.item)
        s1_te = _load_stage1_aligned({k: v['test'] for k, v in s1_cfg.items()}, te_fids_row, te.item)
    else:
        s1_tr = {'proxy_content': tr.c_f[sel_rows, 0].numpy() + tr.c_f[sel_rows, 4].numpy()}
        s1_va_f = {'proxy_content': va.c_f[:, 0].numpy() + va.c_f[:, 4].numpy()}
        s1_va_k4 = s1_va_f
        s1_va_k7 = s1_va_f
        s1_te = {'proxy_content': te.c_f[:, 0].numpy() + te.c_f[:, 4].numpy()}

    val_ctr_va, val_ctr_te = (None, None)
    val_ctr_tr = None
    if args.use_val_ctr:
        val_ctr_va, val_ctr_te = compute_val_oof_ctr(
            va.item,
            va.c_tgt.numpy(),
            va.user_id,
            va.feed_id,
            va.c_off_np,
            te.item,
        )

        val_ctr_tr, _ = compute_val_oof_ctr(
            tr_items_row,
            tr_tgt_all[sel_rows],
            tr.user_id[sel_feeds],
            tr.feed_id[sel_feeds],
            c_off_tr,
            te.item[:1],
        )

    X_tr, feat_names = build_argus_feature_matrix(
        c_off=c_off_tr,
        h_off=h_off_tr,
        user_id=tr.user_id[sel_feeds],
        feed_id=tr.feed_id[sel_feeds],
        c_cat=tr.c_cat[sel_rows].numpy(),
        h_cat=tr.h_cat[sel_hrows].numpy(),
        c_f=tr.c_f[sel_rows].numpy(),
        c_emb=c_emb_tr,
        h_emb=h_emb_tr,
        u_emb=u_emb_tr,
        stage1_scores=s1_tr,
        pop_arr=pop_tr,
        x2_arr=x2_tr,
        cf_arr=cf_tr,
        geom=geom,
        val_ctr_feat=val_ctr_tr,
    )

    c_emb_va = _gather_unit_embs(tables, va.c_eidx)
    h_emb_va = _gather_unit_embs(tables, va.h_eidx)
    u_emb_va = va.uemb.numpy().astype(np.float32)
    u_emb_va /= np.maximum(np.linalg.norm(u_emb_va, axis=1, keepdims=True), 1e-6)
    va_h_off = np.r_[0, np.cumsum(va.H_np)]

    def _build_va(s1_d, pop_d, x2_d):
        X_v, _ = build_argus_feature_matrix(
            c_off=va.c_off_np,
            h_off=va_h_off,
            user_id=va.user_id,
            feed_id=va.feed_id,
            c_cat=va.c_cat.numpy(),
            h_cat=va.h_cat.numpy(),
            c_f=va.c_f.numpy(),
            c_emb=c_emb_va,
            h_emb=h_emb_va,
            u_emb=u_emb_va,
            stage1_scores=s1_d,
            pop_arr=pop_d,
            x2_arr=x2_d,
            cf_arr=cf_va,
            geom=geom,
            val_ctr_feat=val_ctr_va,
        )
        return X_v

    X_va_f = _build_va(s1_va_f, pop_va_f, x2_va_f)
    X_va_k4 = _build_va(s1_va_k4, pop_va_k4, x2_va_k4)
    X_va_k7 = _build_va(s1_va_k7, pop_va_k7, x2_va_k7)

    c_emb_te = _gather_unit_embs(tables, te.c_eidx)
    h_emb_te = _gather_unit_embs(tables, te.h_eidx)
    u_emb_te = te.uemb.numpy().astype(np.float32)
    u_emb_te /= np.maximum(np.linalg.norm(u_emb_te, axis=1, keepdims=True), 1e-6)
    te_h_off = np.r_[0, np.cumsum(te.H_np)]
    X_te, _ = build_argus_feature_matrix(
        c_off=te.c_off_np,
        h_off=te_h_off,
        user_id=te.user_id,
        feed_id=te.feed_id,
        c_cat=te.c_cat.numpy(),
        h_cat=te.h_cat.numpy(),
        c_f=te.c_f.numpy(),
        c_emb=c_emb_te,
        h_emb=h_emb_te,
        u_emb=u_emb_te,
        stage1_scores=s1_te,
        pop_arr=pop_te,
        x2_arr=x2_te,
        cf_arr=cf_te,
        geom=geom,
        val_ctr_feat=val_ctr_te,
    )

    y_tr = (tr_tgt_all[sel_rows] > 0).astype(np.float32)
    y_va = (va.c_tgt.numpy() > 0).astype(np.float32)
    drift = audit_feature_drift(X_tr, y_tr, X_va_k7, y_va, feat_names)

    base_tr = fit_pos_offset_baseline(
        tr.c_pos[sel_rows].numpy(), c_off_tr, tr.c_f[sel_rows, 3].numpy(), y_tr, dom_tr[sel_feeds]
    )
    M_tr = np.diff(c_off_tr).astype(np.int64)
    fw_tr = np.where(dom_tr[sel_feeds] > 0.5, 1.0, 0.35).astype(np.float32)

    n_pos_f = np.array(
        [max(float(y_tr[c_off_tr[i] : c_off_tr[i + 1]].sum()), 1.0) for i in range(len(sel_feeds))], dtype=np.float32
    )
    w_row_tr = np.repeat(fw_tr / n_pos_f, M_tr)

    cb = train_catboost_qsm(
        X_tr,
        y_tr,
        tr_fids_row,
        w_row_tr,
        base_tr,
        X_va=X_va_k7,
        y_va=y_va,
        gid_va=va_fids_row,
        iterations=args.cb_iters,
        seed=args.seed,
        use_gpu=False,
    )
    lgbm = train_lgbm_xendcg(
        X_tr,
        y_tr,
        M_tr,
        fw_tr,
        base_tr,
        X_va=X_va_k7,
        y_va=y_va,
        group_va=va.M_np,
        n_estimators=args.lgb_iters,
        seed=args.seed,
    )
    tabm = train_tabm_ranker(
        X_tr,
        y_tr,
        tr.c_cat[sel_rows].numpy(),
        c_off_tr,
        fw_tr,
        base_tr,
        k=args.tabm_k,
        epochs=args.tabm_epochs,
        max_steps=args.tabm_steps,
        device=args.device,
        seed=args.seed,
    )

    va_code = np.repeat(np.arange(va.nf, dtype=np.int64), va.M_np)
    te_code = np.repeat(np.arange(te.nf, dtype=np.int64), te.M_np)
    keep_v = scored_feed_mask(va.feed_id, va.user_id, va.ts)

    def _predict_all(X: np.ndarray, code: np.ndarray, fids: np.ndarray, iids: np.ndarray) -> dict[str, pl.DataFrame]:
        p_cb = cb.predict(X).astype(np.float64)
        p_lgb = lgbm.predict(X).astype(np.float64)
        p_tm = predict_tabm(tabm, X, device=args.device)
        p_ens = (zfeed(code, p_cb) + zfeed(code, p_lgb) + zfeed(code, p_tm)) / 3.0
        out = {}
        for nm, sc in (('catboost', p_cb), ('lgbm', p_lgb), ('tabm', p_tm), ('argus_ens', p_ens)):
            out[nm] = pl.DataFrame({'feed_id': fids, 'item_id': iids, 'score': break_ties_fp32(fids, iids, sc)})
        return out

    preds = {
        'val': _predict_all(X_va_f, va_code, va_fids_row, va.item),
        'val_k4': _predict_all(X_va_k4, va_code, va_fids_row, va.item),
        'val_k7': _predict_all(X_va_k7, va_code, va_fids_row, va.item),
        'test': _predict_all(X_te, te_code, te_fids_row, te.item),
    }

    exports = {}
    metrics = {}
    for model_nm in ('catboost', 'lgbm', 'tabm', 'argus_ens'):
        exports[model_nm] = {}
        metrics[model_nm] = {}
        for rg in ('val', 'val_k4', 'val_k7', 'test'):
            p = out_dir / f'{args.tag}_{model_nm}_{rg}.parquet'
            preds[rg][model_nm].write_parquet(p)
            exports[model_nm][rg] = str(p)
            if rg != 'test':
                nd = float(
                    ndcg_pessimistic_per_feed(va_code, y_va, preds[rg][model_nm]['score'].to_numpy())[keep_v].mean()
                )
                metrics[model_nm][rg] = round(nd, 6)

    res = {
        'tag': args.tag,
        'n_train_feeds': int(len(sel_feeds)),
        'n_features': len(feat_names),
        'drift_audit': drift,
        'metrics': metrics,
        'elapsed_sec': round(time.time() - t0, 2),
        'exports': exports,
    }
    (out_dir / f'result_{args.tag}.json').write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2), flush=True)
    return res


if __name__ == '__main__':
    run_recipe4()
