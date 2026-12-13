from __future__ import annotations

import argparse
import gc
import glob
import json
import time
from collections import defaultdict
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from recipes_0400.v4_0410.quick_wins_d15.build_orthogonal_features_d23 import (
    _zfeed_vec,
    compute_ease_r_matrix,
)
from recipes_0400.v4_0410.quick_wins_d15.eval_d1_d2_d4_over_final6 import (
    audit_vs_ref,
    make_user_folds,
    zfeed_coff,
)


def _load_split_min(comp_dir: str, split: str):
    files = sorted(glob.glob(f'{comp_dir}/{split}/impressions/*.parquet'))
    cols = ['feed_id', 'item_id', 'category_id', 'history__item_id', 'history__event_type']
    df_f = pl.scan_parquet(files).select(cols).collect().sort('feed_id')
    hists = [np.asarray(x if x is not None else [], dtype=np.int32) for x in df_f['history__item_id'].to_list()]
    htyps = [np.asarray(x if x is not None else [], dtype=np.int8) for x in df_f['history__event_type'].to_list()]
    lens = df_f['item_id'].list.len().to_numpy().astype(np.int64)
    coff = np.zeros(len(lens) + 1, dtype=np.int64)
    np.cumsum(lens, out=coff[1:])
    flat = df_f.drop(['history__item_id', 'history__event_type']).explode(['item_id', 'category_id'])
    return flat, coff, hists, htyps


def _score_ease_split(
    df_s: pl.DataFrame,
    coff_s: np.ndarray,
    hists_s: list[np.ndarray],
    htyps_s: list[np.ndarray],
    cat_vocab: dict[int, dict[int, int]],
    cat_B_sharp: dict[int, np.ndarray],
    cat_B_smooth: dict[int, np.ndarray],
    glob_vocab: dict[int, int],
    glob_B: np.ndarray,
) -> dict[str, np.ndarray]:
    n = len(df_s)
    item_ids = df_s['item_id'].to_numpy().astype(np.int64)
    cats = df_s['category_id'].to_numpy().astype(np.int64)

    out = {
        'e2_s_sum': np.zeros(n, dtype=np.float32),
        'e2_s_max': np.zeros(n, dtype=np.float32),
        'e2_s_rec': np.zeros(n, dtype=np.float32),
        'e2_s_min': np.zeros(n, dtype=np.float32),
        'e2_m_sum': np.zeros(n, dtype=np.float32),
        'e2_m_max': np.zeros(n, dtype=np.float32),
        'e2_m_rec': np.zeros(n, dtype=np.float32),
        'e2_m_min': np.zeros(n, dtype=np.float32),
        'e2_g_sum': np.zeros(n, dtype=np.float32),
        'e2_g_max': np.zeros(n, dtype=np.float32),
        'e2_g_min': np.zeros(n, dtype=np.float32),
    }

    for fi in range(len(coff_s) - 1):
        a, b = int(coff_s[fi]), int(coff_s[fi + 1])
        h_arr = hists_s[fi]
        if len(h_arr) == 0:
            continue
        hlen = len(h_arr)
        ht = htyps_s[fi] if len(htyps_s[fi]) == hlen else np.zeros(hlen, dtype=np.int8)

        rec_w = np.exp(-0.04 * (hlen - 1 - np.arange(hlen, dtype=np.float32))) * np.where(ht > 0, 1.4, 1.0).astype(
            np.float32
        )

        c_cats = cats[a:b]
        c_its = item_ids[a:b]

        for ct in np.unique(c_cats):
            ct_i = int(ct)
            vocab = cat_vocab.get(ct_i)
            if vocab is None:
                continue
            Bs = cat_B_sharp[ct_i]
            Bm = cat_B_smooth[ct_i]
            h_idx, h_w = [], []
            for k in range(hlen):
                vi = vocab.get(int(h_arr[k]))
                if vi is not None:
                    h_idx.append(vi)
                    h_w.append(rec_w[k])
            if not h_idx:
                continue
            hi = np.asarray(h_idx, dtype=np.int32)
            hw = np.asarray(h_w, dtype=np.float32)
            loc = np.flatnonzero(c_cats == ct)
            for li in loc:
                ci = vocab.get(int(c_its[li]))
                if ci is None:
                    continue
                g = a + int(li)
                cs = Bs[hi, ci]
                cm = Bm[hi, ci]
                out['e2_s_sum'][g] = float(cs.sum())
                out['e2_s_max'][g] = float(cs.max())
                out['e2_s_rec'][g] = float(np.dot(cs, hw))
                out['e2_s_min'][g] = float(cs.min())
                out['e2_m_sum'][g] = float(cm.sum())
                out['e2_m_max'][g] = float(cm.max())
                out['e2_m_rec'][g] = float(np.dot(cm, hw))
                out['e2_m_min'][g] = float(cm.min())

        gh_idx = [glob_vocab[int(x)] for x in h_arr if int(x) in glob_vocab]
        if gh_idx:
            ghi = np.asarray(gh_idx, dtype=np.int32)
            for li in range(b - a):
                gci = glob_vocab.get(int(c_its[li]))
                if gci is None:
                    continue
                col = glob_B[ghi, gci]
                g = a + li
                out['e2_g_sum'][g] = float(col.sum())
                out['e2_g_max'][g] = float(col.max())
                out['e2_g_min'][g] = float(col.min())

    for k in ('e2_s_sum', 'e2_s_rec', 'e2_m_sum', 'e2_m_rec', 'e2_g_sum'):
        out[f'{k}_z'] = _zfeed_vec(out[k], coff_s)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--bundle', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--cat-k', type=int, default=5500)
    ap.add_argument('--glob-k', type=int, default=6000)
    ap.add_argument('--train-only-features', action='store_true')
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    comp = args.data

    tr_files = sorted(glob.glob(f'{comp}/train/impressions/*.parquet'))
    va_files = sorted(glob.glob(f'{comp}/val/impressions/*.parquet'))
    te_files = sorted(glob.glob(f'{comp}/test/impressions/*.parquet'))

    if args.train_only_features:
        va_files, te_files = [], []

    print(f'[EASEv2] Pass 1: counting vocab (cat_k={args.cat_k}, glob_k={args.glob_k})...', flush=True)
    cat_cnt: dict[int, dict[int, float]] = defaultdict(lambda: defaultdict(float))
    glob_cnt: dict[int, float] = defaultdict(float)

    vocab_plan = [(f, 1.0) for f in tr_files[::2]] + [(f, 3.0) for f in va_files + te_files]
    if args.train_only_features:
        chunks = defaultdict(list)
        cols = ['history__item_id', 'history__category_id']
        for i, (path, _) in enumerate(vocab_plan):
            rows = pl.read_parquet(path, columns=cols).with_row_index().explode(cols).drop_nulls().unique()
            for (cat,), group in rows.partition_by(cols[1], as_dict=True).items():
                chunks[cat].append(group[cols[0]].to_numpy().astype(np.int32))
            if i % 32 == 0:
                print('compact vocab', i, flush=True)
        all_ids, all_counts = [], []
        for cat in sorted(chunks):
            ids, counts = np.unique(np.concatenate(chunks.pop(cat)), return_counts=True)
            ix = np.argsort(-counts, kind='stable')[: args.cat_k]
            cat_cnt[cat] = dict(zip(ids[ix].tolist(), counts[ix].tolist()))
            all_ids.append(ids)
            all_counts.append(counts)
        ids, inv = np.unique(np.concatenate(all_ids), return_inverse=True)
        counts = np.bincount(inv, weights=np.concatenate(all_counts))
        ix = np.argsort(-counts, kind='stable')[: args.glob_k]
        glob_cnt = dict(zip(ids[ix].tolist(), counts[ix].tolist()))
        del ids, inv, counts, all_ids, all_counts, ix
        vocab_plan = []
    for i, (fpath, w) in enumerate(vocab_plan):
        df = pl.read_parquet(fpath, columns=['history__item_id', 'history__category_id'])
        for h_its, h_cats in df.iter_rows():
            if not h_its or not h_cats:
                continue
            seen = set()
            for it, ct in zip(h_its, h_cats):
                p = (int(ct), int(it))
                if p not in seen:
                    seen.add(p)
                    cat_cnt[p[0]][p[1]] += w
                    glob_cnt[p[1]] += w
        if (i + 1) % 100 == 0 or (i + 1) == len(vocab_plan):
            print(f'  [vocab] {i + 1}/{len(vocab_plan)} [{time.time() - t0:.1f}s]', flush=True)

    cat_vocab: dict[int, dict[int, int]] = {}
    cat_gram: dict[int, np.ndarray] = {}
    for ct, cnts in cat_cnt.items():
        top = sorted(cnts.items(), key=lambda kv: -kv[1])[: args.cat_k]
        if len(top) >= 10:
            cat_vocab[ct] = {it: idx for idx, (it, _) in enumerate(top)}
            cat_gram[ct] = np.zeros((len(top), len(top)), dtype=np.float32)

    top_glob = sorted(glob_cnt.items(), key=lambda kv: -kv[1])[: args.glob_k]
    glob_vocab = {it: idx for idx, (it, _) in enumerate(top_glob)}
    glob_gram = np.zeros((len(top_glob), len(top_glob)), dtype=np.float32)
    del cat_cnt, glob_cnt
    gc.collect()
    print(
        f'[EASEv2] Built vocabs: {len(cat_vocab)} categories + global {len(glob_vocab)} [{time.time() - t0:.1f}s]',
        flush=True,
    )

    print('[EASEv2] Pass 2: accumulating Gram matrices across full train + 2x val/test...', flush=True)
    gram_plan = [(f, 1.0) for f in tr_files] + [(f, 2.0) for f in va_files + te_files]
    for i, (fpath, w) in enumerate(gram_plan):
        df = pl.read_parquet(fpath, columns=['history__item_id', 'history__category_id'])
        for h_its, h_cats in df.iter_rows():
            if not h_its or not h_cats:
                continue
            by_cat: dict[int, list[int]] = defaultdict(list)
            g_idxs = []
            for it, ct in zip(h_its, h_cats):
                it_i, ct_i = int(it), int(ct)
                v = cat_vocab.get(ct_i)
                if v is not None:
                    idx = v.get(it_i)
                    if idx is not None:
                        by_cat[ct_i].append(idx)
                gi = glob_vocab.get(it_i)
                if gi is not None:
                    g_idxs.append(gi)
            for ct_i, idxs in by_cat.items():
                u = list(set(idxs))
                G = cat_gram[ct_i]
                if len(u) >= 2:
                    arr = np.asarray(u, dtype=np.int32)
                    G[np.ix_(arr, arr)] += w
                elif len(u) == 1:
                    G[u[0], u[0]] += w
            if len(g_idxs) >= 2:
                arr = np.asarray(list(set(g_idxs)), dtype=np.int32)
                if len(arr) >= 2:
                    glob_gram[np.ix_(arr, arr)] += w
            elif len(g_idxs) == 1:
                glob_gram[g_idxs[0], g_idxs[0]] += w
        if (i + 1) % 100 == 0 or (i + 1) == len(gram_plan):
            print(f'  [gram] {i + 1}/{len(gram_plan)} [{time.time() - t0:.1f}s]', flush=True)

    print('[EASEv2] Solving multi-scale closed-form EASE^R matrices...', flush=True)
    cat_B_sharp: dict[int, np.ndarray] = {}
    cat_B_smooth: dict[int, np.ndarray] = {}
    for ct_i in list(cat_gram.keys()):
        G = cat_gram.pop(ct_i)
        cat_B_sharp[ct_i] = compute_ease_r_matrix(G, reg=200.0)
        cat_B_smooth[ct_i] = compute_ease_r_matrix(G, reg=1000.0)
    glob_B = compute_ease_r_matrix(glob_gram, reg=800.0)
    del glob_gram
    gc.collect()
    print(f'[EASEv2] Solved all {len(cat_B_sharp)}x2 + global matrices [{time.time() - t0:.1f}s]', flush=True)

    val_df, val_coff, val_hists, val_htyps = _load_split_min(comp, 'val')

    val_feats = _score_ease_split(
        val_df, val_coff, val_hists, val_htyps, cat_vocab, cat_B_sharp, cat_B_smooth, glob_vocab, glob_B
    )
    if args.train_only_features:
        pl.DataFrame({'feed_id': val_df['feed_id'], 'item_id': val_df['item_id'], **val_feats}).write_parquet(
            out_dir / 'ease_v2_feats_val.parquet'
        )
        return
    test_df, test_coff, test_hists, test_htyps = _load_split_min(comp, 'test')
    test_feats = _score_ease_split(
        test_df, test_coff, test_hists, test_htyps, cat_vocab, cat_B_sharp, cat_B_smooth, glob_vocab, glob_B
    )
    del cat_B_sharp, cat_B_smooth, glob_B
    gc.collect()

    feat_cols = list(val_feats.keys())
    val_out = pl.DataFrame({'feed_id': val_df['feed_id'], 'item_id': val_df['item_id'], **val_feats})
    test_out = pl.DataFrame({'feed_id': test_df['feed_id'], 'item_id': test_df['item_id'], **test_feats})
    val_out.write_parquet(out_dir / 'ease_v2_feats_val.parquet')
    test_out.write_parquet(out_dir / 'ease_v2_feats_test.parquet')
    print(
        f'[EASEv2] Saved features ({len(feat_cols)} cols): val cov={(val_feats["e2_s_sum"] != 0).mean() * 100:.1f}%, test cov={(test_feats["e2_s_sum"] != 0).mean() * 100:.1f}%',
        flush=True,
    )

    b = np.load(args.bundle)
    va_fid, va_uid, va_ts, va_coff = b['va_fid'], b['va_uid'], b['va_ts'], b['va_coff']
    va_M, va_iid, va_tgt = b['va_M'], b['va_iid'], b['va_tgt']
    va_sc = b['va_sc'].astype(bool) if 'va_sc' in b else None
    te_fid, te_coff, te_M, te_iid = b['te_fid'], b['te_coff'], b['te_M'], b['te_iid']

    f6_z = {r: zfeed_coff(va_coff, b[f'f6_{r}']) for r in ('fresh', 'pub_k4', 'priv_k7', 'x2off_k7')}
    f6_test_z = zfeed_coff(te_coff, b['f6_test'])

    va_key = pl.DataFrame({'feed_id': np.repeat(va_fid, va_M), 'item_id': va_iid})
    te_key = pl.DataFrame({'feed_id': np.repeat(te_fid, te_M), 'item_id': te_iid})
    jv = va_key.join(
        val_out.with_columns([pl.col('feed_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32)]),
        on=['feed_id', 'item_id'],
        how='left',
    )
    jt = te_key.join(
        test_out.with_columns([pl.col('feed_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32)]),
        on=['feed_id', 'item_id'],
        how='left',
    )
    X_va = np.nan_to_num(np.column_stack([jv[c].to_numpy().astype(np.float32) for c in feat_cols]), nan=0.0)
    X_te = np.nan_to_num(np.column_stack([jt[c].to_numpy().astype(np.float32) for c in feat_cols]), nan=0.0)

    folds = make_user_folds(va_uid, va_fid, 5)
    lens = np.diff(va_coff).astype(np.int32)
    y_all = (va_tgt > 0.5).astype(np.int32)
    kappa = 1.5

    oof_delta = {r: np.zeros(len(va_tgt), dtype=np.float64) for r in f6_z}
    test_delta = np.zeros(len(f6_test_z), dtype=np.float64)
    params = {
        'objective': 'rank_xendcg',
        'metric': 'ndcg',
        'ndcg_eval_at': [10, 30],
        'learning_rate': 0.03,
        'num_leaves': 11,
        'max_depth': 4,
        'min_child_samples': 120,
        'subsample': 0.8,
        'subsample_freq': 1,
        'colsample_bytree': 0.8,
        'reg_alpha': 5.0,
        'reg_lambda': 25.0,
        'n_jobs': 4,
        'verbose': -1,
        'seed': 82,
    }
    best_iters = []
    for fk in range(5):
        tr_f = np.flatnonzero(folds != fk)
        va_f = np.flatnonzero(folds == fk)
        tr_r = np.repeat(folds != fk, lens)
        va_r = np.repeat(folds == fk, lens)

        X_tr = np.vstack([X_va[tr_r], X_va[tr_r]])
        y_tr = np.concatenate([y_all[tr_r], y_all[tr_r]])
        init_tr = np.concatenate([kappa * f6_z['pub_k4'][tr_r], kappa * f6_z['priv_k7'][tr_r]])
        g_tr = np.concatenate([lens[tr_f], lens[tr_f]])

        dtr = lgb.Dataset(X_tr, label=y_tr, group=g_tr, init_score=init_tr, free_raw_data=True)
        dva = lgb.Dataset(
            X_va[va_r],
            label=y_all[va_r],
            group=lens[va_f],
            init_score=kappa * f6_z['priv_k7'][va_r],
            reference=dtr,
            free_raw_data=True,
        )
        booster = lgb.train(
            params, dtr, num_boost_round=250, valid_sets=[dva], callbacks=[lgb.early_stopping(30, verbose=False)]
        )
        best_iters.append(int(booster.best_iteration))
        pred_v = booster.predict(X_va[va_r], num_iteration=booster.best_iteration)
        for r in f6_z:
            oof_delta[r][va_r] = pred_v
        test_delta += booster.predict(X_te, num_iteration=booster.best_iteration) / 5.0

    cand = {r: kappa * f6_z[r] + oof_delta[r] for r in f6_z}
    aud = audit_vs_ref(va_coff, va_tgt, va_uid, va_fid, va_ts, cand, f6_z, scored_mask=va_sc)
    print('\n=== [EASE^R v2 PURE RESIDUAL OVER REAL final6] ===', flush=True)
    for r, m in aud.items():
        print(
            f'  {r:10s}: ndcg={m["ndcg"]:.6f} ref={m["ref"]:.6f} delta={m["delta"]:+.6f} halves={m["halves_pos"]} days={m["days_pos"]}',
            flush=True,
        )

    pl.DataFrame(
        {
            'feed_id': np.repeat(va_fid, va_M),
            'item_id': va_iid,
            'ease_v2_delta': oof_delta['priv_k7'].astype(np.float32),
        }
    ).write_parquet(out_dir / 'ease_v2_delta_val.parquet')
    pl.DataFrame(
        {
            'feed_id': np.repeat(te_fid, te_M),
            'item_id': te_iid,
            'ease_v2_delta': test_delta.astype(np.float32),
        }
    ).write_parquet(out_dir / 'ease_v2_delta_test.parquet')

    rep = {
        'cat_k': args.cat_k,
        'glob_k': args.glob_k,
        'n_feats': len(feat_cols),
        'best_iters': best_iters,
        'audit_over_real_final6': aud,
        'elapsed_sec': round(time.time() - t0, 1),
    }
    (out_dir / 'ease_v2_report.json').write_text(json.dumps(rep, indent=2))
    print(f'[EASEv2] ALL DONE in {time.time() - t0:.1f}s!', flush=True)


if __name__ == '__main__':
    main()
