from __future__ import annotations

import os
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from catboost import CatBoostRanker, Pool as CatPool

    HAS_CATBOOST = True
except Exception:
    HAS_CATBOOST = False

from recipes_0400.common.constants import CUT_DAYS, scored_feed_mask
from recipes_0400.common.metrics import ndcg_pessimistic_per_feed, zfeed
from recipes_0400.v4_0410.apex_ranker_v4 import exact_lambdarank_loss


def _load_score(path: Path, key_df: pl.DataFrame) -> np.ndarray:
    df = pl.read_parquet(path, columns=['feed_id', 'item_id', 'score']).with_columns(
        [
            pl.col('feed_id').cast(key_df.schema['feed_id']),
            pl.col('item_id').cast(key_df.schema['item_id']),
        ]
    )
    j = key_df.join(df, on=['feed_id', 'item_id'], how='left', validate='1:1').sort('_r')
    assert j['score'].null_count() == 0, f'Null scores in {path}'
    return j['score'].to_numpy().astype(np.float64)


def _ensure_split_parquets(tag: str, suf: str, local_out_root: Path, gdrive_root: str, cache_dir: Path) -> Path:
    p_local = local_out_root / f'run_{tag}/out/{tag}_{suf}.parquet'
    if p_local.exists() and p_local.stat().st_size > 100_000:
        return p_local
    dst = cache_dir / f'{tag}_{suf}.parquet'
    if dst.exists() and dst.stat().st_size > 100_000:
        return dst
    cache_dir.mkdir(parents=True, exist_ok=True)
    src = f'{gdrive_root.rstrip("/")}/run_{tag}/out/{tag}_{suf}.parquet'
    print(f'[stage2] Pulling {src} -> {dst}...', flush=True)
    subprocess.run(['rclone', 'copyto', src, str(dst)], check=True, timeout=300)
    return dst


def _within_feed_rank_pct(code: np.ndarray, x: np.ndarray, coff: np.ndarray, M: np.ndarray) -> np.ndarray:
    o = np.lexsort((-x, code))
    rk = np.empty(len(x), dtype=np.float32)
    rk[o] = np.arange(len(x), dtype=np.float32) - np.repeat(coff[:-1].astype(np.float32), M)
    return rk / np.maximum(np.repeat(M.astype(np.float32), M) - 1.0, 1.0)


def build_stage2_features(
    scores_on: dict[str, np.ndarray],
    scores_off: dict[str, np.ndarray],
    tags: list[str],
    coff: np.ndarray,
    M: np.ndarray,
    H: np.ndarray,
    uid: np.ndarray,
    cat: np.ndarray,
    f5: np.ndarray,
    is_cold_item: np.ndarray,
    *,
    fut_keep_mask_feed: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    nf = len(M)
    code = np.repeat(np.arange(nf, dtype=np.int64), M)
    n = len(code)

    if fut_keep_mask_feed is not None:
        keep_r = np.repeat(fut_keep_mask_feed.astype(bool), M)
        s_eff = {t: np.where(keep_r, scores_on[t], scores_off[t]) for t in tags}
    else:
        s_eff = scores_on

    Z = {t: zfeed(code, s_eff[t]) for t in tags}
    Z_off = {t: zfeed(code, scores_off[t]) for t in tags}
    mat = np.column_stack([Z[t] for t in tags])
    base_z = zfeed(code, mat.mean(axis=1))

    Fe = {}
    ranks = []
    for t in tags:
        Fe[f'z_{t}'] = Z[t]
        Fe[f'diff_base_{t}'] = Z[t] - base_z
        rk = _within_feed_rank_pct(code, Z[t], coff, M)
        ranks.append(rk)
        Fe[f'rk_{t}'] = rk
        Fe[f'x2_shift_{t}'] = Z[t] - Z_off[t]
    rmat = np.column_stack(ranks)
    Fe['base_z'] = base_z
    Fe['m_std'] = mat.std(axis=1)
    Fe['m_max_min'] = mat.max(axis=1) - mat.min(axis=1)
    Fe['rk_std'] = rmat.std(axis=1)
    Fe['x2_shift_mean'] = np.mean([Fe[f'x2_shift_{t}'] for t in tags], axis=0)
    Fe['x2_shift_abs'] = np.abs(Fe['x2_shift_mean'])

    cold_f = is_cold_item.astype(np.float32)
    Fe['is_cold_item'] = cold_f
    if 'joint_v2_s84' in Z and 'xdec_v2_s83' in Z:
        Fe['joint_minus_xdec'] = Z['joint_v2_s84'] - Z['xdec_v2_s83']
        Fe['cold_x_joint_minus_xdec'] = cold_f * Fe['joint_minus_xdec']
    if 'joint_v3_pal_s85' in Z and 'joint_v2_s84' in Z:
        Fe['pal_minus_v2'] = Z['joint_v3_pal_s85'] - Z['joint_v2_s84']
    if 'apex_v4_sfr_diff_s95' in Z:
        Fe['apex_sfr_minus_base'] = Z['apex_v4_sfr_diff_s95'] - base_z
        Fe['cold_x_apex_sfr'] = cold_f * Fe['apex_sfr_minus_base']
    if 'hstu_rf_s82' in Z:
        Fe['hstu_minus_base'] = Z['hstu_rf_s82'] - base_z

    Fe['M'] = np.repeat(M.astype(np.float32), M)
    Fe['H'] = np.repeat(H.astype(np.float32), M)
    Fe['uid0'] = np.repeat((uid == 0).astype(np.float32), M)
    Fe['cat'] = cat.astype(np.float32)
    for j in range(5):
        Fe[f'f{j + 1}'] = f5[:, j]
        Fe[f'zf{j + 1}'] = zfeed(code, f5[:, j].astype(np.float64))

    wcat_base_diff = np.zeros(n, dtype=np.float32)
    wcat_rank = np.zeros(n, dtype=np.float32)
    wcat_size = np.zeros(n, dtype=np.float32)
    for i in range(nf):
        a, b = int(coff[i]), int(coff[i + 1])
        cc = cat[a:b]
        bz = base_z[a:b]
        for cv in np.unique(cc):
            idx = np.flatnonzero(cc == cv)
            wcat_size[a + idx] = float(len(idx))
            wcat_base_diff[a + idx] = bz[idx] - bz[idx].mean()
            ord_c = np.argsort(-bz[idx])
            rk_c = np.empty(len(idx), dtype=np.float32)
            rk_c[ord_c] = np.arange(len(idx), dtype=np.float32)
            wcat_rank[a + idx] = rk_c / max(1.0, float(len(idx) - 1))
    Fe['wcat_base_diff'] = wcat_base_diff
    Fe['wcat_rank'] = wcat_rank
    Fe['wcat_size'] = wcat_size

    names = sorted(Fe.keys())
    X = np.nan_to_num(np.column_stack([Fe[k] for k in names]).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return X, base_z, names


class TopKSetReranker(nn.Module):
    def __init__(self, d_in: int, d_model: int = 128, n_heads: int = 4, n_layers: int = 2, dropout: float = 0.10):
        super().__init__()
        self.in_norm = nn.LayerNorm(d_in)
        self.in_proj = nn.Linear(d_in, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.out_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(self.in_norm(x))
        h = self.enc(h, src_key_padding_mask=~mask)
        return self.head(self.out_norm(h)).squeeze(-1)


def _pack_topk(X: np.ndarray, bz: np.ndarray, coff: np.ndarray, tgt: np.ndarray | None, K: int = 64):
    nf, d_in = len(coff) - 1, X.shape[1]
    Xp = np.zeros((nf, K, d_in), dtype=np.float32)
    bp = np.full((nf, K), -1e4, dtype=np.float32)
    yp = np.zeros((nf, K), dtype=np.float32)
    mp = np.zeros((nf, K), dtype=bool)
    idx_map = np.full((nf, K), -1, dtype=np.int64)
    for i in range(nf):
        a, b = int(coff[i]), int(coff[i + 1])
        m = b - a
        if m <= K:
            sel = np.arange(a, b, dtype=np.int64)
        else:
            sel = a + np.argpartition(bz[a:b], -K)[-K:]
        L = len(sel)
        Xp[i, :L] = X[sel]
        bp[i, :L] = bz[sel]
        if tgt is not None:
            yp[i, :L] = (tgt[sel] > 0.5).astype(np.float32)
        mp[i, :L] = True
        idx_map[i, :L] = sel
    return Xp, bp, yp, mp, idx_map


def fit_top64_set_transformer(
    X_h15: np.ndarray,
    bz_h15: np.ndarray,
    X_h0: np.ndarray,
    bz_h0: np.ndarray,
    h_coff: np.ndarray,
    h_tgt: np.ndarray,
    u_fold: np.ndarray,
    kappa: float,
    device: torch.device,
    K: int = 64,
    epochs: int = 12,
) -> list[TopKSetReranker]:
    p15 = _pack_topk(X_h15, bz_h15, h_coff, h_tgt, K=K)
    p0 = _pack_topk(X_h0, bz_h0, h_coff, h_tgt, K=K)
    d_in = X_h15.shape[1]
    has_clk = np.add.reduceat((h_tgt > 0.5).astype(np.int32), h_coff[:-1]) > 0
    models = []
    for fk in range(5):
        tr_idx = np.flatnonzero((u_fold != fk) & has_clk)
        torch.manual_seed(82 + fk)
        model = TopKSetReranker(d_in, d_model=128, n_heads=4, n_layers=2, dropout=0.10).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
        for ep in range(epochs):
            model.train()
            perm = np.random.default_rng(1000 + fk * 100 + ep).permutation(tr_idx)
            for bi in range(0, len(perm), 128):
                fi = perm[bi : bi + 128]
                loss_tot = 0.0
                for Xp, bp, yp, mp, _ in (p15, p0):
                    xb = torch.from_numpy(Xp[fi]).to(device)
                    bb = torch.from_numpy(bp[fi]).to(device)
                    yb = torch.from_numpy(yp[fi]).to(device)
                    mb = torch.from_numpy(mp[fi]).to(device)
                    sc = kappa * bb + model(xb, mb)

                    sm = sc.masked_fill(~mb, -1e9)
                    logp = F.log_softmax(sm, dim=-1)
                    ys = yb.sum(dim=-1, keepdim=True).clamp(min=1.0)
                    valid = (yb.sum(dim=-1) > 0).float()
                    l_ce = (-(yb / ys * logp).sum(dim=-1) * valid).sum() / valid.sum().clamp(min=1.0)
                    l_lr = exact_lambdarank_loss(sc, yb, mb)
                    loss_tot = loss_tot + l_ce + 0.5 * l_lr
                opt.zero_grad(set_to_none=True)
                loss_tot.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
        model.eval()
        models.append(model)
        print(f'  [Set64 fold {fk}] done ({epochs} ep)', flush=True)
    return models


def predict_top64_set_transformer(
    models: list[TopKSetReranker], X: np.ndarray, bz: np.ndarray, coff: np.ndarray, device: torch.device, K: int = 64
) -> np.ndarray:
    Xp, _, _, mp, idx_map = _pack_topk(X, bz, coff, None, K=K)
    nf = len(coff) - 1
    out = np.zeros(len(X), dtype=np.float64)
    with torch.no_grad():
        for bi in range(0, nf, 256):
            xb = torch.from_numpy(Xp[bi : bi + 256]).to(device)
            mb = torch.from_numpy(mp[bi : bi + 256]).to(device)
            pred = sum(m(xb, mb).cpu().numpy().astype(np.float64) for m in models) / float(len(models))
            im = idx_map[bi : bi + 256]
            valid = im >= 0
            out[im[valid]] = pred[valid]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hold-dir', required=True)
    ap.add_argument('--store', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--local-out-root', default=os.path.join(os.environ.get('TMP_ROOT', 'tmp'), 'avito_v2/out'))
    ap.add_argument('--gdrive-root', default='gdrive:avito_s10_v2')
    ap.add_argument('--gdrive-out', default='gdrive:avito_s10_v2/hold_e11_stage2')
    ap.add_argument(
        '--tags', default='joint_v2_s84,xdec_v2_s83,joint_v3_pal_s85,xdec_v3_pal_s85,hstu_rf_s82,apex_v4_sfr_diff_s95'
    )
    ap.add_argument('--kappa', type=float, default=1.5)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    t0 = time.time()
    hdir = Path(args.hold_dir)
    store = Path(args.store)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / '_cache'
    tags = [t.strip() for t in args.tags.split(',') if t.strip()]
    device = torch.device(args.device)

    hm = np.load(hdir / 'hold_e11_meta.npz')
    h_fid, h_uid, h_M, h_H, h_coff = hm['feed_id'], hm['user_id'], hm['M'], hm['H'], hm['c_off']
    h_item, h_tgt, h_cat, h_f = hm['item'], hm['tgt'].astype(np.int32), hm['cat'], hm['f'].astype(np.float32)
    h_key = pl.DataFrame(
        {'feed_id': np.repeat(h_fid, h_M).astype(np.int64), 'item_id': h_item.astype(np.int64)}
    ).with_row_index('_r')
    h_cold = h_f[:, 4] <= 1e-6

    h_on, h_off = {}, {}
    for t in tags:
        h_on[t] = _load_score(hdir / f'{t}_hold_e11.parquet', h_key)
        h_off[t] = _load_score(hdir / f'{t}_hold_e11_x2off.parquet', h_key)

    rng = np.random.default_rng(82)
    fut_15 = rng.random(len(h_fid)) < 0.15
    X_h15, bz_h15, feat_names = build_stage2_features(
        h_on, h_off, tags, h_coff, h_M, h_H, h_uid, h_cat, h_f, h_cold, fut_keep_mask_feed=fut_15
    )
    X_h0, bz_h0, _ = build_stage2_features(
        h_on, h_off, tags, h_coff, h_M, h_H, h_uid, h_cat, h_f, h_cold, fut_keep_mask_feed=np.zeros(len(h_fid), bool)
    )
    u_fold = (np.abs(h_uid.astype(np.int64)) * np.int64(2654435761) + h_fid.astype(np.int64) * (h_uid == 0)) % 5

    print('\n[1/3] Training LightGBM lambdarank on 30k hold_e11...', flush=True)
    lgb_params = {
        'objective': 'lambdarank',
        'metric': 'ndcg',
        'ndcg_eval_at': [10, 30],
        'lambdarank_truncation_level': 40,
        'learning_rate': 0.03,
        'num_leaves': 31,
        'max_depth': 5,
        'min_child_samples': 300,
        'subsample': 0.8,
        'subsample_freq': 1,
        'colsample_bytree': 0.7,
        'reg_alpha': 5.0,
        'reg_lambda': 30.0,
        'n_jobs': 8,
        'verbose': -1,
        'seed': 82,
    }
    lgb_models, lgb_iters = [], []
    for fk in range(5):
        tr_f, va_f = np.flatnonzero(u_fold != fk), np.flatnonzero(u_fold == fk)
        tr_r, va_r = np.repeat(u_fold != fk, h_M), np.repeat(u_fold == fk, h_M)
        dtr = lgb.Dataset(
            np.vstack([X_h15[tr_r], X_h0[tr_r]]),
            label=np.concatenate([h_tgt[tr_r], h_tgt[tr_r]]),
            group=np.concatenate([h_M[tr_f], h_M[tr_f]]),
            init_score=np.concatenate([args.kappa * bz_h15[tr_r], args.kappa * bz_h0[tr_r]]),
            free_raw_data=True,
        )
        dva = lgb.Dataset(
            X_h15[va_r],
            label=h_tgt[va_r],
            group=h_M[va_f],
            init_score=args.kappa * bz_h15[va_r],
            reference=dtr,
            free_raw_data=True,
        )
        bst = lgb.train(
            lgb_params, dtr, num_boost_round=800, valid_sets=[dva], callbacks=[lgb.early_stopping(40, verbose=False)]
        )
        lgb_models.append(bst)
        lgb_iters.append(int(bst.best_iteration))
        print(f'  [LGB fold {fk}] best_iter={bst.best_iteration}', flush=True)

    print(
        f'\n[2/3] Training {"CatBoost YetiRank" if HAS_CATBOOST else "LGB rank_xendcg fallback"} on 30k hold_e11...',
        flush=True,
    )
    cat_models = []
    h_code = np.repeat(np.arange(len(h_fid), dtype=np.int64), h_M)
    for fk in range(5):
        tr_f, va_f = np.flatnonzero(u_fold != fk), np.flatnonzero(u_fold == fk)
        tr_r, va_r = np.repeat(u_fold != fk, h_M), np.repeat(u_fold == fk, h_M)
        if HAS_CATBOOST:
            g_tr = np.concatenate([h_code[tr_r], h_code[tr_r] + len(h_fid)])
            p_tr = CatPool(
                np.vstack([X_h15[tr_r], X_h0[tr_r]]),
                label=np.concatenate([h_tgt[tr_r], h_tgt[tr_r]]).astype(np.float32),
                group_id=g_tr,
                baseline=np.concatenate([args.kappa * bz_h15[tr_r], args.kappa * bz_h0[tr_r]]),
            )
            p_va = CatPool(
                X_h15[va_r],
                label=h_tgt[va_r].astype(np.float32),
                group_id=h_code[va_r],
                baseline=args.kappa * bz_h15[va_r],
            )
            cb = CatBoostRanker(
                loss_function='YetiRank',
                iterations=1000,
                learning_rate=0.04,
                depth=6,
                l2_leaf_reg=15.0,
                random_seed=82 + fk,
                thread_count=8,
                verbose=False,
            )
            cb.fit(p_tr, eval_set=p_va, early_stopping_rounds=50, verbose=False)
            cat_models.append(cb)
            print(f'  [CatBoost fold {fk}] best_iter={cb.get_best_iteration()}', flush=True)
        else:
            p2 = dict(lgb_params, objective='rank_xendcg', num_leaves=15, max_depth=4, seed=182 + fk)
            dtr = lgb.Dataset(
                np.vstack([X_h15[tr_r], X_h0[tr_r]]),
                label=np.concatenate([h_tgt[tr_r], h_tgt[tr_r]]),
                group=np.concatenate([h_M[tr_f], h_M[tr_f]]),
                init_score=np.concatenate([args.kappa * bz_h15[tr_r], args.kappa * bz_h0[tr_r]]),
                free_raw_data=True,
            )
            dva = lgb.Dataset(
                X_h15[va_r],
                label=h_tgt[va_r],
                group=h_M[va_f],
                init_score=args.kappa * bz_h15[va_r],
                reference=dtr,
                free_raw_data=True,
            )
            cat_models.append(
                lgb.train(
                    p2, dtr, num_boost_round=800, valid_sets=[dva], callbacks=[lgb.early_stopping(40, verbose=False)]
                )
            )

    print('\n[3/3] Training Top-64 Set-Transformer (Cross-Candidate Attention) on 30k hold_e11...', flush=True)
    set_models = fit_top64_set_transformer(
        X_h15, bz_h15, X_h0, bz_h0, h_coff, h_tgt, u_fold, args.kappa, device, K=64, epochs=12
    )

    print('\n[EVAL & EXPORT] Scoring untouched val (4 regimes) + test...', flush=True)
    audit = {'tags': tags, 'has_catboost': HAS_CATBOOST, 'lgb_iters': lgb_iters, 'val_over_base6': {}}

    for split_name, reg_list in (('val', ('val', 'val_k4', 'val_k7', 'val_k7_x2off')), ('test', ('test',))):
        with np.load(store / f'{split_name}/feeds.npz') as f:
            s_fid, s_uid, s_ts, s_coff, s_hoff = f['feed_id'], f['user_id'], f['ts'], f['c_off'], f['h_off']
        with np.load(store / f'{split_name}/cand.npz') as c:
            s_item, s_cat = c['item'], c['cat']
            s_f = np.column_stack([c[f'f{j}'] for j in range(1, 6)]).astype(np.float32)
            s_tgt = c['tgt'].astype(np.float64) if 'tgt' in c else None
        s_M, s_H = np.diff(s_coff).astype(np.int64), np.diff(s_hoff).astype(np.int64)
        s_code = np.repeat(np.arange(len(s_fid), dtype=np.int64), s_M)
        s_key = pl.DataFrame(
            {'feed_id': np.repeat(s_fid, s_M).astype(np.int64), 'item_id': s_item.astype(np.int64)}
        ).with_row_index('_r')
        s_cold = s_f[:, 4] <= 1e-6
        s_sc = scored_feed_mask(s_fid, s_uid, s_ts) if s_tgt is not None else None

        off_suf = 'val_k7_x2off' if split_name == 'val' else 'test_x2off'
        s_off = {
            t: _load_score(
                _ensure_split_parquets(t, off_suf, Path(args.local_out_root), args.gdrive_root, cache_dir), s_key
            )
            for t in tags
        }

        for suf in reg_list:
            s_on = (
                s_off
                if suf == off_suf
                else {
                    t: _load_score(
                        _ensure_split_parquets(t, suf, Path(args.local_out_root), args.gdrive_root, cache_dir), s_key
                    )
                    for t in tags
                }
            )
            Xs, bzs, _ = build_stage2_features(s_on, s_off, tags, s_coff, s_M, s_H, s_uid, s_cat, s_f, s_cold)
            d_lgb = np.mean([m.predict(Xs, num_iteration=m.best_iteration) for m in lgb_models], axis=0)
            if HAS_CATBOOST:
                d_cat = np.mean([m.predict(Xs) for m in cat_models], axis=0)
            else:
                d_cat = np.mean([m.predict(Xs, num_iteration=m.best_iteration) for m in cat_models], axis=0)
            d_set = predict_top64_set_transformer(set_models, Xs, bzs, s_coff, device, K=64)
            d_all = (zfeed(s_code, d_lgb) + zfeed(s_code, d_cat) + zfeed(s_code, d_set)) / 3.0

            out_df = pl.DataFrame(
                {
                    'feed_id': np.repeat(s_fid, s_M).astype(np.int64),
                    'item_id': s_item.astype(np.int64),
                    'base6_z': bzs.astype(np.float32),
                    'd_lgb': d_lgb.astype(np.float32),
                    'd_cat': d_cat.astype(np.float32),
                    'd_set64': d_set.astype(np.float32),
                    'd_blend': d_all.astype(np.float32),
                }
            )
            out_df.write_parquet(out_dir / f'stage2_preds_{suf}.parquet')

            if s_tgt is not None:
                nd0 = ndcg_pessimistic_per_feed(s_code, s_tgt, bzs)[s_sc].mean()
                audit['val_over_base6'][suf] = {'base6': round(float(nd0), 6)}
                for nm, dd in (('lgb', d_lgb), ('cat', d_cat), ('set64', d_set), ('blend', d_all)):
                    nd1 = ndcg_pessimistic_per_feed(s_code, s_tgt, args.kappa * bzs + dd)[s_sc].mean()
                    audit['val_over_base6'][suf][nm] = round(float(nd1 - nd0), 6)
                print(f'  [UNTOUCHED {suf:12s}] {audit["val_over_base6"][suf]}', flush=True)

    (out_dir / 'stage2_hold_e11_audit.json').write_text(json.dumps(audit, indent=2))
    if args.gdrive_out:
        subprocess.run(
            ['rclone', 'copy', str(out_dir), args.gdrive_out, '--exclude', '_cache/**', '--transfers', '4'], check=False
        )
    print(f'[DONE] Stage-2 ALL DONE in {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
