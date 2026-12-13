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
from recipes_0400.common.constants import scored_feed_mask
from recipes_0400.common.metrics import break_ties_fp32, ndcg_pessimistic_per_feed
from recipes_0400.r1_unified_fusion.train_r1 import _user_oof_mask

N_HAWKES_FEATURES = 28

FUT_LAGS_SEC = (600, 1800, 3600, 10800, 43200, 86400)


def compute_hawkes_trajectory_features(
    item: np.ndarray,
    ts_row: np.ndarray,
    uid_row: np.ndarray,
    fid_row: np.ndarray,
    f5: np.ndarray,
    f4: np.ndarray,
    M_row: np.ndarray,
    max_horizon_sec: np.ndarray,
    pool_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Vectorized exact continuous-time item trajectory scanner across other users' feeds.

    Strictly excludes same feed (fid_k == fid_0) and same named user (uid_0 != 0 and uid_k == uid_0),
    and restricts future observations to t_k <= t_0 + max_horizon_sec[row].
    """
    n = len(item)
    out = np.zeros((n, N_HAWKES_FEATURES), dtype=np.float32)
    if n == 0:
        return out

    order = np.lexsort((fid_row, ts_row, item))
    it_s = item[order]
    ts_s = ts_row[order]
    ui_s = uid_row[order]
    fi_s = fid_row[order]
    f5_s = f5[order].astype(np.float64)
    f4_s = f4[order].astype(np.float64)
    M_s = np.maximum(M_row[order].astype(np.float64), 1.0)
    hz_s = max_horizon_sec[order].astype(np.int64)
    pm_s = np.ones(n, dtype=bool) if pool_mask is None else pool_mask[order]

    change = np.empty(n, dtype=bool)
    change[0] = True
    change[1:] = it_s[1:] != it_s[:-1]
    starts = np.flatnonzero(change)
    ends = np.r_[starts[1:], n]

    out_s = np.zeros((n, N_HAWKES_FEATURES), dtype=np.float32)

    for a, b in zip(starts, ends):
        L = int(b - a)
        if L <= 1:
            continue
        t_blk = ts_s[a:b]
        u_blk = ui_s[a:b]
        fi_blk = fi_s[a:b]
        f5_blk = f5_s[a:b]
        f4_blk = f4_s[a:b]
        M_blk = M_s[a:b]
        hz_blk = hz_s[a:b]
        pm_blk = pm_s[a:b]

        p_idx = np.flatnonzero(pm_blk)
        if len(p_idx) == 0:
            continue
        tp = t_blk[p_idx]
        up = u_blk[p_idx]
        fip = fi_blk[p_idx]
        f5p = f5_blk[p_idx]
        Mp = M_blk[p_idx]

        for loc in range(L):
            t0 = t_blk[loc]
            u0 = u_blk[loc]
            fi0 = fi_blk[loc]
            v0 = f5_blk[loc]
            hz0 = hz_blk[loc]
            t_max = t0 + hz0

            out_s[a + loc, 0] = float(v0)
            out_s[a + loc, 1] = float(f4_blk[loc])
            out_s[a + loc, 2] = float(np.log1p(hz0 / 3600.0))
            out_s[a + loc, 3] = float(np.log1p(M_blk[loc]))

            out_s[a + loc, 4] = 1.0 if v0 <= 1e-6 else (2.0 if v0 >= 0.98 else 0.0)

            pos_prev = int(np.searchsorted(tp, t0 - 600, side='right')) - 1
            pre_vel = 0.0
            n_past = 0
            while pos_prev >= 0:
                if fip[pos_prev] != fi0 and (u0 == 0 or up[pos_prev] != u0):
                    dt_prev = float(t0 - tp[pos_prev])
                    if dt_prev <= 4 * 86400:
                        if n_past == 0:
                            df_prev = float(v0 - f5p[pos_prev])
                            out_s[a + loc, 5] = df_prev
                            out_s[a + loc, 6] = float(np.log1p(dt_prev / 60.0))
                            pre_vel = df_prev / max(dt_prev / 3600.0, 0.25)
                        n_past += 1
                    else:
                        break
                pos_prev -= 1
            out_s[a + loc, 7] = float(np.log1p(n_past))

            p_lo = int(np.searchsorted(tp, t0 + 600, side='left'))
            p_hi = int(np.searchsorted(tp, t_max, side='right'))
            if p_lo >= p_hi:
                continue

            p_after_t0 = int(np.searchsorted(tp, t0, side='right'))

            found_lags = [False] * len(FUT_LAGS_SEC)
            first_df = 0.0
            first_df4 = 0.0
            first_dt = 0.0
            first_k_idx = -1
            last_df = 0.0
            last_dt = 0.0
            max_df = -1e9
            min_df = 1e9
            n_fut = 0
            zero_streak = 0
            streak_alive = True

            for pk in range(p_lo, p_hi):
                if fip[pk] == fi0 or (u0 != 0 and up[pk] == u0):
                    continue
                dt = float(tp[pk] - t0)
                df = float(f5p[pk] - v0)
                if n_fut == 0:
                    first_df = df
                    first_df4 = float(f4_blk[p_idx[pk]] - f4_blk[loc])
                    first_dt = dt
                    first_k_idx = pk
                n_fut += 1
                last_df = df
                last_dt = dt
                if df > max_df:
                    max_df = df
                if df < min_df:
                    min_df = df
                if streak_alive:
                    if abs(df) < 1e-6:
                        zero_streak += 1
                    else:
                        streak_alive = False
                for li, lag_s in enumerate(FUT_LAGS_SEC):
                    if not found_lags[li] and dt >= lag_s:
                        found_lags[li] = True
                        out_s[a + loc, 8 + 2 * li] = df
                        out_s[a + loc, 9 + 2 * li] = float(np.log1p(dt / 60.0))

            if n_fut == 0:
                continue

            n_inter = 0
            inv_m_sum = 0.0
            for pk in range(p_after_t0, first_k_idx):
                if fip[pk] != fi0 and (u0 == 0 or up[pk] != u0):
                    n_inter += 1
                    inv_m_sum += 1.0 / Mp[pk]
            bayesian_attr = 1.0 / (1.0 + inv_m_sum * M_blk[loc])

            post_vel = first_df / max(first_dt / 3600.0, 0.25)
            vel_ratio = (post_vel - pre_vel) / (abs(pre_vel) + 0.005)

            exp_quantum = max(0.004, 0.04 * (1.0 - min(max(v0, 0.0), 0.95)))
            norm_first_df = first_df / exp_quantum
            first_jump_frac = first_df / max(max_df, 1e-5) if max_df > 1e-6 else 0.0

            out_s[a + loc, 20] = 1.0
            out_s[a + loc, 21] = float(np.log1p(n_fut))
            out_s[a + loc, 22] = float(zero_streak)
            out_s[a + loc, 23] = float(np.log1p(n_inter))
            out_s[a + loc, 24] = float(bayesian_attr * norm_first_df)
            out_s[a + loc, 25] = float(np.clip(vel_ratio, -20.0, 20.0))
            out_s[a + loc, 26] = float(np.clip(first_df4, 0.0, 1.0))
            out_s[a + loc, 27] = float(np.clip(first_df / max(first_df4, 5e-4), -50.0, 50.0))

    out[order] = out_s
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def _compute_split_hawkes(
    store: Path,
    tags: list[str],
    mode: str,
    seed: int = 20261204,
) -> dict[str, np.ndarray]:
    """Compute continuous-time Hawkes features across all feeds of a split (val/test/train)."""
    rng = np.random.default_rng(seed)
    items, tss, uids, fids, f5s, f4s, Ms, sizes = [], [], [], [], [], [], [], []
    for tg in tags:
        st = store / tg
        with np.load(st / 'feeds.npz') as f:
            fid = f['feed_id'].astype(np.int64)
            uid = f['user_id'].astype(np.int64)
            ts = f['ts'].astype(np.int64)
            coff = f['c_off'].astype(np.int64)
        with np.load(st / 'cand.npz') as c:
            item = c['item'].astype(np.int64)
            ff = c['f'].astype(np.float32)
        M = np.diff(coff).astype(np.int64)
        items.append(item)
        tss.append(np.repeat(ts, M))
        uids.append(np.repeat(uid, M))
        fids.append(np.repeat(fid, M))
        f5s.append(ff[:, 4])
        f4s.append(ff[:, 3])
        Ms.append(np.repeat(M, M))
        sizes.append(len(item))

    item_all = np.concatenate(items)
    ts_all = np.concatenate(tss)
    uid_all = np.concatenate(uids)
    fid_all = np.concatenate(fids)
    f5_all = np.concatenate(f5s)
    f4_all = np.concatenate(f4s)
    M_all = np.concatenate(Ms)
    n_tot = len(item_all)

    if mode in ('val_fresh', 'test'):
        hz = np.full(n_tot, 96 * 3600, dtype=np.int64)
        pool_m = np.ones(n_tot, dtype=bool)
    elif mode == 'val_k4':
        uf, inv = np.unique(fid_all, return_inverse=True)
        hz_f = rng.uniform(60.5 * 3600, 96.0 * 3600, size=len(uf)).astype(np.int64)
        hz = hz_f[inv]
        pool_m = np.ones(n_tot, dtype=bool)
    elif mode == 'val_k7':
        uf, inv = np.unique(fid_all, return_inverse=True)
        hz_f = rng.uniform(0.0, 60.5 * 3600, size=len(uf)).astype(np.int64)
        hz = hz_f[inv]
        pool_m = np.ones(n_tot, dtype=bool)
    else:
        uf, inv = np.unique(fid_all, return_inverse=True)
        in_pool_f = rng.random(len(uf)) < 0.032
        hz_f = rng.uniform(0.0, 96.0 * 3600, size=len(uf)).astype(np.int64)
        hz = hz_f[inv]
        pool_m = in_pool_f[inv]

    feats = compute_hawkes_trajectory_features(item_all, ts_all, uid_all, fid_all, f5_all, f4_all, M_all, hz, pool_m)
    res = {}
    off = 0
    for tg, sz in zip(tags, sizes):
        res[tg] = feats[off : off + sz]
        off += sz
    return res


def build_and_train_hawkes(store: Path, out_dir: Path, tag: str = 'f5_hawkes_v3', seed: int = 82) -> dict:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    tr_tags = LN_D.train_tags()

    if not (store / 'val/f5_hawkes_28d_k7.npy').exists():
        print('[hawkes] Computing val (fresh, k4, k7) & test continuous-time f5(t) trajectories...', flush=True)
        for mode, fname in (
            ('val_fresh', 'f5_hawkes_28d.npy'),
            ('val_k4', 'f5_hawkes_28d_k4.npy'),
            ('val_k7', 'f5_hawkes_28d_k7.npy'),
        ):
            d = _compute_split_hawkes(store, ['val'], mode, seed=seed + 10)
            np.save(store / 'val' / fname, d['val'].astype(np.float16))
        dt = _compute_split_hawkes(store, ['test'], 'test', seed=seed + 20)
        np.save(store / 'test/f5_hawkes_28d.npy', dt['test'].astype(np.float16))

    if not (store / tr_tags[-1] / 'f5_hawkes_28d_e0.npy').exists():
        print('[hawkes] Computing density-matched train continuous-time f5(t) trajectories...', flush=True)

        for gi in range(0, len(tr_tags), 4):
            grp = tr_tags[gi : gi + 4]
            dg = _compute_split_hawkes(store, grp, 'train', seed=seed + 100 + gi)
            for tg, arr in dg.items():
                np.save(store / tg / 'f5_hawkes_28d_e0.npy', arr.astype(np.float16))
            print(
                f'  [hawkes] train group {gi // 4 + 1}/{(len(tr_tags) + 3) // 4} done ({time.time() - t0:.1f}s)',
                flush=True,
            )

    X_l, y_l, uid_l, fid_l = [], [], [], []
    for tg in tr_tags:
        st = store / tg
        dom = np.load(st / 'dom_e11.npy')
        hold = np.load(st / 'hold_e11.npy').astype(bool)
        with np.load(st / 'feeds.npz') as f:
            fid, uid, coff = f['feed_id'], f['user_id'], f['c_off']
        with np.load(st / 'cand.npz') as c:
            tgt = c['tgt'].astype(np.int8)
        M = np.diff(coff)
        sel_f = (dom > 0.5) & (~hold)
        if not sel_f.any():
            continue
        sel_r = np.repeat(sel_f, M)
        hk = np.asarray(np.load(st / 'f5_hawkes_28d_e0.npy', mmap_mode='r')[sel_r], dtype=np.float32)
        has_fut = hk[:, 20] > 0.5
        if not has_fut.any():
            continue
        X_l.append(hk[has_fut])
        y_l.append(tgt[sel_r][has_fut])
        uid_l.append(np.repeat(uid, M)[sel_r][has_fut])
        fid_l.append(np.repeat(fid, M)[sel_r][has_fut])

    X_tr = np.vstack(X_l)
    y_tr = (np.concatenate(y_l) > 0).astype(np.int32)
    uid_tr = np.concatenate(uid_l)
    fid_tr = np.concatenate(fid_l)
    print(
        f'[hawkes] Training full-vs-context LightGBM log-odds delta on {len(y_tr):,} covered train rows (CTR={y_tr.mean():.4f})',
        flush=True,
    )

    fold0 = _user_oof_mask(uid_tr, fid_tr, 0)
    n_jobs = max(1, min(16, os.cpu_count() or 8))
    ctx_cols = list(range(8))

    def _fit_pair(tr_m, va_m, fk):
        kw = dict(
            objective='binary',
            n_estimators=1200,
            learning_rate=0.03,
            num_leaves=63,
            max_depth=7,
            min_child_samples=300,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=5.0,
            reg_lambda=20.0,
            random_state=seed + fk,
            n_jobs=n_jobs,
            verbose=-1,
        )
        m_full = lgb.LGBMClassifier(**kw)
        m_full.fit(
            X_tr[tr_m],
            y_tr[tr_m],
            eval_set=[(X_tr[va_m], y_tr[va_m])],
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )
        m_ctx = lgb.LGBMClassifier(**kw)
        m_ctx.fit(
            X_tr[tr_m][:, ctx_cols],
            y_tr[tr_m],
            eval_set=[(X_tr[va_m][:, ctx_cols], y_tr[va_m])],
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )
        return m_full, m_ctx

    models = [_fit_pair(~fold0, fold0, 0), _fit_pair(fold0, ~fold0, 1)]

    def _score_logodds(X: np.ndarray) -> np.ndarray:
        has_f = X[:, 20] > 0.5
        out = np.zeros(len(X), dtype=np.float64)
        if not has_f.any():
            return out
        Xf = X[has_f]
        tot = np.zeros(len(Xf), dtype=np.float64)
        for mf, mc in models:
            pf = np.clip(mf.predict_proba(Xf)[:, 1], 1e-6, 1.0 - 1e-6)
            pc = np.clip(mc.predict_proba(Xf[:, ctx_cols])[:, 1], 1e-6, 1.0 - 1e-6)
            tot += 0.5 * (np.log(pf / (1.0 - pf)) - np.log(pc / (1.0 - pc)))
        out[has_f] = tot
        return out

    metrics = {}
    with np.load(store / 'val/feeds.npz') as f:
        va_fid, va_uid, va_ts, va_coff = f['feed_id'], f['user_id'], f['ts'], f['c_off']
    with np.load(store / 'val/cand.npz') as c:
        va_item, va_tgt = c['item'], c['tgt'].astype(np.float64)
    va_M = np.diff(va_coff)
    va_code = np.repeat(np.arange(len(va_fid), dtype=np.int64), va_M)
    va_sc = scored_feed_mask(va_fid, va_uid, va_ts)
    va_fids = np.repeat(va_fid, va_M)

    for rname, fname in (
        ('val', 'f5_hawkes_28d.npy'),
        ('val_k4', 'f5_hawkes_28d_k4.npy'),
        ('val_k7', 'f5_hawkes_28d_k7.npy'),
    ):
        Xv = np.asarray(np.load(store / 'val' / fname), dtype=np.float32)
        sc = _score_logodds(Xv)
        cov = float((Xv[:, 20] > 0.5).mean())
        pl.DataFrame({'feed_id': va_fids, 'item_id': va_item, 'score': sc.astype(np.float32)}).write_parquet(
            out_dir / f'{tag}_{rname}.parquet'
        )
        metrics[rname] = {'coverage': round(cov, 4), 'std_covered': round(float(sc[Xv[:, 20] > 0.5].std()), 4)}

    with np.load(store / 'test/feeds.npz') as f:
        te_fid, te_coff = f['feed_id'], f['c_off']
    with np.load(store / 'test/cand.npz') as c:
        te_item = c['item']
    te_M = np.diff(te_coff)
    Xt = np.asarray(np.load(store / 'test/f5_hawkes_28d.npy'), dtype=np.float32)
    sct = _score_logodds(Xt)
    pl.DataFrame(
        {'feed_id': np.repeat(te_fid, te_M), 'item_id': te_item, 'score': sct.astype(np.float32)}
    ).write_parquet(out_dir / f'{tag}_test.parquet')
    metrics['test'] = {
        'coverage': round(float((Xt[:, 20] > 0.5).mean()), 4),
        'std_covered': round(float(sct[Xt[:, 20] > 0.5].std()), 4),
    }

    res = {'tag': tag, 'n_features': N_HAWKES_FEATURES, 'metrics': metrics, 'elapsed_sec': round(time.time() - t0, 1)}
    (out_dir / f'result_{tag}.json').write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--store', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--tag', default='f5_hawkes_v3')
    ap.add_argument('--seed', type=int, default=82)
    args = ap.parse_args()
    build_and_train_hawkes(Path(args.store), Path(args.out_dir), tag=args.tag, seed=args.seed)


if __name__ == '__main__':
    main()
