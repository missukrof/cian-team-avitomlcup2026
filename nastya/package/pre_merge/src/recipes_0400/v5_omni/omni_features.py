from __future__ import annotations

import numpy as np
import polars as pl

N_OMNI_CTX = 16
N_OMNI_FUT = 16


def _z_within_slice(x: np.ndarray) -> np.ndarray:
    if len(x) <= 1:
        return np.zeros_like(x, dtype=np.float32)
    mu = float(x.mean())
    sd = float(x.std())
    if sd < 1e-6:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - mu) / sd).astype(np.float32)


def compute_omni_ctx_features(
    c_emb: np.ndarray,
    h_emb: np.ndarray,
    u_emb: np.ndarray,
    c_off: np.ndarray,
    h_off: np.ndarray,
    c_cat: np.ndarray,
    c_f: np.ndarray,
    h_cat: np.ndarray,
    h_type: np.ndarray,
    c_has_emb: np.ndarray | None = None,
    h_has_emb: np.ndarray | None = None,
) -> np.ndarray:
    """Compute 16-d leak-free structural/competition features (L22, L25, H17, H21, H24).

    Args:
        c_emb: [N_c, 128] float32 unit-normalized candidate embeddings (zeros if missing).
        h_emb: [N_h, 128] float32 unit-normalized history embeddings (zeros if missing).
        u_emb: [N_f, 128] float32 unit-normalized user embeddings.
        c_off: [N_f + 1] int64 candidate offsets.
        h_off: [N_f + 1] int64 history offsets.
        c_cat: [N_c] int category IDs.
        c_f:   [N_c, 5] float32 raw f1..f5.
        h_cat: [N_h] int history category IDs (newest-first, index 0 = most recent).
        h_type: [N_h] int history event types.
    Returns:
        [N_c, 16] float16 array.
    """
    nf = len(c_off) - 1
    nc = int(c_off[-1])
    out = np.zeros((nc, N_OMNI_CTX), dtype=np.float32)

    for i in range(nf):
        a, b = int(c_off[i]), int(c_off[i + 1])
        ha, hb = int(h_off[i]), int(h_off[i + 1])
        m = b - a
        if m == 0:
            continue

        ce = c_emb[a:b].astype(np.float32)
        ce_n = np.linalg.norm(ce, axis=1, keepdims=True)
        ce = np.where(ce_n > 1e-8, ce / np.maximum(ce_n, 1e-8), 0.0)
        if c_has_emb is not None:
            ce = np.where(c_has_emb[a:b, None], ce, 0.0)
        cc = c_cat[a:b]
        cf = c_f[a:b]

        cen = ce.mean(axis=0)
        cn = float(np.linalg.norm(cen))
        out[a:b, 7] = (ce @ (cen / cn)) if cn > 1e-8 else 0.0

        sim_cc = ce @ ce.T
        ndup = np.maximum((sim_cc >= 0.95).sum(axis=1) - 1, 0)
        out[a:b, 9] = np.log1p(ndup).astype(np.float32)

        for cv in np.unique(cc):
            idx = np.flatnonzero(cc == cv)
            v = ce[idx].mean(axis=0)
            vn = float(np.linalg.norm(v))
            if vn > 1e-8:
                out[a + idx, 8] = ce[idx] @ (v / vn)
            out[a + idx, 10] = _z_within_slice(cf[idx, 0])
            out[a + idx, 11] = _z_within_slice(cf[idx, 3])
            out[a + idx, 12] = _z_within_slice(cf[idx, 4])

        u = u_emb[i].astype(np.float32)
        un = float(np.linalg.norm(u))
        u = (u / un) if un > 1e-8 else np.zeros_like(u)
        out[a:b, 13] = ce @ u

        hlen = hb - ha
        if hlen > 0:
            he = h_emb[ha:hb].astype(np.float32)
            he_n = np.linalg.norm(he, axis=1, keepdims=True)
            he = np.where(he_n > 1e-8, he / np.maximum(he_n, 1e-8), 0.0)
            if h_has_emb is not None:
                he = np.where(h_has_emb[ha:hb, None], he, 0.0)

            h_mean = he.mean(axis=0)
            hn = float(np.linalg.norm(h_mean))
            if hn > 1e-8:
                hu = h_mean / hn
                u_orth = u - float(np.dot(u, hu)) * hu
                uon = float(np.linalg.norm(u_orth))
                if uon > 1e-8:
                    out[a:b, 14] = ce @ (u_orth / uon)
            else:
                out[a:b, 14] = out[a:b, 13]

            S = ce @ he.T
            if h_has_emb is not None:
                S[:, ~h_has_emb[ha:hb]] = -1.0
            j_best = S.argmax(axis=1)
            mc = S[np.arange(m), j_best]
            out[a:b, 0] = mc
            out[a:b, 1] = S[:, : min(5, hlen)].max(axis=1)
            out[a:b, 2] = S[:, : min(20, hlen)].max(axis=1)
            out[a:b, 3] = np.log1p(j_best).astype(np.float32) / 5.55
            out[a:b, 4] = h_type[ha:hb][j_best].astype(np.float32) / 10.0

            _, ginv, gcnt = np.unique(j_best, return_inverse=True, return_counts=True)
            out[a:b, 5] = np.log1p(gcnt[ginv]).astype(np.float32)
            ord_s = np.lexsort((-mc, j_best))
            rr = np.empty(m, dtype=np.float32)
            st = 0
            js = j_best[ord_s]
            for t in range(m):
                if t > 0 and js[t] != js[t - 1]:
                    st = t
                rr[ord_s[t]] = float(t - st) / max(1.0, float(gcnt[ginv[ord_s[t]]] - 1))
            out[a:b, 6] = rr

            hc = h_cat[ha:hb]
            diff_pos = np.flatnonzero(hc != hc[0])
            streak_len = int(diff_pos[0]) if len(diff_pos) > 0 else hlen
            out[a:b, 15] = np.where(cc == hc[0], np.log1p(streak_len), 0.0).astype(np.float32)
        else:
            out[a:b, 3] = 1.0
            out[a:b, 14] = out[a:b, 13]

    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float16)


def compute_omni_fut_features(
    c_item: np.ndarray,
    c_ts: np.ndarray,
    c_f1: np.ndarray,
    c_f5: np.ndarray,
    c_uid: np.ndarray,
    h_item: np.ndarray,
    h_ts: np.ndarray,
    h_pos: np.ndarray,
    h_uid: np.ndarray,
    h_type: np.ndarray | None = None,
    h_src: np.ndarray | None = None,
    c_uemb: np.ndarray | None = None,
    h_uemb: np.ndarray | None = None,
    *,
    max_horizon_sec: int = 86400 * 3,
) -> np.ndarray:
    """Compute 16-d within-split future trajectory, cross-feed leak & test-week audience centroid features.

    Strictly within the same split (no label leakage!). On train, pass feeds from a 1-3 day window
    matching val/test split duration so coverage matches val/test density!
    Columns 10..15:
      10: log1p(count in OTHER users' later history head pos<6)
      11: log1p(count in OTHER users' later history any pos)
      12: recency_later_hist_head = exp(-min_dt_min / 60.0) (0 if absent, ~1.0 if within minutes!)
      13: log1p(count in OTHER users' later history feed clicks: type==1 & src==1)
      14: aud_cos_u = cos(u_emb(u), mean_{v!=u, i in H_v} u_emb(v)) — test-week cold-item audience profile!
      15: log_aud_n = log1p(n_other_users_with_item_in_hist)

    Returns:
        [N_c, 16] float16 array.
    """
    n = len(c_item)
    out = np.zeros((n, N_OMNI_FUT), dtype=np.float32)
    if n == 0:
        return out.astype(np.float16)

    df = pl.DataFrame(
        {
            'r': np.arange(n, dtype=np.int64),
            'it': c_item.astype(np.int64),
            'ts': c_ts.astype(np.int64),
            'f1': c_f1.astype(np.float32),
            'f5': c_f5.astype(np.float32),
        }
    ).sort(['it', 'ts', 'r'])

    df = df.with_columns(
        [
            pl.col('ts').shift(-1).over('it').alias('ts_next'),
            pl.col('f5').shift(-1).over('it').alias('f5_next'),
            pl.col('ts').shift(1).over('it').alias('ts_prev'),
            pl.col('f5').shift(1).over('it').alias('f5_prev'),
            pl.col('f1').n_unique().over('it').alias('f1_nu'),
            pl.len().over('it').alias('it_cnt'),
        ]
    ).sort('r')

    ts_n = df['ts_next'].to_numpy()
    f5_n = df['f5_next'].to_numpy()
    ts_p = df['ts_prev'].to_numpy()
    f5_p = df['f5_prev'].to_numpy()

    dt_n = np.where(np.isfinite(ts_n), ts_n - c_ts, -1.0)
    has_n = (dt_n > 0) & (dt_n <= max_horizon_sec)
    df5_n = np.where(has_n, f5_n - c_f5, 0.0)
    out[:, 0] = has_n.astype(np.float32)
    out[:, 1] = np.where(has_n, np.log1p(np.maximum(dt_n, 0.0) / 60.0), 0.0)
    out[:, 2] = np.clip(df5_n, -5.0, 5.0)
    out[:, 3] = np.clip(np.maximum(df5_n, 0.0), 0.0, 5.0)
    out[:, 4] = np.clip(np.minimum(df5_n, 0.0), -5.0, 0.0)
    out[:, 5] = np.clip(np.where(has_n, df5_n / np.maximum(dt_n / 3600.0, 0.1), 0.0), -10.0, 10.0)

    dt_p = np.where(np.isfinite(ts_p), c_ts - ts_p, -1.0)
    has_p = (dt_p > 0) & (dt_p <= max_horizon_sec)
    df5_p = np.where(has_p, c_f5 - f5_p, 0.0)
    out[:, 6] = has_p.astype(np.float32)
    out[:, 7] = np.where(has_p, np.log1p(np.maximum(dt_p, 0.0) / 60.0), 0.0)
    out[:, 8] = np.clip(df5_p, -5.0, 5.0)

    f1_const = (df['it_cnt'].to_numpy() >= 3) & (df['f1_nu'].to_numpy() == 1)
    out[:, 9] = f1_const.astype(np.float32)

    if len(h_item) > 0:
        cols_h = {
            'it': h_item.astype(np.int64),
            'hts': h_ts.astype(np.int64),
            'hpos': h_pos.astype(np.int32),
            'huid': h_uid.astype(np.int64),
        }
        if h_type is not None and h_src is not None and len(h_type) == len(h_item):
            cols_h['clk11'] = (h_type == 1) & (h_src == 1)
        else:
            cols_h['clk11'] = np.zeros(len(h_item), dtype=bool)
        hdf = pl.DataFrame(cols_h)
        h_head = hdf.filter(pl.col('hpos') < 6)
        h_clk11 = hdf.filter(pl.col('clk11'))

        for col_idx, sub_df, track_recency in ((10, h_head, True), (11, hdf, False), (13, h_clk11, False)):
            if sub_df.height == 0:
                continue
            grp = sub_df.sort(['it', 'hts']).group_by('it', maintain_order=True).agg([pl.col('hts'), pl.col('huid')])
            it_arr = grp['it'].to_numpy()
            ts_lists = grp['hts'].to_list()
            uid_lists = grp['huid'].to_list()
            ev_map = {
                int(k): (np.asarray(tv, dtype=np.int64), np.asarray(uv, dtype=np.int64))
                for k, tv, uv in zip(it_arr, ts_lists, uid_lists)
            }
            cnt_after = np.zeros(n, dtype=np.float32)
            rec_head = np.zeros(n, dtype=np.float32) if track_recency else None
            for idx_c in range(n):
                pair = ev_map.get(int(c_item[idx_c]))
                if pair is not None:
                    arr_t, arr_u = pair
                    t_c = int(c_ts[idx_c])
                    u_c = int(c_uid[idx_c])
                    lo = int(np.searchsorted(arr_t, t_c, side='right'))
                    hi = int(np.searchsorted(arr_t, t_c + max_horizon_sec, side='right'))
                    if hi > lo:
                        if u_c > 0:
                            mask_o = arr_u[lo:hi] != u_c
                            c_val = int(np.count_nonzero(mask_o))
                            if c_val > 0:
                                cnt_after[idx_c] = float(c_val)
                                if track_recency:
                                    first_dt_min = float(arr_t[lo:hi][mask_o][0] - t_c) / 60.0
                                    rec_head[idx_c] = float(np.exp(-first_dt_min / 60.0))
                        else:
                            cnt_after[idx_c] = float(hi - lo)
                            if track_recency:
                                first_dt_min = float(arr_t[lo] - t_c) / 60.0
                                rec_head[idx_c] = float(np.exp(-first_dt_min / 60.0))
            out[:, col_idx] = np.log1p(cnt_after)
            if track_recency:
                out[:, 12] = rec_head

        if c_uemb is not None and h_uemb is not None and len(h_uemb) == len(h_item):
            hu_norm = h_uemb.astype(np.float32)
            hn = np.linalg.norm(hu_norm, axis=1, keepdims=True)
            hu_norm = np.where(hn > 1e-8, hu_norm / np.maximum(hn, 1e-8), 0.0)
            valid_hu = hn[:, 0] > 1e-8
            if valid_hu.any():
                pair_df = pl.DataFrame(
                    {
                        'idx': np.flatnonzero(valid_hu).astype(np.int64),
                        'it': h_item[valid_hu].astype(np.int64),
                        'u': np.where(
                            h_uid[valid_hu] > 0,
                            h_uid[valid_hu].astype(np.int64),
                            -np.arange(1, int(valid_hu.sum()) + 1, dtype=np.int64),
                        ),
                    }
                ).unique(subset=['it', 'u'], keep='first')
                k_idx = pair_df['idx'].to_numpy()
                k_it = pair_df['it'].to_numpy()
                k_u = pair_df['u'].to_numpy()

                u_items, inv_it = np.unique(k_it, return_inverse=True)
                aud_sum = np.zeros((len(u_items), hu_norm.shape[1]), dtype=np.float32)
                np.add.at(aud_sum, inv_it, hu_norm[k_idx])
                aud_cnt = np.bincount(inv_it, minlength=len(u_items)).astype(np.int32)

                pos_m = k_u > 0
                own_set = set(zip(k_it[pos_m].tolist(), k_u[pos_m].tolist()))

                cu = c_uemb.astype(np.float32)
                cn_u = np.linalg.norm(cu, axis=1, keepdims=True)
                cu = np.where(cn_u > 1e-8, cu / np.maximum(cn_u, 1e-8), 0.0)

                pos_in_u = np.searchsorted(u_items, c_item.astype(np.int64))
                matched = (
                    (pos_in_u < len(u_items))
                    & (u_items[np.minimum(pos_in_u, len(u_items) - 1)] == c_item.astype(np.int64))
                    & (cn_u[:, 0] > 1e-8)
                )
                for idx_c in np.flatnonzero(matched):
                    ui = int(pos_in_u[idx_c])
                    s_vec = aud_sum[ui]
                    cnt_i = int(aud_cnt[ui])
                    u_c = int(c_uid[idx_c])
                    if u_c > 0 and (int(c_item[idx_c]), u_c) in own_set:
                        s_vec = s_vec - cu[idx_c]
                        cnt_i -= 1
                    if cnt_i > 0:
                        sn = float(np.linalg.norm(s_vec))
                        if sn > 1e-8:
                            out[idx_c, 14] = float(np.dot(cu[idx_c], s_vec) / sn)
                        out[idx_c, 15] = float(np.log1p(cnt_i))

    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float16)
