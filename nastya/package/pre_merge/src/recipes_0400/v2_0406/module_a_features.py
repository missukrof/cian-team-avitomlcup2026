from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np

from recipes_0400.common.constants import AGE_PROX_TOL, GAP_DAYS, moscow_day, user_group_key

MODA_NAMES = [
    'loo_f1_mean',
    'f1_minus_loo',
    'loo_f1_std',
    'loo_f2_mean',
    'f2_minus_loo',
    'loo_f2_std',
    'loo_f3_mean',
    'f3_minus_loo',
    'loo_f3_std',
    'log1p_loo_cnt',
    'has_later',
    'log1p_dt_last_h',
    'log1p_dt_next_h',
    'df5_last',
    'df5_next',
    'df5_ge12h',
    'is_df5_zero_ge12h',
    'is_df5_pos_ge12h',
    'f5_last_val',
    'log1p_fut_cnt',
    'dup_nbr_df5_mean',
    'dup_nbr_has_later',
    'log1p_dup_cnt',
    'dup_pct_f1',
    'dup_pct_f3',
    'dup_pct_f5',
    'dup_is_top_f1',
    'dup_f1_gap',
    'wcat_rank_f1',
    'wcat_rank_f3',
]
N_MODA_FEATURES = len(MODA_NAMES)
MODA_FUT_SLICE = slice(10, 22)
N_TRAIN_WORLDS = 75
LAG_12H_SEC = 43200


def _hash_world(feed_id: np.ndarray, n_worlds: int = N_TRAIN_WORLDS, seed: int = 0) -> np.ndarray:
    """Deterministic SplitMix64 world assignment (test-density matched 1/75 worlds on train)."""
    mask64 = (1 << 64) - 1
    c = np.uint64((0x9E3779B97F4A7C15 * (seed + 1)) & mask64)
    x = feed_id.astype(np.uint64) + c
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    x = x ^ (x >> np.uint64(31))
    return (x % np.uint64(n_worlds)).astype(np.int32)


def _island_id(ts: np.ndarray, is_train: bool) -> np.ndarray:
    if not is_train:
        return np.zeros(len(ts), dtype=np.int32)
    days = moscow_day(ts)
    return (days >= GAP_DAYS[0]).astype(np.int32)


def compute_loo_f123(
    item_id: np.ndarray,
    person_key: np.ndarray,
    world_key: np.ndarray,
    f_mat: np.ndarray,
) -> np.ndarray:
    n = len(item_id)
    out = np.zeros((n, 10), dtype=np.float32)
    if n == 0:
        return out

    f1 = np.nan_to_num(f_mat[:, 0].astype(np.float64), nan=0.0)
    f2 = np.nan_to_num(f_mat[:, 1].astype(np.float64), nan=0.0)
    f3 = np.nan_to_num(f_mat[:, 2].astype(np.float64), nan=0.0)

    ord_idx = np.lexsort((person_key, item_id, world_key))
    wk_s = world_key[ord_idx]
    it_s = item_id[ord_idx]
    pk_s = person_key[ord_idx]
    f1_s, f2_s, f3_s = f1[ord_idx], f2[ord_idx], f3[ord_idx]

    new_wi = np.empty(n, dtype=bool)
    new_wi[0] = True
    new_wi[1:] = (wk_s[1:] != wk_s[:-1]) | (it_s[1:] != it_s[:-1])
    wi_starts = np.flatnonzero(new_wi)
    wi_gid = np.cumsum(new_wi) - 1
    n_wi = len(wi_starts)

    new_wip = new_wi.copy()
    new_wip[1:] |= pk_s[1:] != pk_s[:-1]
    wip_gid = np.cumsum(new_wip) - 1
    n_wip = int(wip_gid[-1]) + 1

    cnt_wi = np.bincount(wi_gid, minlength=n_wi).astype(np.float64)

    cnt_wip = np.bincount(wip_gid, minlength=n_wip).astype(np.float64)

    loo_cnt = cnt_wi[wi_gid] - cnt_wip[wip_gid]
    valid = loo_cnt > 0.5
    denom = np.maximum(loo_cnt, 1.0)

    res_s = np.zeros((n, 10), dtype=np.float32)
    for k, fk_s in enumerate((f1_s, f2_s, f3_s)):
        sum_wi = np.bincount(wi_gid, weights=fk_s, minlength=n_wi)
        sq_wi = np.bincount(wi_gid, weights=fk_s * fk_s, minlength=n_wi)
        sum_wip = np.bincount(wip_gid, weights=fk_s, minlength=n_wip)
        sq_wip = np.bincount(wip_gid, weights=fk_s * fk_s, minlength=n_wip)

        l_sum = sum_wi[wi_gid] - sum_wip[wip_gid]
        l_sq = sq_wi[wi_gid] - sq_wip[wip_gid]
        l_mu = np.where(valid, l_sum / denom, 0.0)
        l_var = np.where(valid & (loo_cnt > 1.5), np.maximum(l_sq / denom - l_mu * l_mu, 0.0), 0.0)
        l_sd = np.sqrt(l_var)
        diff = np.where(valid, fk_s - l_mu, 0.0)

        res_s[:, 3 * k + 0] = l_mu.astype(np.float32)
        res_s[:, 3 * k + 1] = diff.astype(np.float32)
        res_s[:, 3 * k + 2] = l_sd.astype(np.float32)

    res_s[:, 9] = np.log1p(np.maximum(loo_cnt, 0.0)).astype(np.float32)
    out[ord_idx] = res_s
    return out


def compute_future_f5_12h(
    item_id: np.ndarray,
    person_key: np.ndarray,
    world_key: np.ndarray,
    row_ts: np.ndarray,
    f5: np.ndarray,
    *,
    max_horizon_sec: np.ndarray | None = None,
) -> np.ndarray:
    n = len(item_id)
    out = np.zeros((n, 10), dtype=np.float32)
    if n == 0:
        return out

    f5_clean = np.nan_to_num(f5.astype(np.float64), nan=0.0)

    ord_idx = np.lexsort((row_ts, item_id, world_key))
    wk_s = world_key[ord_idx]
    it_s = item_id[ord_idx]
    ts_s = row_ts[ord_idx]
    pk_s = person_key[ord_idx]
    f5_s = f5_clean[ord_idx]
    hmax_s = None if max_horizon_sec is None else max_horizon_sec[ord_idx]

    new_g = np.empty(n, dtype=bool)
    new_g[0] = True
    new_g[1:] = (wk_s[1:] != wk_s[:-1]) | (it_s[1:] != it_s[:-1])
    starts = np.flatnonzero(new_g)
    ends = np.append(starts[1:], n)

    res_s = np.zeros((n, 10), dtype=np.float32)

    res_s[:, 8] = f5_s.astype(np.float32)

    for st, en in zip(starts, ends):
        g_len = en - st
        if g_len <= 1:
            continue
        t_g = ts_s[st:en]
        p_g = pk_s[st:en]
        v_g = f5_s[st:en]
        h_g = None if hmax_s is None else hmax_s[st:en]

        for i in range(g_len - 1):
            ti = int(t_g[i])
            pi = int(p_g[i])
            vi = float(v_g[i])
            hi_lim = None if h_g is None else int(h_g[i])

            first_j = -1
            last_j = -1
            ge12_j = -1
            fut_cnt = 0
            for j in range(i + 1, g_len):
                dt = int(t_g[j]) - ti
                if dt <= 0:
                    continue
                if hi_lim is not None and dt > hi_lim:
                    break
                if int(p_g[j]) == pi:
                    continue
                fut_cnt += 1
                if first_j == -1:
                    first_j = j
                if ge12_j == -1 and dt >= LAG_12H_SEC:
                    ge12_j = j
                last_j = j

            if fut_cnt == 0:
                continue

            dt_next = float(int(t_g[first_j]) - ti)
            dt_last = float(int(t_g[last_j]) - ti)
            df_next = float(v_g[first_j]) - vi
            df_last = float(v_g[last_j]) - vi

            row_out = res_s[st + i]
            row_out[0] = 1.0
            row_out[1] = np.log1p(dt_last / 3600.0)
            row_out[2] = np.log1p(dt_next / 3600.0)
            row_out[3] = df_last
            row_out[4] = df_next
            if ge12_j != -1:
                df_12 = float(v_g[last_j]) - vi
                row_out[5] = df_12
                row_out[6] = 1.0 if abs(df_12) <= 1e-6 else 0.0
                row_out[7] = 1.0 if df_12 > 1e-6 else 0.0
            row_out[8] = float(v_g[last_j])
            row_out[9] = np.log1p(float(fut_cnt))

    out[ord_idx] = res_s
    return out


def compute_dup_group_and_wcat(
    c_off: np.ndarray,
    cat: np.ndarray,
    f_mat: np.ndarray,
    has_later: np.ndarray,
    df5_last: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(cat)
    pack_knn = np.zeros((n, 2), dtype=np.float32)
    micro = np.zeros((n, 8), dtype=np.float32)
    if n == 0:
        return pack_knn, micro

    f1 = np.nan_to_num(f_mat[:, 0].astype(np.float32), nan=0.0)
    f3 = np.nan_to_num(f_mat[:, 2].astype(np.float32), nan=0.0)
    f4 = np.nan_to_num(f_mat[:, 3].astype(np.float32), nan=0.0)
    f5 = np.nan_to_num(f_mat[:, 4].astype(np.float32), nan=0.0)

    nf = len(c_off) - 1
    for fi in range(nf):
        a, b = int(c_off[fi]), int(c_off[fi + 1])
        m = b - a
        if m <= 0:
            continue
        c_f = cat[a:b]
        f1_f = f1[a:b]
        f3_f = f3[a:b]
        f4_f = f4[a:b]
        f5_f = f5[a:b]
        hl_f = has_later[a:b]
        df_f = df5_last[a:b]

        ord_c = np.argsort(c_f, kind='mergesort')
        c_s = c_f[ord_c]
        c_cuts = np.flatnonzero(np.concatenate(([True], c_s[1:] != c_s[:-1], [True])))

        for ci in range(len(c_cuts) - 1):
            g_idx = ord_c[c_cuts[ci] : c_cuts[ci + 1]]
            g_len = len(g_idx)
            if g_len == 1:
                idx0 = a + g_idx[0]
                micro[idx0, 0] = np.log1p(1.0)
                micro[idx0, 1] = 0.5
                micro[idx0, 2] = 0.5
                micro[idx0, 3] = 0.5
                micro[idx0, 4] = 1.0
                micro[idx0, 5] = 0.0
                micro[idx0, 6] = 0.5
                micro[idx0, 7] = 0.5
                continue

            gf1 = f1_f[g_idx]
            gf3 = f3_f[g_idx]
            gf4 = f4_f[g_idx]
            gf5 = f5_f[g_idx]
            ghl = hl_f[g_idx]
            gdf = df_f[g_idx]

            denom_c = float(g_len - 1)
            rk1 = np.empty(g_len, dtype=np.float32)
            rk1[np.argsort(gf1, kind='mergesort')] = np.arange(g_len, dtype=np.float32) / denom_c
            rk3 = np.empty(g_len, dtype=np.float32)
            rk3[np.argsort(gf3, kind='mergesort')] = np.arange(g_len, dtype=np.float32) / denom_c
            micro[a + g_idx, 6] = rk1
            micro[a + g_idx, 7] = rk3

            ord_4 = np.argsort(gf4, kind='mergesort')
            f4_s = gf4[ord_4]
            p_cuts = np.flatnonzero(np.concatenate(([True], np.diff(f4_s) > AGE_PROX_TOL, [True])))
            for pi in range(len(p_cuts) - 1):
                p_loc = ord_4[p_cuts[pi] : p_cuts[pi + 1]]
                p_len = len(p_loc)
                p_global = a + g_idx[p_loc]
                micro[p_global, 0] = np.log1p(float(p_len))
                if p_len == 1:
                    micro[p_global[0], 1:5] = (0.5, 0.5, 0.5, 1.0)
                    micro[p_global[0], 5] = 0.0
                    continue

                pf1 = gf1[p_loc]
                pf3 = gf3[p_loc]
                pf5 = gf5[p_loc]
                phl = ghl[p_loc]
                pdf = gdf[p_loc]

                denom_p = float(p_len - 1)
                pr1 = np.empty(p_len, dtype=np.float32)
                pr1[np.argsort(pf1, kind='mergesort')] = np.arange(p_len, dtype=np.float32) / denom_p
                pr3 = np.empty(p_len, dtype=np.float32)
                pr3[np.argsort(pf3, kind='mergesort')] = np.arange(p_len, dtype=np.float32) / denom_p
                pr5 = np.empty(p_len, dtype=np.float32)
                pr5[np.argsort(pf5, kind='mergesort')] = np.arange(p_len, dtype=np.float32) / denom_p
                f1_max = float(pf1.max())

                micro[p_global, 1] = pr1
                micro[p_global, 2] = pr3
                micro[p_global, 3] = pr5
                micro[p_global, 4] = (pf1 >= f1_max - 1e-7).astype(np.float32)
                micro[p_global, 5] = pf1 - f1_max

                tot_hl = float(phl.sum())
                tot_df = float((pdf * phl).sum())
                other_hl = tot_hl - phl
                other_df = tot_df - (pdf * phl)
                pack_knn[p_global, 0] = np.where(other_hl > 0.5, other_df / np.maximum(other_hl, 1.0), 0.0)
                pack_knn[p_global, 1] = other_hl / float(p_len - 1)

    return pack_knn, micro


def compute_module_a_for_arrays(
    feed_id: np.ndarray,
    user_id: np.ndarray,
    ts: np.ndarray,
    c_off: np.ndarray,
    item_id: np.ndarray,
    cat: np.ndarray,
    f_mat: np.ndarray,
    *,
    is_train: bool,
    n_train_worlds: int = N_TRAIN_WORLDS,
    seed: int = 0,
    max_horizon_sec: np.ndarray | None = None,
    out_dtype=np.float32,
) -> np.ndarray:
    """End-to-end 30D Module A feature builder over raw numpy split arrays (low peak RAM)."""
    n = len(item_id)
    M = np.diff(c_off).astype(np.int64)
    row_ts = np.repeat(ts.astype(np.int64), M)
    pk_feed = user_group_key(user_id, feed_id).astype(np.int64)
    row_pk = np.repeat(pk_feed, M)

    if is_train:
        isl = _island_id(ts, is_train=True)
        w_feed = isl * n_train_worlds + _hash_world(feed_id, n_worlds=n_train_worlds, seed=seed)
    else:
        w_feed = np.zeros(len(feed_id), dtype=np.int32)
    row_wk = np.repeat(w_feed, M)

    out = np.empty((n, N_MODA_FEATURES), dtype=out_dtype)

    g1_loo = compute_loo_f123(item_id, row_pk, row_wk, f_mat)
    np.nan_to_num(g1_loo, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    out[:, 0:10] = g1_loo.astype(out_dtype, copy=False)
    del g1_loo
    gc.collect()

    h_row = None if max_horizon_sec is None else np.repeat(max_horizon_sec, M)
    g2_f5 = compute_future_f5_12h(item_id, row_pk, row_wk, row_ts, f_mat[:, 4], max_horizon_sec=h_row)
    del h_row, row_ts, row_pk, row_wk
    np.nan_to_num(g2_f5, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    hl_col = g2_f5[:, 0].copy()
    df_col = g2_f5[:, 3].copy()
    out[:, 10:20] = g2_f5.astype(out_dtype, copy=False)
    del g2_f5
    gc.collect()

    pack_knn, g3_micro = compute_dup_group_and_wcat(c_off, cat, f_mat, hl_col, df_col)
    del hl_col, df_col
    np.nan_to_num(pack_knn, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    np.nan_to_num(g3_micro, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    out[:, 20:22] = pack_knn.astype(out_dtype, copy=False)
    out[:, 22:30] = g3_micro.astype(out_dtype, copy=False)
    del pack_knn, g3_micro
    gc.collect()
    return out


def build_module_a_for_store(store: Path, *, draws: int = 2, n_train_worlds: int = N_TRAIN_WORLDS) -> dict:
    t0 = time.time()
    store = Path(store)
    meta_p = store / 'modA_v2_meta.json'
    if meta_p.exists():
        meta = json.loads(meta_p.read_text())
        if meta.get('n_features') == N_MODA_FEATURES and meta.get('draws') == draws:
            print(f'[modA] Reusing existing {meta_p}', flush=True)
            return meta

    train_tags = sorted([p.name for p in store.iterdir() if p.is_dir() and p.name.startswith('train_')])
    report = {'n_features': N_MODA_FEATURES, 'names': MODA_NAMES, 'draws': draws, 'splits': {}}

    for sp in ('val', 'test'):
        sp_dir = store / sp
        out_p = sp_dir / 'modA_v2.npy'
        if out_p.exists() and out_p.stat().st_size > 0:
            arr = np.load(out_p, mmap_mode='r')
        else:
            with np.load(sp_dir / 'feeds.npz') as f:
                fid, uid, ts, coff = f['feed_id'], f['user_id'], f['ts'], f['c_off']
            with np.load(sp_dir / 'cand.npz') as c:
                it, cat, fmat = c['item'], c['cat'], c['f']
            arr = compute_module_a_for_arrays(fid, uid, ts, coff, it, cat, fmat, is_train=False, out_dtype=np.float16)
            np.save(out_p, arr)
        report['splits'][sp] = {
            'rows': int(arr.shape[0]),
            'loo_cov': round(float((arr[:, 9] > 0).mean()), 4),
            'has_later_cov': round(float((arr[:, 10] > 0).mean()), 4),
            'df5_zero_ge12h': round(float((arr[:, 16] > 0).mean()), 4),
            'pack_gt1': round(float((arr[:, 22] > np.log1p(1.0) + 1e-4).mean()), 4),
        }
        del arr
        gc.collect()
        print(f'[modA] {sp}: {report["splits"][sp]}', flush=True)

    if train_tags:
        missing_draws = [
            d for d in range(draws) if not all((store / tag / f'modA_v2_e{d}.npy').exists() for tag in train_tags)
        ]
        if missing_draws:
            fids, uids, tss, Ms, items, cats, fmats = [], [], [], [], [], [], []
            shard_row_counts = []
            for tag in train_tags:
                sd = store / tag
                with np.load(sd / 'feeds.npz') as f:
                    fids.append(f['feed_id'])
                    uids.append(f['user_id'])
                    tss.append(f['ts'])
                    Ms.append(np.diff(f['c_off']).astype(np.int64))
                with np.load(sd / 'cand.npz') as c:
                    items.append(c['item'])
                    cats.append(c['cat'])
                    fmats.append(c['f'])
                    shard_row_counts.append(len(c['item']))

            all_fid = np.concatenate(fids)
            del fids
            all_uid = np.concatenate(uids)
            del uids
            all_ts = np.concatenate(tss)
            del tss
            all_M = np.concatenate(Ms)
            del Ms
            all_coff = np.concatenate([[0], np.cumsum(all_M)])
            del all_M
            all_it = np.concatenate(items)
            del items
            all_cat = np.concatenate(cats)
            del cats
            all_f = np.concatenate(fmats, axis=0)
            del fmats
            gc.collect()

            for d in missing_draws:
                rng = np.random.default_rng(2026 + d * 1009)
                u_h = rng.random(len(all_fid))
                h_sec = np.where(u_h < 0.10, 0, np.where(u_h < 0.55, 86400, 4 * 86400)).astype(np.int64)
                arr = compute_module_a_for_arrays(
                    all_fid,
                    all_uid,
                    all_ts,
                    all_coff,
                    all_it,
                    all_cat,
                    all_f,
                    is_train=True,
                    n_train_worlds=n_train_worlds,
                    seed=d,
                    max_horizon_sec=h_sec,
                    out_dtype=np.float16,
                )
                off = 0
                for tag, rc in zip(train_tags, shard_row_counts):
                    np.save(store / tag / f'modA_v2_e{d}.npy', arr[off : off + rc])
                    off += rc
                print(
                    f'[modA] train draw {d}: rows={len(all_it)}, loo_cov={(arr[:, 9] > 0).mean():.4f}, '
                    f'has_later={(arr[:, 10] > 0).mean():.4f}, pack_gt1={(arr[:, 22] > np.log1p(1.0) + 1e-4).mean():.4f}',
                    flush=True,
                )
                del arr, h_sec, u_h
                gc.collect()

    report['elapsed_sec'] = round(time.time() - t0, 2)
    meta_p.write_text(json.dumps(report, indent=2))
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--store', required=True)
    ap.add_argument('--draws', type=int, default=2)
    ap.add_argument('--n-train-worlds', type=int, default=N_TRAIN_WORLDS)
    a = ap.parse_args()
    build_module_a_for_store(Path(a.store), draws=a.draws, n_train_worlds=a.n_train_worlds)


if __name__ == '__main__':
    main()
