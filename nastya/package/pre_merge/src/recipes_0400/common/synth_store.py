from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from .constants import EMB_DIM, MASS_Q, MSK_OFFSET, N_CATS, PUBLIC_TS_CUT, TRAIN_DAY0


def _quantize_unit_int8(x: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    u = x / np.maximum(norm, 1e-6)
    return np.clip(np.round(u * 127.0), -127, 127).astype(np.int8)


def _quantize_f(val: np.ndarray, q: float, zero_prob: float, rng: np.random.Generator) -> np.ndarray:
    bins = np.clip(np.round(val * q), 1.0, q - 1.0) / q
    if zero_prob > 0:
        z = rng.random(len(val)) < zero_prob
        bins = np.where(z, 0.0, bins)
    return bins.astype(np.float32)


def build_synthetic_ecosystem(
    root: Path,
    *,
    n_train_stores: int = 2,
    feeds_per_train_store: int = 160,
    n_val_feeds: int = 96,
    n_test_feeds: int = 96,
    n_items_catalog: int = 1800,
    n_users: int = 140,
    seed: int = 2026,
) -> dict:
    """Create a complete synthetic competition/ + store/ directory tree for end-to-end testing."""
    rng = np.random.default_rng(seed)
    root = Path(root)
    data_dir = root / 'competition'
    store_dir = root / 'store'
    data_dir.mkdir(parents=True, exist_ok=True)
    store_dir.mkdir(parents=True, exist_ok=True)

    n_cats_use = 16
    n_regs = 8
    cat_mu = rng.normal(0, 1.0, size=(n_cats_use, EMB_DIM)).astype(np.float32)
    reg_basis = rng.normal(0, 0.45, size=(n_regs, EMB_DIM)).astype(np.float32)

    item_ids = np.arange(1000, 1000 + n_items_catalog, dtype=np.int64)
    item_cat = rng.integers(0, n_cats_use, size=n_items_catalog, dtype=np.uint8)
    item_reg = rng.integers(0, n_regs, size=n_items_catalog, dtype=np.uint8)
    item_qual = rng.normal(0, 1.0, size=n_items_catalog).astype(np.float32)

    n_warm = int(n_items_catalog * 0.65)
    n_val_new = int(n_items_catalog * 0.80)

    item_fine = rng.normal(0, 0.35, size=(n_items_catalog, EMB_DIM)).astype(np.float32)

    for k in range(10, n_items_catalog, 7):
        item_cat[k] = item_cat[k - 1]
        item_reg[k] = item_reg[k - 1]
        item_fine[k] = item_fine[k - 1] + rng.normal(0, 0.02, size=EMB_DIM).astype(np.float32)

    raw_emb = cat_mu[item_cat] + reg_basis[item_reg] + item_fine
    emb_int8 = _quantize_unit_int8(raw_emb)

    split_item_indices = {
        'train': np.arange(0, n_warm, dtype=np.int64),
        'val': np.arange(int(n_warm * 0.15), n_val_new, dtype=np.int64),
        'test': np.arange(int(n_warm * 0.20), n_items_catalog, dtype=np.int64),
    }
    split_id_to_eidx: dict[str, dict[int, int]] = {}
    for part, idxs in split_item_indices.items():
        d = data_dir / part / 'item_embeddings'
        d.mkdir(parents=True, exist_ok=True)
        arr = emb_int8[idxs].copy()

        if part != 'train':
            flip = rng.random(arr.shape) < 0.02
            delta = rng.choice([-1, 1], size=arr.shape).astype(np.int8)
            arr = np.clip(arr.astype(np.int16) + flip * delta, -127, 127).astype(np.int8)
        mm = np.memmap(d / 'data.memmap', dtype=np.int8, mode='w+', shape=arr.shape)
        mm[:] = arr
        mm.flush()
        del mm
        (d / 'data.meta').write_text(json.dumps({'shape': list(arr.shape), 'dtype': 'int8'}))
        split_id_to_eidx[part] = {int(item_ids[g]): int(local_i) for local_i, g in enumerate(idxs)}

    user_cat_pref = rng.integers(0, n_cats_use, size=n_users)
    user_reg = rng.integers(0, n_regs, size=n_users)
    user_raw = (
        cat_mu[user_cat_pref]
        + 0.6 * reg_basis[user_reg]
        + rng.normal(0, 0.3, size=(n_users, EMB_DIM)).astype(np.float32)
    )
    user_emb_int8 = _quantize_unit_int8(user_raw)

    global_feed_id = 100000
    dom_rows = []

    def make_split_store(
        tag: str,
        part: str,
        n_feeds: int,
        day_choices: list[int],
        item_pool: np.ndarray,
        is_train: bool,
        ts_override: np.ndarray | None = None,
    ):
        nonlocal global_feed_id
        eidx_map = split_id_to_eidx[part]
        fids, uids, tss, uembs = [], [], [], []
        c_off, h_off = [0], [0]
        c_item, c_eidx, c_cat, c_f, c_tgt, c_pos = [], [], [], [], [], []
        h_item, h_eidx, h_cat, h_typ, h_src = [], [], [], [], []
        p_rand_arr, pc_arr = [], []

        for fi in range(n_feeds):
            global_feed_id += 1
            fid = global_feed_id

            if rng.random() < 0.10:
                uid = 0
                u_idx = int(rng.integers(0, n_users))
            else:
                u_idx = int(rng.integers(0, n_users))
                uid = 5000 + u_idx
            if ts_override is not None:
                ts = int(ts_override[fi])
            else:
                day = int(rng.choice(day_choices))
                ts = (day * 86400 - MSK_OFFSET) + int(rng.integers(0, 86400 // 128)) * 128
            fids.append(fid)
            uids.append(uid)
            tss.append(ts)
            uembs.append(user_emb_int8[u_idx])

            H = int(rng.integers(4, 48))
            pref_cat = int(user_cat_pref[u_idx])

            same_cat_pool = item_pool[item_cat[item_pool] == pref_cat]
            if len(same_cat_pool) < 4:
                same_cat_pool = item_pool
            h_gidx = np.where(
                rng.random(H) < 0.7,
                rng.choice(same_cat_pool, size=H),
                rng.choice(item_pool, size=H),
            )
            h_ids = item_ids[h_gidx]
            h_e = np.array([eidx_map.get(int(it), -1) for it in h_ids], dtype=np.int32)

            closed_mask = rng.random(H) < 0.12
            h_e[closed_mask] = -1
            h_item.append(h_ids)
            h_eidx.append(h_e)
            h_cat.append(item_cat[h_gidx])
            h_typ.append(rng.integers(1, 11, size=H, dtype=np.uint8))
            h_src.append(rng.integers(1, 31, size=H, dtype=np.uint8))
            h_off.append(h_off[-1] + H)

            M = int(rng.integers(24, 64))

            h_set = set(h_ids.tolist())
            avail = item_pool[np.isin(item_ids[item_pool], list(h_set), invert=True)]
            if len(avail) < M:
                avail = item_pool
            c_gidx = rng.choice(avail, size=M, replace=False)
            c_ids = item_ids[c_gidx]
            c_e = np.array([eidx_map.get(int(it), -1) for it in c_ids], dtype=np.int32)
            cats = item_cat[c_gidx]
            regs = item_reg[c_gidx]

            u_vec = user_raw[u_idx] / np.maximum(np.linalg.norm(user_raw[u_idx]), 1e-6)
            c_vec = raw_emb[c_gidx] / np.maximum(np.linalg.norm(raw_emb[c_gidx], axis=1, keepdims=True), 1e-6)
            cos_u = (c_vec @ u_vec).astype(np.float32)

            f1 = _quantize_f(np.clip(0.5 + 0.3 * cos_u + rng.normal(0, 0.15, M), 0, 1), MASS_Q[0], 0.0, rng)
            f2_raw = np.where(regs == user_reg[u_idx], 0.8 + rng.normal(0, 0.08, M), 0.25 + rng.normal(0, 0.12, M))
            f2 = _quantize_f(np.clip(f2_raw, 0, 1), MASS_Q[1], 0.16, rng)

            cat_aff = rng.uniform(0.05, 0.95, size=n_cats_use)
            cat_aff[pref_cat] = rng.uniform(0.75, 0.98)
            f3 = _quantize_f(cat_aff[cats], MASS_Q[2], 0.0, rng)
            f4 = _quantize_f(rng.uniform(0, 1, M), MASS_Q[3], 0.0, rng)
            f5_raw = 1.0 / (1.0 + np.exp(-(item_qual[c_gidx] + rng.normal(0, 0.4, M))))
            f5 = _quantize_f(f5_raw, MASS_Q[4], 0.15, rng)
            f_mat = np.stack([f1, f2, f3, f4, f5], axis=1).astype(np.float32)

            rel = (
                1.2 * cos_u
                + 0.8 * item_qual[c_gidx]
                + 0.6 * (cats == pref_cat)
                + 0.4 * (regs == user_reg[u_idx])
                + 0.7 * f5
                - 0.5 * (f4 < 0.08)
            )
            is_rand = (not is_train) or (rng.random() < 0.18)
            if is_rand:
                pos = rng.permutation(M).astype(np.int16)
                obs_logit = rel
                p_rand = float(rng.uniform(0.85, 0.99)) if is_train else 1.0
            else:
                prod_score = rel + 1.2 * (f4 < 0.08) + rng.normal(0, 0.5, M)
                order_p = np.argsort(-prod_score)
                pos = np.empty(M, dtype=np.int16)
                pos[order_p] = np.arange(M, dtype=np.int16)

                obs_logit = rel - 0.04 * pos + 0.6 * (f4 < 0.08)
                p_rand = float(rng.uniform(0.01, 0.15))

            probs = np.exp(obs_logit - obs_logit.max())
            probs = probs / probs.sum()
            tgt = np.zeros(M, dtype=np.int8)
            if is_train or part == 'val':
                n_clicks = 1 if rng.random() < 0.75 else 2
                chosen = rng.choice(M, size=min(n_clicks, M), replace=False, p=probs)
                tgt[chosen] = 1
            else:
                tgt[:] = -1

            c_item.append(c_ids)
            c_eidx.append(c_e)
            c_cat.append(cats)
            c_f.append(f_mat)
            c_tgt.append(tgt)
            c_pos.append(pos)
            c_off.append(c_off[-1] + M)
            p_rand_arr.append(p_rand)
            pc_arr.append(p_rand)
            if is_train:
                dom_rows.append((fid, p_rand, p_rand))

        st_dir = store_dir / tag
        st_dir.mkdir(parents=True, exist_ok=True)
        np.savez(
            st_dir / 'feeds.npz',
            feed_id=np.array(fids, dtype=np.int64),
            user_id=np.array(uids, dtype=np.int64),
            ts=np.array(tss, dtype=np.int64),
            uemb=np.stack(uembs, axis=0),
            c_off=np.array(c_off, dtype=np.int64),
            h_off=np.array(h_off, dtype=np.int64),
        )
        np.savez(
            st_dir / 'cand.npz',
            item=np.concatenate(c_item).astype(np.int64),
            eidx=np.concatenate(c_eidx).astype(np.int32),
            cat=np.concatenate(c_cat).astype(np.uint8),
            f=np.concatenate(c_f, axis=0).astype(np.float32),
            tgt=np.concatenate(c_tgt).astype(np.int8),
            pos=np.concatenate(c_pos).astype(np.int16),
        )
        np.savez(
            st_dir / 'hist.npz',
            eidx=np.concatenate(h_eidx).astype(np.int32),
            cat=np.concatenate(h_cat).astype(np.uint8),
            typ=np.concatenate(h_typ).astype(np.uint8),
            src=np.concatenate(h_src).astype(np.uint8),
        )
        np.save(st_dir / 'hitem.npy', np.concatenate(h_item).astype(np.int64))

        if is_train:
            p_np = np.array(p_rand_arr, dtype=np.float32)
            np.save(st_dir / 'dom_e11.npy', p_np)
            np.save(st_dir / 'order_w_e11.npy', (1.0 - p_np).astype(np.float32))
            hold = (p_np > 0.85) & (np.arange(n_feeds) % 4 == 0)
            np.save(st_dir / 'hold_e11.npy', hold)

        if part == 'test':
            sub_df = pl.DataFrame(
                {
                    'feed_id': np.repeat(np.array(fids, np.int64), np.diff(c_off)),
                    'item_id': np.concatenate(c_item).astype(np.int64),
                    'score': np.zeros(c_off[-1], dtype=np.float32),
                }
            )
            sub_df.write_parquet(data_dir / 'sample_submission.parquet')

    train_days = [d for d in range(TRAIN_DAY0, TRAIN_DAY0 + 14) if d not in (20711, 20712)]
    train_tags = []
    warm_pool = np.arange(0, n_warm, dtype=np.int64)
    for k in range(n_train_stores):
        tag = f'train_{k * 32}_{(k + 1) * 32}'
        train_tags.append(tag)
        make_split_store(tag, 'train', feeds_per_train_store, train_days, warm_pool, is_train=True)

    val_pool = np.arange(int(n_warm * 0.15), n_val_new, dtype=np.int64)
    make_split_store('val', 'val', n_val_feeds, [20718, 20720], val_pool, is_train=False)

    n_pub = int(n_test_feeds * 0.30)
    pub_ts = PUBLIC_TS_CUT - rng.integers(128, 36 * 3600, size=n_pub)
    priv_ts = PUBLIC_TS_CUT + rng.integers(128, 60 * 3600, size=n_test_feeds - n_pub)
    test_ts = np.concatenate([pub_ts, priv_ts])
    test_pool = np.arange(int(n_warm * 0.20), n_items_catalog, dtype=np.int64)
    make_split_store(
        'test', 'test', n_test_feeds, [20722, 20723, 20724, 20725], test_pool, is_train=False, ts_override=test_ts
    )

    dom_df = pl.DataFrame(dom_rows, schema=['feed_id', 'p', 'pc'], orient='row')
    dom_path = root / 'train_dom.parquet'
    dom_df.write_parquet(dom_path)

    return {
        'root': root,
        'data': data_dir,
        'store': store_dir,
        'train_tags': train_tags,
        'dom_table': dom_path,
        'sample_submission': data_dir / 'sample_submission.parquet',
    }
