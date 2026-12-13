"""Build leak-free K=3 September-refreshed ist2_k3, covis2_k3, and cf_k3 features for val and test on Hub CPU."""

from __future__ import annotations

import logging
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import scipy.sparse as sp


LOGGER = logging.getLogger(__name__)
FRESH_DATA = Path(os.environ.get("AVITO_FRESH_ROOT", "work/fresh/data"))
FRESH4_FEAT = Path(os.environ.get("AVITO_FRESH4_ROOT", "work/fresh4/data")) / "feat"
RANKER_FLAT = Path(os.environ.get("AVITO_RANKER_FLAT", "work/flat"))
K3_CACHE = Path(os.environ.get("AVITO_SYNC_CACHE", "work/fresh12/k3c3_cache"))
OUT_DIR = Path(os.environ.get("AVITO_K3_FEAT_ROOT", "work/c46a/feat_k3"))

REFRESH_K = 3.0
COVIS_HIST_CAP = 40
COVIS_POST_CAP = 1500

_COVIS_STATE: dict[str, Any] = {}


def align_hv_to_fresh(split: str) -> np.ndarray:
    """Return index array mapping ranker flat candidate rows into fresh split row order."""
    f_fid = np.load(FRESH_DATA / split / "feed_id.npy")
    f_sizes = np.load(FRESH_DATA / split / "M.npy").astype(np.int64)
    f_cid = np.load(FRESH_DATA / split / "c_item_id.npy").astype(np.int32)
    fresh_df = pl.DataFrame(
        {"feed_id": np.repeat(f_fid, f_sizes).astype(np.int32), "item_id": f_cid}
    )

    feeds = pl.read_parquet(
        RANKER_FLAT / split / "feeds.parquet", columns=["fidx", "feed_id"]
    ).sort("fidx")
    hv_fid = (
        feeds["feed_id"]
        .to_numpy()[np.load(RANKER_FLAT / split / "cand_fidx.npy")]
        .astype(np.int32)
    )
    hv_cid = np.load(RANKER_FLAT / split / "cand_item_id.npy").astype(np.int32)
    hv_df = pl.DataFrame(
        {
            "feed_id": hv_fid,
            "item_id": hv_cid,
            "hv": np.arange(len(hv_cid), dtype=np.int64),
        }
    )
    merged = fresh_df.join(
        hv_df,
        on=["feed_id", "item_id"],
        how="left",
        maintain_order="left",
        validate="1:1",
    )
    if merged["hv"].null_count() > 0:
        raise ValueError(f"Failed to align ranker rows for {split}")
    return merged["hv"].to_numpy().astype(np.int64)


def build_ist2_k3() -> None:
    """Refresh column 4 (log1p history popularity) of val_ist2, val_ist2vt, and test_ist2 with K=3 luo counts."""
    started = time.time()
    for split in ("val", "test"):
        hv_idx = align_hv_to_fresh(split)
        ith_k3 = np.load(K3_CACHE / split / "it_hist_all_luo.npy")[hv_idx].astype(
            np.float32
        )

        ist_orig = np.load(FRESH_DATA / f"feat/{split}_ist2.npy").copy()
        pp_orig = np.expm1(ist_orig[:, 4].astype(np.float32))
        ist_orig[:, 4] = np.log1p(np.maximum(pp_orig, ith_k3)).astype(np.float16)
        np.save(OUT_DIR / f"{split}_ist2_k3.npy", ist_orig)
        LOGGER.info(
            "ist2_k3 %s | col4 mean %.4f -> %.4f | >0 share %.4f -> %.4f (%.1fs)",
            split,
            float(np.log1p(pp_orig).mean()),
            float(ist_orig[:, 4].astype(np.float32).mean()),
            float((pp_orig > 0).mean()),
            float((ist_orig[:, 4] > 0).mean()),
            time.time() - started,
        )

        if split == "val" and (FRESH4_FEAT / "val_ist2vt.npy").exists():
            vt_orig = np.load(FRESH4_FEAT / "val_ist2vt.npy").copy()
            pp_vt = np.expm1(vt_orig[:, 4].astype(np.float32))
            vt_orig[:, 4] = np.log1p(np.maximum(pp_vt, ith_k3)).astype(np.float16)
            np.save(OUT_DIR / "val_ist2vt_k3.npy", vt_orig)
            LOGGER.info("ist2vt_k3 val written (%.1fs)", time.time() - started)


def _gather_covis_occurrences(
    hist_uniq: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gather up to CAP train postings (scaled) plus 100% of val/test postings (weighted by K=3)."""
    pos = _COVIS_STATE["pos"]
    ptr = _COVIS_STATE["ptr"]
    tr_end_ptr = _COVIS_STATE["tr_end_ptr"]

    p_start = ptr[hist_uniq]
    p_tr_end = tr_end_ptr[hist_uniq]
    p_end = ptr[hist_uniq + 1]

    cnt_tr = p_tr_end - p_start
    take_tr = np.minimum(cnt_tr, COVIS_POST_CAP)
    scale_tr = cnt_tr / np.maximum(take_tr, 1)
    cnt_vt = p_end - p_tr_end

    occ_parts: list[np.ndarray] = []
    hi_parts: list[np.ndarray] = []
    wt_parts: list[np.ndarray] = []

    tot_tr = int(take_tr.sum())
    if tot_tr > 0:
        hi_tr = np.repeat(np.arange(len(hist_uniq)), take_tr)
        rel_tr = np.arange(tot_tr) - np.repeat(np.cumsum(take_tr) - take_tr, take_tr)
        occ_parts.append(pos[np.repeat(p_start, take_tr) + rel_tr].astype(np.int64))
        hi_parts.append(hi_tr)
        wt_parts.append(scale_tr[hi_tr])

    tot_vt = int(cnt_vt.sum())
    if tot_vt > 0:
        hi_vt = np.repeat(np.arange(len(hist_uniq)), cnt_vt)
        rel_vt = np.arange(tot_vt) - np.repeat(np.cumsum(cnt_vt) - cnt_vt, cnt_vt)
        occ_parts.append(pos[np.repeat(p_tr_end, cnt_vt) + rel_vt].astype(np.int64))
        hi_parts.append(hi_vt)
        wt_parts.append(np.full(tot_vt, REFRESH_K, dtype=np.float64))

    if not occ_parts:
        empty_i = np.empty(0, dtype=np.int64)
        return empty_i, empty_i, np.empty(0, dtype=np.float64)
    return np.concatenate(occ_parts), np.concatenate(hi_parts), np.concatenate(wt_parts)


def _covis_feed_features(
    cand_tok: np.ndarray, g_start: int, hist_len: int
) -> np.ndarray:
    """Compute 8D co-visitation features for a single feed."""
    tok = _COVIS_STATE["tok"]
    fid = _COVIS_STATE["fid"]
    total_len = _COVIS_STATE["G"]
    offs = _COVIS_STATE["offs"]

    out = np.zeros((len(cand_tok), 8), dtype=np.float32)
    hist_slice = tok[g_start : g_start + min(hist_len, COVIS_HIST_CAP)]
    valid_h = hist_slice >= 0
    if not valid_h.any() or not (cand_tok >= 0).any():
        return out

    hist_uniq, first_pos = np.unique(hist_slice[valid_h], return_index=True)
    first_pos = np.flatnonzero(valid_h)[first_pos]
    occ, hi_idx, occ_w = _gather_covis_occurrences(hist_uniq)
    if occ.size == 0:
        return out

    nbr_pos = occ[:, None] + offs[None, :]
    in_bounds = (nbr_pos >= 0) & (nbr_pos < total_len)
    nbr_clip = np.clip(nbr_pos, 0, total_len - 1)
    same_feed = in_bounds & (fid[nbr_clip] == fid[occ][:, None])
    nbr_tok = tok[nbr_clip]

    cand_uniq, cinv = np.unique(cand_tok, return_inverse=True)
    j_idx = np.searchsorted(cand_uniq, nbr_tok)
    j_idx[j_idx >= len(cand_uniq)] = 0
    hit = same_feed & (cand_uniq[j_idx] == nbr_tok) & (nbr_tok >= 0)
    if not hit.any():
        return out

    r_hit, k_hit = np.nonzero(hit)
    dir_flag = (k_hit < 3).astype(np.int64)
    key = (
        j_idx[r_hit, k_hit].astype(np.int64) * len(hist_uniq) + hi_idx[r_hit]
    ) * 2 + dir_flag
    ukey, inv = np.unique(key, return_inverse=True)
    val_cnt = np.bincount(inv, weights=occ_w[r_hit], minlength=len(ukey))

    u_dir = ukey % 2
    u_hist = (ukey // 2) % len(hist_uniq)
    u_cand = (ukey // 2) // len(hist_uniq)
    rec_w = 0.9 ** first_pos[u_hist]

    feat_u = np.zeros((len(cand_uniq), 8), dtype=np.float64)
    for dd in (0, 1):
        mask_d = u_dir == dd
        feat_u[:, dd * 4 + 0] = np.bincount(
            u_cand[mask_d], weights=val_cnt[mask_d], minlength=len(cand_uniq)
        )
        feat_u[:, dd * 4 + 1] = np.bincount(u_cand[mask_d], minlength=len(cand_uniq))
        feat_u[:, dd * 4 + 2] = np.bincount(
            u_cand[mask_d],
            weights=np.log1p(val_cnt[mask_d]) * rec_w[mask_d],
            minlength=len(cand_uniq),
        )
        feat_u[:, dd * 4 + 3] = np.bincount(
            u_cand[mask_d],
            weights=val_cnt[mask_d] * (first_pos[u_hist[mask_d]] < 5),
            minlength=len(cand_uniq),
        )
    return (feat_u[cinv] * (cand_tok >= 0)[:, None]).astype(np.float32)


def _covis_worker(task: tuple[str, int, int]) -> tuple[int, int, np.ndarray]:
    """Compute covis2_k3 chunk for feeds [feed_a, feed_b) of split."""
    split, feed_a, feed_b = task
    ctok = _COVIS_STATE[f"ctok_{split}"]
    coff = _COVIS_STATE[f"coff_{split}"]
    hoff = _COVIS_STATE[f"hoff_{split}"]
    hist_lens = _COVIS_STATE[f"H_{split}"]
    base_off = _COVIS_STATE["base"][split]

    row_start, row_end = int(coff[feed_a]), int(coff[feed_b])
    chunk_out = np.empty((row_end - row_start, 8), dtype=np.float16)
    for f_idx in range(feed_a, feed_b):
        cand_a, cand_b = int(coff[f_idx]), int(coff[f_idx + 1])
        c_slice = np.asarray(ctok[cand_a:cand_b], dtype=np.int64)
        res = _covis_feed_features(
            c_slice, base_off + int(hoff[f_idx]), int(hist_lens[f_idx])
        )
        chunk_out[cand_a - row_start : cand_b - row_start] = np.minimum(
            res, 60000.0
        ).astype(np.float16)
    return row_start, row_end, chunk_out


def build_covis2_k3(num_workers: int = 14) -> None:
    """Build val_covis2_k3.npy and test_covis2_k3.npy using prebuilt posting lists + K=3 val/test tail."""
    started = time.time()
    i2v_dir = FRESH_DATA / "i2v"
    splits = ("train", "val", "test")
    hist_lens = {s: np.load(FRESH_DATA / s / "H.npy").astype(np.int64) for s in splits}
    cand_lens = {s: np.load(FRESH_DATA / s / "M.npy").astype(np.int64) for s in splits}

    base: dict[str, int] = {}
    tok_cursor = 0
    feed_cursor = 0
    fid_parts: list[np.ndarray] = []
    tok_parts: list[np.ndarray] = []
    for sp_name in splits:
        base[sp_name] = tok_cursor
        tok_cursor += int(hist_lens[sp_name].sum())
        fid_parts.append(
            np.repeat(
                np.arange(len(hist_lens[sp_name]), dtype=np.int32) + feed_cursor,
                hist_lens[sp_name],
            )
        )
        feed_cursor += len(hist_lens[sp_name])
        tok_parts.append(np.load(i2v_dir / f"{sp_name}_tok.npy"))

    tok = np.concatenate(tok_parts)
    fid = np.concatenate(fid_parts)
    pos = np.load(i2v_dir / "post_pos.npy")
    ptr = np.load(i2v_dir / "post_ptr.npy")

    tr_tok = tok[: base["val"]]
    tr_cnts = np.bincount(tr_tok[tr_tok >= 0], minlength=len(ptr) - 1)
    tr_end_ptr = ptr[:-1] + tr_cnts

    _COVIS_STATE.update(
        {
            "tok": tok,
            "fid": fid,
            "pos": pos,
            "ptr": ptr,
            "tr_end_ptr": tr_end_ptr,
            "G": len(tok),
            "base": base,
            "offs": np.array([-3, -2, -1, 1, 2, 3], dtype=np.int64),
        }
    )
    for sp_name in ("val", "test"):
        _COVIS_STATE[f"ctok_{sp_name}"] = np.load(
            i2v_dir / f"{sp_name}_ctok.npy", mmap_mode="r"
        )
        _COVIS_STATE[f"coff_{sp_name}"] = np.r_[0, np.cumsum(cand_lens[sp_name])]
        _COVIS_STATE[f"hoff_{sp_name}"] = np.r_[0, np.cumsum(hist_lens[sp_name])]
        _COVIS_STATE[f"H_{sp_name}"] = hist_lens[sp_name]

    LOGGER.info(
        "covis2_k3 index ready in %.1fs | running %d workers",
        time.time() - started,
        num_workers,
    )
    with Pool(num_workers) as pool:
        for sp_name in ("val", "test"):
            n_feeds = len(cand_lens[sp_name])
            out_arr = np.empty((int(cand_lens[sp_name].sum()), 8), dtype=np.float16)
            tasks = [
                (sp_name, a, min(n_feeds, a + 1000)) for a in range(0, n_feeds, 1000)
            ]
            for row_a, row_b, chunk in pool.imap_unordered(_covis_worker, tasks):
                out_arr[row_a:row_b] = chunk
            orig_arr = np.load(FRESH_DATA / f"feat/{sp_name}_covis2.npy")
            np.save(OUT_DIR / f"{sp_name}_covis2_k3.npy", out_arr)
            LOGGER.info(
                "covis2_k3 %s | nnz %.4f -> %.4f | col2 mean %.4f -> %.4f (%.1fs)",
                sp_name,
                float((orig_arr[:, 0] > 0).mean()),
                float((out_arr[:, 0] > 0).mean()),
                float(orig_arr[:, 2].astype(np.float32).mean()),
                float(out_arr[:, 2].astype(np.float32).mean()),
                time.time() - started,
            )
    _COVIS_STATE.clear()


def _prepare_cf_k3_matrix() -> tuple[
    sp.csc_matrix, np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]
]:
    """Build Cauchy-Schwarz weighted user-item CSC matrix (1.0 train-only, sqrt(3) val/test) and key tables."""
    splits = ("train", "val", "test")
    vtc = np.unique(
        np.concatenate(
            [np.load(FRESH_DATA / s / "c_item_id.npy") for s in ("val", "test")]
        )
    )
    vth = np.unique(
        np.concatenate(
            [np.load(FRESH_DATA / s / "h_item_id.npy") for s in ("val", "test")]
        )
    )
    need = np.union1d(vtc, vth)

    uids: list[np.ndarray] = []
    for sp_name in splits:
        u_arr = np.load(FRESH_DATA / sp_name / "user_id.npy").astype(np.int64)
        f_arr = np.load(FRESH_DATA / sp_name / "feed_id.npy").astype(np.int64)
        uids.append(np.where(u_arr > 0, u_arr, -(f_arr + 1)))
    allu = np.unique(np.concatenate(uids))
    rows = {
        sp_name: np.searchsorted(allu, uids[idx]) for idx, sp_name in enumerate(splits)
    }
    num_users = len(allu)

    vt_parts: list[np.ndarray] = []
    for sp_name in ("val", "test"):
        h_lens = np.load(FRESH_DATA / sp_name / "H.npy").astype(np.int64)
        h_items = np.load(FRESH_DATA / sp_name / "h_item_id.npy")
        pos_need = np.searchsorted(need, h_items)
        pos_need[pos_need >= len(need)] = 0
        ok = need[pos_need] == h_items
        r_vec = np.repeat(rows[sp_name], h_lens)[ok]
        vt_parts.append(np.unique((r_vec.astype(np.int64) << 23) | pos_need[ok]))
    k_vt = np.unique(np.concatenate(vt_parts))

    k_all = np.load(FRESH_DATA / "cf_keys.npy")
    pos_vt = np.searchsorted(k_vt, k_all)
    pos_vt[pos_vt >= len(k_vt)] = 0
    in_vt = k_vt[pos_vt] == k_all

    sqrt_k = math.sqrt(REFRESH_K)
    data_vals = np.where(in_vt, sqrt_k, 1.0).astype(np.float32)
    r_all = (k_all >> 23).astype(np.int32)
    it_all = (k_all & ((1 << 23) - 1)).astype(np.int32)
    indptr_r = np.r_[0, np.cumsum(np.bincount(r_all, minlength=num_users))]
    mat_csc = sp.csr_matrix(
        (data_vals, it_all, indptr_r), shape=(num_users, len(need))
    ).tocsc()
    npop_w = np.asarray(mat_csc.power(2).sum(axis=0)).ravel().astype(np.float64)
    return mat_csc, npop_w, need, k_all, {"k_vt": k_vt, **rows}


def _compute_cf_split(
    sp_name: str,
    mat_csc: sp.csc_matrix,
    npop_w: np.ndarray,
    need: np.ndarray,
    k_all: np.ndarray,
    k_vt: np.ndarray,
    row_u: np.ndarray,
) -> np.ndarray:
    """Compute 17D cf_k3 matrix for a single split (val or test)."""
    sqrt_k = math.sqrt(REFRESH_K)
    m_arr = np.load(FRESH_DATA / sp_name / "M.npy").astype(np.int64)
    h_arr = np.load(FRESH_DATA / sp_name / "H.npy").astype(np.int64)
    coff = np.r_[0, np.cumsum(m_arr)]
    hoff = np.r_[0, np.cumsum(h_arr)]

    cand_need = np.searchsorted(need, np.load(FRESH_DATA / sp_name / "c_item_id.npy"))
    hist_need = np.searchsorted(need, np.load(FRESH_DATA / sp_name / "h_item_id.npy"))
    h_etype = np.load(FRESH_DATA / sp_name / "h_etype.npy")
    h_esrc = np.load(FRESH_DATA / sp_name / "h_esrc.npy")
    out_x = np.zeros((len(cand_need), 17), dtype=np.float32)

    for idx in range(len(m_arr)):
        c_idx = cand_need[coff[idx] : coff[idx + 1]]
        key_q = (np.int64(row_u[idx]) << 23) | c_idx
        p_all = np.minimum(np.searchsorted(k_all, key_q), len(k_all) - 1)
        own_any = (k_all[p_all] == key_q).astype(np.float64)
        p_vt = np.minimum(np.searchsorted(k_vt, key_q), len(k_vt) - 1)
        own_vt = (k_vt[p_vt] == key_q).astype(np.float64)

        a_own_c = np.where(own_vt > 0.5, sqrt_k, own_any)
        pop_cand = np.maximum(npop_w[c_idx] - a_own_c * a_own_c, 0.0)
        dst = out_x[coff[idx] : coff[idx + 1]]
        dst[:, 13] = np.log1p(pop_cand)
        dst[:, 16] = own_any
        if h_arr[idx] == 0:
            continue

        h_slice = hist_need[hoff[idx] : hoff[idx + 1]]
        t_slice = h_etype[hoff[idx] : hoff[idx + 1]]
        s_slice = h_esrc[hoff[idx] : hoff[idx + 1]]
        h_uniq, first, inv = np.unique(h_slice, return_index=True, return_inverse=True)
        n_hu = len(h_uniq)

        p_mat = np.maximum(
            (mat_csc[:, c_idx].T @ mat_csc[:, h_uniq]).toarray().astype(np.float64)
            - (a_own_c * sqrt_k)[:, None],
            0.0,
        )
        pop_hist = np.maximum(npop_w[h_uniq] - REFRESH_K, 0.0)
        cos = p_mat / np.sqrt((pop_cand[:, None] + 5.0) * (pop_hist[None, :] + 5.0))
        cond = p_mat / (pop_hist[None, :] + 10.0)

        f_rec = (
            np.bincount(inv, weights=((t_slice == 1) & (s_slice == 1)), minlength=n_hu)
            > 0
        )
        f_se = (
            np.bincount(inv, weights=((t_slice == 1) & (s_slice == 2)), minlength=n_hu)
            > 0
        )
        f_ct = (
            np.bincount(inv, weights=((t_slice == 4) | (t_slice == 7)), minlength=n_hu)
            > 0
        )

        dst[:, 0] = p_mat.sum(1)
        dst[:, 1] = p_mat.max(1)
        dst[:, 2] = (p_mat > 1e-6).sum(1)
        dst[:, 3] = cos.sum(1)
        dst[:, 4] = cos.max(1)
        dst[:, 5] = np.sort(cos, 1)[:, -min(3, cos.shape[1]) :].mean(1)
        dst[:, 6] = cond.sum(1)
        dst[:, 7] = cond.max(1)
        dst[:, 8] = (cos * (0.97**first)[None, :]).sum(1)
        dst[:, 9] = cos[:, first < 10].sum(1)
        dst[:, 10] = cos[:, f_rec].sum(1)
        dst[:, 11] = cos[:, f_se].sum(1)
        dst[:, 12] = cos[:, f_ct].sum(1)
        dst[:, 14] = first[cos.argmax(1)] / 256.0
        dst[:, 15] = cos.mean(1)
    return out_x


def build_cf_k3() -> None:
    """Build and save val_cf_k3.npy and test_cf_k3.npy on Hub CPU."""
    started = time.time()
    mat_csc, npop_w, need, k_all, meta = _prepare_cf_k3_matrix()
    k_vt = meta["k_vt"]
    LOGGER.info(
        "cf_k3 CSC built in %.1fs | k_vt=%d / k_all=%d",
        time.time() - started,
        len(k_vt),
        len(k_all),
    )

    for sp_name in ("val", "test"):
        out_x = _compute_cf_split(
            sp_name, mat_csc, npop_w, need, k_all, k_vt, meta[sp_name]
        )
        orig_cf = np.load(FRESH_DATA / f"feat/{sp_name}_cf.npy")
        np.save(OUT_DIR / f"{sp_name}_cf_k3.npy", out_x)
        LOGGER.info(
            "cf_k3 %s | col4 maxcos %.5f -> %.5f | col13 lognX %.4f -> %.4f (%.1fs)",
            sp_name,
            float(orig_cf[:, 4].mean()),
            float(out_x[:, 4].mean()),
            float(orig_cf[:, 13].mean()),
            float(out_x[:, 13].mean()),
            time.time() - started,
        )


def main() -> None:
    """Build all K=3 refreshed fresh features on Hub CPU."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    build_ist2_k3()
    build_covis2_k3(num_workers=14)
    build_cf_k3()
    LOGGER.info("ALL_FRESH_K3_FEATS_DONE")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout
    )
    main()
