"""Сборка 100% стационарных 28 фич (21 ctx + 7 skip_bank) и выровненного учителя plight_a для nn7d."""

from __future__ import annotations

import json
import logging
import sys
import os
import time
from pathlib import Path
from typing import Any

import numba as nb
import numpy as np
import polars as pl
import torch


LOGGER = logging.getLogger(__name__)

FRESH_ROOT = Path(os.environ.get("AVITO_FRESH_ROOT", "work/fresh_1113/data"))
RANKER_ARTIFACTS = Path(
    os.environ.get("AVITO_RANKER_ARTIFACTS", "work/fresh12_1126/ranker/artifacts")
)
HV_FLAT_ROOT = RANKER_ARTIFACTS / "data/flat"
HV_CACHE_ROOT = RANKER_ARTIFACTS / "feature_cache"
COMP_ROOT = Path(
    os.environ.get("AVITO_RAW_ROOT", "work/avito_jupyter_bundle/work/data/competition")
)
PLIGHT_SRC = RANKER_ARTIFACTS / "teachers/plight_a.npy"
PRANDOM_SRC = RANKER_ARTIFACTS / "exploration/train_prandom.npz"
OUT_DIR = Path(os.environ.get("AVITO_C46A_ROOT", "work/fresh12_1126/c46a")) / "feat"

STAT_CTX_COLS = (
    "ctx_nd_hcent",
    "ctx_nd_knn_f1",
    "ctx_nd_knn_h",
    "ctx_nd_knn_h_dev",
    "ctx_nd_knn_u",
    "ctx_nd_knn_u_dev",
    "ctx_nd_max",
    "ctx_nd_top5h",
    "ctx_nd_top5u",
    "ctx_nd_ucent",
    "ctx_hn_top1w",
    "ctx_hn_rrw",
    "ctx_hn_bestrk",
    "ctx_hn_margin",
    "ctx_hn_soft05",
    "ctx_hn_e1_rrw",
    "ctx_hs_mutual",
    "ctx_hs_k128",
    "ctx_hs_e1",
    "ctx_hs_t10",
)
N_CTX = len(STAT_CTX_COLS)
N_SKIP = 7
N_TOTAL = N_CTX + N_SKIP
MAX_SKIP = 64
MAX_CLK = 16
LOGIT_SCALE = 1.5


@nb.njit(parallel=True, cache=False)
def _build_hv_row_map(
    fr_off: np.ndarray,
    fr_m: np.ndarray,
    fr_items: np.ndarray,
    hv_of_fr_f: np.ndarray,
    hv_off: np.ndarray,
    hv_m: np.ndarray,
    hv_items: np.ndarray,
    out_map: np.ndarray,
) -> int:
    """Строит 1:1 индекс строки ranker для каждой строки fresh_1113 без глобальной сортировки."""
    mismatches = 0
    for fr_f in nb.prange(len(fr_m)):
        hv_f = hv_of_fr_f[fr_f]
        size = fr_m[fr_f]
        if size != hv_m[hv_f]:
            mismatches += 1
            continue
        fr_start = fr_off[fr_f]
        hv_start = hv_off[hv_f]
        for idx in range(size):
            tgt = fr_items[fr_start + idx]
            found = -1
            if hv_items[hv_start + idx] == tgt:
                found = hv_start + idx
            else:
                for scan in range(size):
                    if hv_items[hv_start + scan] == tgt:
                        found = hv_start + scan
                        break
            if found < 0:
                mismatches += 1
            else:
                out_map[fr_start + idx] = found
    return mismatches


@nb.njit(cache=False)
def _link_train_prev(
    sorted_u: np.ndarray,
    sorted_ts: np.ndarray,
    sorted_f: np.ndarray,
    n_total: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Находит для каждой train-ленты индекс строго более ранней train-ленты того же user_id."""
    prev_f = np.full(n_total, -1, dtype=np.int32)
    prev_dt_h = np.zeros(n_total, dtype=np.float32)
    last_user = -1
    strict_feed = -1
    strict_ts = -1
    group_feed = -1
    group_ts = -1
    for idx in range(len(sorted_u)):
        uid = sorted_u[idx]
        cur_ts = sorted_ts[idx]
        cur_feed = sorted_f[idx]
        if uid != last_user:
            last_user = uid
            strict_feed = -1
            strict_ts = -1
            group_feed = cur_feed
            group_ts = cur_ts
            continue
        if cur_ts > group_ts:
            strict_feed = group_feed
            strict_ts = group_ts
            group_feed = cur_feed
            group_ts = cur_ts
        if strict_feed >= 0:
            prev_f[cur_feed] = strict_feed
            prev_dt_h[cur_feed] = float(cur_ts - strict_ts) / 3600.0
    return prev_f, prev_dt_h


@nb.njit(parallel=True, cache=False)
def _z_scale_per_feed(
    scores: np.ndarray,
    offsets: np.ndarray,
    sizes: np.ndarray,
    scale: float,
    out_f32: np.ndarray,
) -> None:
    """Внутриленточно z-нормирует скоры учителя в float32 для последующей записи в float16."""
    for feed_i in nb.prange(len(sizes)):
        start = offsets[feed_i]
        length = sizes[feed_i]
        mean = 0.0
        for idx in range(length):
            mean += float(scores[start + idx])
        mean /= max(length, 1)
        var = 0.0
        for idx in range(length):
            diff = float(scores[start + idx]) - mean
            var += diff * diff
        inv_std = 1.0 / np.sqrt(var / max(length, 1) + 1e-6)
        for idx in range(length):
            scaled = (float(scores[start + idx]) - mean) * inv_std * scale
            if scaled > 20.0:
                scaled = 20.0
            elif scaled < -20.0:
                scaled = -20.0
            out_f32[start + idx] = np.float32(scaled)


@nb.njit(parallel=True, cache=False)
def _compute_exact_skip_and_pools(
    ret_feeds: np.ndarray,
    prev_f_arr: np.ndarray,
    cur_off: np.ndarray,
    cur_m: np.ndarray,
    cur_items: np.ndarray,
    tr_off: np.ndarray,
    tr_m: np.ndarray,
    tr_items: np.ndarray,
    tr_y: np.ndarray,
    tr_pos: np.ndarray,
    tr_eidx: np.ndarray,
    exact_skip_out: np.ndarray,
    exact_clk_out: np.ndarray,
    pool_skip_eidx: np.ndarray,
    pool_clk_eidx: np.ndarray,
) -> None:
    """Заполняет exact_skip/exact_clk и индексы 128D-эмбеддингов скипов (до 64) и кликов (до 16)."""
    for idx in nb.prange(len(ret_feeds)):
        feed_i = ret_feeds[idx]
        prev_feed = prev_f_arr[feed_i]
        prev_start = tr_off[prev_feed]
        prev_len = tr_m[prev_feed]
        max_clk_pos = -1
        for prev_j in range(prev_len):
            if (
                tr_y[prev_start + prev_j] > 0
                and tr_pos[prev_start + prev_j] > max_clk_pos
            ):
                max_clk_pos = int(tr_pos[prev_start + prev_j])
        if max_clk_pos < 0:
            max_clk_pos = 40

        n_sk = 0
        n_ck = 0
        for prev_j in range(prev_len):
            yval = tr_y[prev_start + prev_j]
            eidx = tr_eidx[prev_start + prev_j]
            if yval > 0:
                if n_ck < MAX_CLK and eidx >= 0:
                    pool_clk_eidx[idx, n_ck] = eidx
                    n_ck += 1
            elif (
                int(tr_pos[prev_start + prev_j]) <= max_clk_pos
                and n_sk < MAX_SKIP
                and eidx >= 0
            ):
                pool_skip_eidx[idx, n_sk] = eidx
                n_sk += 1

        cur_start = cur_off[feed_i]
        cur_len = cur_m[feed_i]
        for cand_i in range(cur_len):
            item_val = cur_items[cur_start + cand_i]
            for prev_j in range(prev_len):
                if tr_items[prev_start + prev_j] == item_val:
                    if tr_y[prev_start + prev_j] > 0:
                        exact_clk_out[cur_start + cand_i] = 1
                    elif int(tr_pos[prev_start + prev_j]) <= max_clk_pos:
                        exact_skip_out[cur_start + cand_i] = 1
                    break


def load_row_map(split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Возвращает (hv_row_map, fr_offsets, fr_sizes) для сплита с проверкой mismatches == 0."""
    fr_dir = FRESH_ROOT / split
    hv_dir = HV_FLAT_ROOT / split
    fr_feeds = np.load(fr_dir / "feed_id.npy").astype(np.int64)
    fr_m = np.load(fr_dir / "M.npy").astype(np.int64)
    fr_off = np.r_[0, np.cumsum(fr_m)[:-1]]
    n_cand = int(fr_m.sum())

    hv_df = pl.read_parquet(
        hv_dir / "feeds.parquet", columns=["fidx", "feed_id", "M", "cand_off"]
    ).sort("fidx")
    hv_feeds = hv_df["feed_id"].to_numpy().astype(np.int64)
    hv_m = hv_df["M"].to_numpy().astype(np.int64)
    hv_off = hv_df["cand_off"].to_numpy().astype(np.int64)

    hv_order = np.argsort(hv_feeds)
    hv_sorted = hv_feeds[hv_order]
    pos = np.searchsorted(hv_sorted, fr_feeds)
    assert np.array_equal(hv_sorted[pos], fr_feeds), f"{split}: feed_id mismatch"
    hv_of_fr_f = hv_order[pos]

    fr_items = np.load(fr_dir / "c_item_id.npy")[:n_cand]
    hv_items = np.load(hv_dir / "cand_item_id.npy")
    row_map = np.empty(n_cand, dtype=np.int32)
    mismatches = _build_hv_row_map(
        fr_off, fr_m, fr_items, hv_of_fr_f, hv_off, hv_m, hv_items, row_map
    )
    assert mismatches == 0, f"{split}: mismatches={mismatches}"
    return row_map, fr_off, fr_m


def build_prev_indices() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Строит причинные индексы (prev_train_fidx, dt_h) для train/val/test в порядке fresh_1113."""
    tr_u = np.load(FRESH_ROOT / "train/user_id.npy").astype(np.int64)
    tr_ts = np.load(FRESH_ROOT / "train/ts.npy").astype(np.int64)
    logged = tr_u > 0
    order = np.lexsort((tr_ts[logged], tr_u[logged]))
    sorted_u = tr_u[logged][order]
    sorted_ts = tr_ts[logged][order]
    sorted_f = np.flatnonzero(logged)[order].astype(np.int32)
    tr_prev, tr_dt = _link_train_prev(sorted_u, sorted_ts, sorted_f, len(tr_u))

    last_mask = np.ones(len(sorted_u), dtype=np.bool_)
    last_mask[:-1] = sorted_u[:-1] != sorted_u[1:]
    u_keys = sorted_u[last_mask]
    u_last_f = sorted_f[last_mask]
    u_last_ts = sorted_ts[last_mask]

    out: dict[str, tuple[np.ndarray, np.ndarray]] = {"train": (tr_prev, tr_dt)}
    for split in ("val", "test"):
        sp_u = np.load(FRESH_ROOT / split / "user_id.npy").astype(np.int64)
        sp_ts = np.load(FRESH_ROOT / split / "ts.npy").astype(np.int64)
        pos = np.searchsorted(u_keys, sp_u)
        ok = (sp_u > 0) & (pos < len(u_keys))
        safe = np.where(ok, pos, 0)
        matched = ok & (u_keys[safe] == sp_u) & (u_last_ts[safe] < sp_ts)
        prev_feed = np.where(matched, u_last_f[safe], -1).astype(np.int32)
        dt_hours = np.where(matched, (sp_ts - u_last_ts[safe]) / 3600.0, 0.0).astype(
            np.float32
        )
        out[split] = (prev_feed, dt_hours)
        LOGGER.info(
            "%s prev_train matched: %d / %d (%.2f%%)",
            split,
            int(matched.sum()),
            len(sp_u),
            100.0 * float(matched.mean()),
        )
    LOGGER.info(
        "train prev_train matched: %d / %d (%.2f%%)",
        int((tr_prev >= 0).sum()),
        len(tr_u),
        100.0 * float((tr_prev >= 0).mean()),
    )
    return out


def load_emb_gpu(split: str, device: torch.device) -> torch.Tensor:
    """Загружает таблицу int8-эмбеддингов сплита на GPU."""
    emb_dir = COMP_ROOT / split / "item_embeddings"
    meta = json.loads((emb_dir / "data.meta").read_text(encoding="utf-8"))
    emb_mm = np.memmap(
        emb_dir / "data.memmap", dtype=np.int8, mode="r", shape=tuple(meta["shape"])
    )
    return torch.from_numpy(np.array(emb_mm, copy=True)).to(device)


@torch.no_grad()
def compute_gpu_skip_cosines(
    ret_feeds: np.ndarray,
    cur_off: np.ndarray,
    cur_m: np.ndarray,
    cur_eidx: np.ndarray,
    pool_skip_eidx: np.ndarray,
    pool_clk_eidx: np.ndarray,
    cur_emb_gpu: torch.Tensor,
    tr_emb_gpu: torch.Tensor,
    out_mm: np.ndarray,
    device: torch.device,
) -> None:
    """Считает max_cos_skip (25), max_cos_clk (26) и skip_margin (27) батчами на H100."""
    n_ret = len(ret_feeds)
    batch_feeds = 1024
    for b_start in range(0, n_ret, batch_feeds):
        b_end = min(n_ret, b_start + batch_feeds)
        f_sub = ret_feeds[b_start:b_end]
        m_sub = cur_m[f_sub]
        off_sub = cur_off[f_sub]
        m_max = int(m_sub.max())
        bsz = len(f_sub)

        c_eidx = np.full((bsz, m_max), -1, dtype=np.int32)
        for row_i in range(bsz):
            length = int(m_sub[row_i])
            c_eidx[row_i, :length] = cur_eidx[off_sub[row_i] : off_sub[row_i] + length]
        c_eidx_t = torch.from_numpy(c_eidx).to(device=device, dtype=torch.long)
        sk_eidx_t = torch.from_numpy(pool_skip_eidx[b_start:b_end]).to(
            device=device, dtype=torch.long
        )
        ck_eidx_t = torch.from_numpy(pool_clk_eidx[b_start:b_end]).to(
            device=device, dtype=torch.long
        )

        c_vec = torch.nn.functional.normalize(
            cur_emb_gpu[c_eidx_t.clamp(min=0)].float(), dim=-1, eps=1e-6
        )
        c_valid = c_eidx_t >= 0
        c_vec = c_vec * c_valid.unsqueeze(-1).float()

        sk_vec = torch.nn.functional.normalize(
            tr_emb_gpu[sk_eidx_t.clamp(min=0)].float(), dim=-1, eps=1e-6
        )
        sk_valid = sk_eidx_t >= 0
        cos_sk = torch.bmm(c_vec, sk_vec.transpose(1, 2)).masked_fill(
            ~sk_valid[:, None, :], -2.0
        )
        zeros = torch.zeros_like(c_valid, dtype=torch.float32)
        has_sk = sk_valid.any(dim=1)[:, None] & c_valid
        max_sk = torch.where(has_sk, cos_sk.max(dim=-1).values, zeros)

        ck_vec = torch.nn.functional.normalize(
            tr_emb_gpu[ck_eidx_t.clamp(min=0)].float(), dim=-1, eps=1e-6
        )
        ck_valid = ck_eidx_t >= 0
        cos_ck = torch.bmm(c_vec, ck_vec.transpose(1, 2)).masked_fill(
            ~ck_valid[:, None, :], -2.0
        )
        has_ck = ck_valid.any(dim=1)[:, None] & c_valid
        max_ck = torch.where(has_ck, cos_ck.max(dim=-1).values, zeros)
        margin = torch.where(has_sk & has_ck, max_ck - max_sk, zeros)

        sk_np = max_sk.cpu().numpy().astype(np.float16)
        ck_np = max_ck.cpu().numpy().astype(np.float16)
        mg_np = margin.cpu().numpy().astype(np.float16)
        for row_i in range(bsz):
            start = int(off_sub[row_i])
            length = int(m_sub[row_i])
            out_mm[start : start + length, N_CTX + 4] = sk_np[row_i, :length]
            out_mm[start : start + length, N_CTX + 5] = ck_np[row_i, :length]
            out_mm[start : start + length, N_CTX + 6] = mg_np[row_i, :length]


def save_aligned_plight_teacher(
    row_map: np.ndarray,
    fr_off: np.ndarray,
    fr_m: np.ndarray,
    tr_y: np.ndarray,
) -> None:
    """Переносит plight_a.npy в порядок fresh_1113/train, z-нормирует по лентам и проверяет gap."""
    started = time.time()
    open_mm: Any = np.lib.format.open_memmap
    plight_path = OUT_DIR / "plight_a_nn7d_f16.npy"
    if plight_path.exists():
        LOGGER.info("Reusing existing %s", plight_path.name)
        return
    hv_plight = np.load(PLIGHT_SRC)
    aligned_pl = hv_plight[row_map]
    z_f32 = np.empty(len(row_map), dtype=np.float32)
    _z_scale_per_feed(aligned_pl, fr_off, fr_m, LOGIT_SCALE, z_f32)
    out_t = open_mm(plight_path, mode="w+", dtype=np.float16, shape=(len(row_map), 2))
    out_t[:, 0] = z_f32.astype(np.float16)
    out_t[:, 1] = np.float16(0.0)
    out_t.flush()
    sub_t = np.asarray(out_t[:2_000_000, 0], dtype=np.float32)
    assert np.isfinite(sub_t).all(), "plight_a has NaN/Inf"
    gap = float(
        sub_t[tr_y[:2_000_000] > 0].mean() - sub_t[tr_y[:2_000_000] == 0].mean()
    )
    assert gap > 0.50, f"plight_a alignment bad: gap={gap:.4f}"
    LOGGER.info(
        "Saved %s (N=%d, pos-neg gap=+%.4f, %.1fs)",
        plight_path.name,
        len(row_map),
        gap,
        time.time() - started,
    )


def save_aligned_prandom_clean() -> None:
    """Align ranker train_prandom.npz to fresh_1113/train feed order with NaN -> 0.0."""
    dst = OUT_DIR / "train_prandom_clean.npy"
    if dst.exists():
        return
    hv_feeds = pl.read_parquet(
        HV_FLAT_ROOT / "train/feeds.parquet", columns=["fidx", "feed_id"]
    ).sort("fidx")
    hv_fid = hv_feeds["feed_id"].to_numpy().astype(np.int64)
    hv_pr = np.nan_to_num(
        np.load(PRANDOM_SRC)["p_random"].astype(np.float32), nan=0.0
    ).clip(0.0, 1.0)
    fr_fid = np.load(FRESH_ROOT / "train/feed_id.npy").astype(np.int64)
    order = np.argsort(hv_fid)
    pos = np.searchsorted(hv_fid[order], fr_fid)
    aligned = hv_pr[order[pos]].astype(np.float32)
    np.save(dst, aligned)
    LOGGER.info(
        "Saved %s (N=%d, mean=%.4f)", dst.name, len(aligned), float(aligned.mean())
    )


def build_all() -> None:
    """Строит plight_a_nn7d_f16.npy и {train,val,test}_stat28.npy в val_h100/feat."""
    started = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    save_aligned_prandom_clean()
    device = torch.device("cuda:0")
    open_mm: Any = np.lib.format.open_memmap

    prev_map = build_prev_indices()
    tr_m = np.load(FRESH_ROOT / "train/M.npy").astype(np.int64)
    tr_off = np.r_[0, np.cumsum(tr_m)[:-1]]
    n_tr = int(tr_m.sum())
    tr_items = np.load(FRESH_ROOT / "train/c_item_id.npy")[:n_tr]
    tr_y = np.load(FRESH_ROOT / "train/c_target.npy")[:n_tr]
    tr_pos = np.load(FRESH_ROOT / "train/c_pos.npy")[:n_tr]
    tr_eidx = np.load(FRESH_ROOT / "train/c_emb.npy")[:n_tr].astype(np.int32)
    tr_emb_gpu = load_emb_gpu("train", device)

    for split in ("val", "test", "train"):
        split_started = time.time()
        row_map, fr_off, fr_m = load_row_map(split)
        n_cand = int(fr_m.sum())
        if split == "train":
            save_aligned_plight_teacher(row_map, fr_off, fr_m, tr_y)

        dst_path = OUT_DIR / f"{split}_stat27.npy"
        out_mm = open_mm(dst_path, mode="w+", dtype=np.float16, shape=(n_cand, N_TOTAL))
        for col_i, col_name in enumerate(STAT_CTX_COLS):
            raw = np.nan_to_num(
                np.load(HV_CACHE_ROOT / split / f"{col_name}.npy").astype(np.float32),
                nan=0.0,
            )
            out_mm[:, col_i] = np.clip(raw[row_map], -10.0, 10.0).astype(np.float16)

        pf_arr, dt_arr = prev_map[split]
        out_mm[:, N_CTX + 0] = np.repeat((pf_arr >= 0).astype(np.float16), fr_m)
        out_mm[:, N_CTX + 1] = np.repeat(
            (np.log1p(dt_arr) / 6.0).astype(np.float16), fr_m
        )
        out_mm[:, N_CTX + 2 : N_TOTAL] = np.float16(0.0)

        ret_feeds = np.flatnonzero(pf_arr >= 0).astype(np.int32)
        cur_items = (
            tr_items
            if split == "train"
            else np.load(FRESH_ROOT / split / "c_item_id.npy")[:n_cand]
        )
        cur_eidx = (
            tr_eidx
            if split == "train"
            else np.load(FRESH_ROOT / split / "c_emb.npy")[:n_cand].astype(np.int32)
        )
        exact_sk = np.zeros(n_cand, dtype=np.uint8)
        exact_ck = np.zeros(n_cand, dtype=np.uint8)
        pool_sk = np.full((len(ret_feeds), MAX_SKIP), -1, dtype=np.int32)
        pool_ck = np.full((len(ret_feeds), MAX_CLK), -1, dtype=np.int32)
        _compute_exact_skip_and_pools(
            ret_feeds,
            pf_arr,
            fr_off,
            fr_m,
            cur_items,
            tr_off,
            tr_m,
            tr_items,
            tr_y,
            tr_pos,
            tr_eidx,
            exact_sk,
            exact_ck,
            pool_sk,
            pool_ck,
        )
        out_mm[:, N_CTX + 2] = exact_sk
        out_mm[:, N_CTX + 3] = exact_ck

        cur_emb_gpu = tr_emb_gpu if split == "train" else load_emb_gpu(split, device)
        compute_gpu_skip_cosines(
            ret_feeds,
            fr_off,
            fr_m,
            cur_eidx,
            pool_sk,
            pool_ck,
            cur_emb_gpu,
            tr_emb_gpu,
            out_mm,
            device,
        )
        if split != "train":
            del cur_emb_gpu
            torch.cuda.empty_cache()
        out_mm.flush()
        LOGGER.info(
            "Saved %s shape=%s exact_skip=%d exact_clk=%d (%.1fs)",
            dst_path.name,
            out_mm.shape,
            int((exact_sk > 0).sum()),
            int((exact_ck > 0).sum()),
            time.time() - split_started,
        )
    LOGGER.info("BUILD_STAT28_DONE in %.1fs", time.time() - started)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout
    )
    build_all()
