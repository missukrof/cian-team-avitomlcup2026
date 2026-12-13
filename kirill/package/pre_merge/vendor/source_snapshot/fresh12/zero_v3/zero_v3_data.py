"""Hybrid CPU/GPU data loader and local val evaluator for Zero-Distillation V3."""

from __future__ import annotations

import json
import os
import logging
import queue
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as fn

from fast_batch_loader import (
    FastRamBuffers,
    gather_batch_fast,
    prepare_fast_ram_buffers,
)
from zero_v3_model import (
    AB23_KEEP_COLS,
    F5W_HAS_NEXT_COL,
    N_DF_RAW,
    N_IST_RAW,
    TAIL_START_POS,
)


LOGGER = logging.getLogger(__name__)
FRESH_ROOT = Path(os.environ.get("AVITO_FRESH_ROOT", "work/fresh_1113/data"))
F5WT_TRAIN_PATH = Path(
    os.environ.get("AVITO_F5WT_PATH", "work/fresh4_1118/data/feat/train_f5wt.npy")
)
V5B_CACHE = Path(os.environ.get("AVITO_ZERO_CACHE", "work/fresh12_1126/zero_v3/cache"))
EMB_ROOT = Path(
    os.environ.get("AVITO_RAW_ROOT", "work/avito_jupyter_bundle/work/data/competition")
)
PRANDOM_FIXED_PATH = Path(
    os.environ.get(
        "AVITO_PRANDOM_PATH",
        "work/fresh12_1126/zero_v3/cache/train_prandom_fixed_full.npy",
    )
)


def z_by_feed_np(
    scores: np.ndarray, starts: np.ndarray, sizes: np.ndarray, feed_idx: np.ndarray
) -> np.ndarray:
    """Zero-mean unit-std per-feed standardization of flat scores."""
    vals = scores.astype(np.float64, copy=False)
    means = np.add.reduceat(vals, starts) / sizes
    diff = vals - means[feed_idx]
    stds = np.sqrt(np.maximum(np.add.reduceat(diff * diff, starts) / sizes, 1e-12))
    return diff / stds[feed_idx]


def ndcg_per_feed_np(
    scores: np.ndarray, targets: np.ndarray, feed_idx: np.ndarray
) -> np.ndarray:
    """Exact Avito per-feed NDCG (all positions, log2(rank+2) discount)."""
    n_feeds = int(feed_idx[-1]) + 1
    order = np.lexsort((-scores, feed_idx))
    f_ord = feed_idx[order]
    y_ord = targets[order].astype(np.float64)
    counts = np.bincount(f_ord, minlength=n_feeds)
    starts = np.r_[0, np.cumsum(counts[:-1])]
    ranks = np.arange(len(scores), dtype=np.float64) - np.repeat(starts, counts)
    disc = 1.0 / np.log2(ranks + 2.0)
    dcg = np.add.reduceat(y_ord * disc, starts)

    y_order = np.lexsort((-targets, feed_idx))
    idcg = np.add.reduceat(targets[y_order].astype(np.float64) * disc, starts)
    return np.where(idcg > 0.0, dcg / np.maximum(idcg, 1e-12), 0.0)


def build_feed_tfeat_np(timestamps: np.ndarray) -> np.ndarray:
    """Build 7 stationary Moscow-time features [N_feeds, 7]: hour sin/cos (1x, 2x), dow sin/cos, is_weekend."""
    ts_msk = timestamps.astype(np.int64) + 3 * 3600
    hour_frac = (ts_msk % 86400).astype(np.float64) / 86400.0
    dow = (((ts_msk // 86400) + 3) % 7).astype(np.float64)
    two_pi = 2.0 * np.pi
    return np.column_stack(
        [
            np.sin(two_pi * hour_frac),
            np.cos(two_pi * hour_frac),
            np.sin(2.0 * two_pi * hour_frac),
            np.cos(2.0 * two_pi * hour_frac),
            np.sin(two_pi * dow / 7.0),
            np.cos(two_pi * dow / 7.0),
            (dow >= 5.0).astype(np.float64),
        ]
    ).astype(np.float32)


def _pack_chunk_token_budget(
    chunk: np.ndarray,
    sizes: np.ndarray,
    hist_sizes: np.ndarray,
    hmax: int,
    max_candidates: int,
    max_feeds: int,
    token_budget: int,
) -> list[np.ndarray]:
    """Sort chunk by M*1000 + min(H, hmax) and greedily pack batches under (max_feeds, max_candidates, token_budget)."""
    m_vals = sizes[chunk]
    h_vals = np.minimum(hist_sizes[chunk], hmax)
    order = np.argsort(m_vals * 1000 + h_vals, kind="stable")
    chunk = chunk[order]
    m_sorted = m_vals[order]
    h_sorted = h_vals[order]

    out: list[np.ndarray] = []
    pos = 0
    n_chunk = len(chunk)
    while pos < n_chunk:
        end_lim = min(pos + max_feeds, n_chunk)
        cur_max_m = int(m_sorted[pos])
        cur_max_h = int(h_sorted[pos])
        batch_len = 1
        while pos + batch_len < end_lim:
            nxt_m = int(m_sorted[pos + batch_len])
            nxt_h = int(h_sorted[pos + batch_len])
            cand_m = nxt_m if nxt_m > cur_max_m else cur_max_m
            cand_h = nxt_h if nxt_h > cur_max_h else cur_max_h
            nxt_len = batch_len + 1
            if (
                nxt_len * cand_m > max_candidates
                or nxt_len * (cand_m + cand_h) > token_budget
            ):
                break
            cur_max_m, cur_max_h, batch_len = cand_m, cand_h, nxt_len
        out.append(chunk[pos : pos + batch_len])
        pos += batch_len
    return out


def plan_batches(
    sizes: np.ndarray,
    feed_ids: np.ndarray,
    max_candidates: int,
    max_feeds: int,
    shuffle: bool,
    rng: np.random.Generator,
    chunk_size: int = 65_536,
    hist_sizes: np.ndarray | None = None,
    hmax: int = 256,
    bucket_2d: bool = False,
    token_budget: int = 0,
) -> list[np.ndarray]:
    """Length-bucketed (1D M, 2D (M//16, H), or 2D token-budget) feed batch planner."""
    ids = np.array(feed_ids, dtype=np.int64, copy=True)
    if shuffle:
        ids = rng.permutation(ids)
    batches: list[np.ndarray] = []
    for start in range(0, len(ids), chunk_size):
        chunk = ids[start : start + chunk_size]
        if token_budget > 0 and hist_sizes is not None:
            batches.extend(
                _pack_chunk_token_budget(
                    chunk,
                    sizes,
                    hist_sizes,
                    hmax,
                    max_candidates,
                    max_feeds,
                    token_budget,
                )
            )
            continue
        if bucket_2d and hist_sizes is not None:
            m_vals = sizes[chunk]
            h_vals = np.minimum(hist_sizes[chunk], hmax)
            chunk = chunk[np.lexsort((m_vals, h_vals, m_vals // 16))]
        else:
            chunk = chunk[np.argsort(sizes[chunk], kind="stable")]
        pos = 0
        while pos < len(chunk):
            batch_len = min(max_feeds, len(chunk) - pos)
            while batch_len > 1:
                max_m = int(sizes[chunk[pos : pos + batch_len]].max())
                if batch_len * max_m <= max_candidates:
                    break
                fit = int(max_candidates // max(max_m, 1))
                batch_len = max(1, fit if fit < batch_len else batch_len - 1)
            batches.append(chunk[pos : pos + batch_len])
            pos += batch_len
    if shuffle:
        perm = rng.permutation(len(batches))
        batches = [batches[idx] for idx in perm]
    return batches


def build_epoch_plan(
    sizes: np.ndarray,
    feed_ids: np.ndarray,
    epochs: float,
    max_candidates: int,
    max_feeds: int,
    seed: int,
    hist_sizes: np.ndarray | None = None,
    hmax: int = 256,
    bucket_2d: bool = False,
    token_budget: int = 0,
) -> tuple[list[np.ndarray], int]:
    """Build multi-epoch shuffled batch plan for fractional epochs."""
    full_epochs = int(np.ceil(epochs))
    all_batches: list[np.ndarray] = []
    steps_per_epoch = 0
    for ep_idx in range(full_epochs):
        rng = np.random.default_rng(seed + 1009 * ep_idx)
        ep_batches = plan_batches(
            sizes,
            feed_ids,
            max_candidates,
            max_feeds,
            shuffle=True,
            rng=rng,
            hist_sizes=hist_sizes,
            hmax=hmax,
            bucket_2d=bucket_2d,
            token_budget=token_budget,
        )
        if ep_idx == 0:
            steps_per_epoch = len(ep_batches)
        all_batches.extend(ep_batches)
    target_steps = max(1, round(epochs * steps_per_epoch))
    return all_batches[:target_steps], steps_per_epoch


def _load_emb_table(
    split_name: str, emb_gpu: bool, device: torch.device
) -> tuple[torch.Tensor, int | None]:
    """Load int8 embedding memmap; when emb_gpu=True append a zero pad row in VRAM for zero-mask lookup."""
    emb_dir = EMB_ROOT / split_name / "item_embeddings"
    if not (emb_dir / "data.meta").exists():
        emb_dir = EMB_ROOT / split_name
    meta = json.loads((emb_dir / "data.meta").read_text())
    emb_mm = np.memmap(
        emb_dir / "data.memmap", dtype=np.int8, mode="r", shape=tuple(meta["shape"])
    )
    if not emb_gpu:
        return torch.from_numpy(emb_mm), None
    n_emb, emb_dim = int(emb_mm.shape[0]), int(emb_mm.shape[1])
    table = torch.empty((n_emb + 1, emb_dim), dtype=torch.int8, device=device)
    table[:n_emb].copy_(
        torch.from_numpy(np.ascontiguousarray(emb_mm)), non_blocking=False
    )
    table[n_emb].zero_()
    return table, n_emb


class HybridZeroSplit:
    """Split reader supporting Stage 1 (ODS + ab_all23 + f5w_4d, 0 classic/ist) and Stage 2 warm-start."""

    def __init__(
        self,
        split_name: str,
        device: torch.device,
        hmax: int = 256,
        emb_gpu: bool = False,
        use_ab: bool = True,
        use_classic: bool = False,
        classic_k3: bool = False,
        use_ist: bool = False,
        use_df: bool = False,
        f5_mode: str = "4d",
        fast_ram: bool = False,
        pad_mult: int = 1,
        use_cpp_loader: bool = False,
    ) -> None:
        self.name = split_name
        self.device = device
        self.hmax = hmax
        self.use_ab = use_ab
        self.use_classic = use_classic
        self.use_ist = use_ist
        self.use_df = use_df
        self.f5_mode = f5_mode
        self.pad_mult = pad_mult
        self.use_cpp_loader = use_cpp_loader
        self.fast_buffers: FastRamBuffers | None = None
        is_train = split_name == "train"
        base_dir = FRESH_ROOT / split_name

        def load_fr(fname: str) -> np.ndarray:
            return np.load(
                base_dir / f"{fname}.npy", mmap_mode="r" if is_train else None
            )

        self.sizes = np.array(load_fr("M"), dtype=np.int64)
        self.hist_sizes = np.array(load_fr("H"), dtype=np.int64)
        self.n_feeds = len(self.sizes)
        self.n_rows = int(self.sizes.sum())
        self.cand_off = np.r_[0, np.cumsum(self.sizes)]
        self.hist_off = np.r_[0, np.cumsum(self.hist_sizes)]
        self.timestamps = np.array(load_fr("ts"), dtype=np.int64)
        self.user_ids = np.array(load_fr("user_id"), dtype=np.int64)
        self.tfeat = build_feed_tfeat_np(self.timestamps)

        self.cand_f = [load_fr(f"c_f{idx}") for idx in range(1, 6)]
        self.cand_emb = load_fr("c_emb")
        self.cand_cat = load_fr("c_cat")
        self.targets = (
            load_fr("c_target") if (base_dir / "c_target.npy").exists() else None
        )
        self.positions = load_fr("c_pos") if (base_dir / "c_pos.npy").exists() else None
        self.hist_emb = load_fr("h_emb")
        self.hist_cat = load_fr("h_cat")
        self.hist_et = load_fr("h_etype")
        self.hist_es = load_fr("h_esrc")
        self.hist_item = load_fr("h_item_id")
        self.user_emb = load_fr("user_emb")

        self.emb_table, self.emb_pad_idx = _load_emb_table(split_name, emb_gpu, device)

        self.ab_cols = np.array(AB23_KEEP_COLS, dtype=np.int64)
        self.hv_to_fr: np.ndarray | None = None
        self.fr_to_hv: np.ndarray | None = None
        self.fr_to_hv_eval: np.ndarray | None = None
        self.ab_train: np.ndarray | None = None
        self.ab_a: np.ndarray | None = None
        self.ab_b: np.ndarray | None = None
        self.classic: np.ndarray | None = None
        self.ist: np.ndarray | None = None
        self.df_arr: np.ndarray | None = None
        self.prandom: np.ndarray | None = None
        self.f5w_old: np.ndarray | None = None
        self.f5w_4d: np.ndarray | None = None

        if is_train:
            self._load_train_aux()
        else:
            self._load_eval_aux(classic_k3)
        if fast_ram:
            self.enable_fast_ram(pad_mult=pad_mult, use_cpp_loader=use_cpp_loader)

    def enable_fast_ram(self, pad_mult: int = 16, use_cpp_loader: bool = True) -> None:
        """Pre-pack split arrays into contiguous RAM tensors for C++/OpenMP or fast NumPy gather."""
        self.pad_mult = pad_mult
        self.use_cpp_loader = use_cpp_loader
        if self.fast_buffers is not None:
            return
        self.fast_buffers = prepare_fast_ram_buffers(
            split_name=self.name,
            n_rows=self.n_rows,
            cand_off=self.cand_off,
            hist_off=self.hist_off,
            sizes=self.sizes,
            hist_sizes=self.hist_sizes,
            cand_f=self.cand_f,
            cand_emb=self.cand_emb,
            cand_cat=self.cand_cat,
            f5w=self.f5w,
            hist_emb=self.hist_emb,
            hist_cat=self.hist_cat,
            hist_et=self.hist_et,
            hist_es=self.hist_es,
            hist_item=self.hist_item,
            user_emb=self.user_emb,
            user_ids=self.user_ids,
            tfeat=self.tfeat,
            ab_cols=self.ab_cols,
            hv_to_fr=self.hv_to_fr,
            ab_train=self.ab_train,
            ab_a=self.ab_a,
            ab_b=self.ab_b,
            classic=self.classic,
            ist=self.ist,
            df_arr=self.df_arr,
            targets=self.targets,
            positions=self.positions,
            prandom=self.prandom,
        )
        self.hv_to_fr = None

    def _load_train_aux(self) -> None:
        """Load train auxiliary arrays without touching classic41/ist2 when disabled."""
        if self.use_ab or self.use_classic:
            hv_to_fr = np.load(V5B_CACHE / "train_hv_to_fr.npy")
            if (
                len(hv_to_fr) != self.n_rows
                or int(hv_to_fr.min()) != 0
                or int(hv_to_fr.max()) != self.n_rows - 1
            ):
                raise ValueError(
                    f"Invalid train_hv_to_fr bijection: len={len(hv_to_fr)} vs n_rows={self.n_rows}"
                )
            fr_to_hv = np.empty(self.n_rows, dtype=np.int32)
            fr_to_hv[hv_to_fr] = np.arange(self.n_rows, dtype=np.int32)
            sample = np.arange(0, self.n_rows, 9973, dtype=np.int64)
            if not np.array_equal(fr_to_hv[hv_to_fr[sample]], sample):
                raise ValueError("train_hv_to_fr inverse check failed")
            self.hv_to_fr = hv_to_fr
            self.fr_to_hv = fr_to_hv

        if self.use_ab:
            self.ab_train = np.load(V5B_CACHE / "train_ab_counts.npy", mmap_mode="r")
        if self.use_classic:
            self.classic = np.load(V5B_CACHE / "train_classic41_hv.npy", mmap_mode="r")
        if self.use_ist:
            self.ist = np.load(V5B_CACHE / "train_ist2c_fr.npy", mmap_mode="r")
            if len(self.ist) != self.n_rows:
                raise ValueError(
                    f"train_ist2c_fr length mismatch: {len(self.ist)} vs {self.n_rows}"
                )
        if self.use_df:
            self.df_arr = np.load(V5B_CACHE / "train_df13_fr.npy", mmap_mode="r")
            if len(self.df_arr) != self.n_rows:
                raise ValueError(
                    f"train_df13_fr length mismatch: {len(self.df_arr)} vs {self.n_rows}"
                )

        self.f5w = np.load(F5WT_TRAIN_PATH, mmap_mode="r")
        self.prandom = (
            np.nan_to_num(np.load(PRANDOM_FIXED_PATH), nan=0.0)
            .clip(0.0, 1.0)
            .astype(np.float32)
        )

    def _load_eval_aux(self, classic_k3: bool) -> None:
        """Load val/test auxiliary arrays aligned to fresh_1113 order (f5w_4d loaded directly in fr order)."""
        if self.use_ab or self.use_classic:
            fr_to_hv_small = np.load(V5B_CACHE / f"{self.name}_fr_to_hv.npy").astype(
                np.int64
            )
            if len(fr_to_hv_small) != self.n_rows:
                raise ValueError(
                    f"{self.name}_fr_to_hv length mismatch: {len(fr_to_hv_small)} vs {self.n_rows}"
                )
            self.fr_to_hv_eval = fr_to_hv_small
            if self.use_ab:
                ab_a_hv = np.load(V5B_CACHE / f"{self.name}_ab_counts_A.npy")
                ab_b_hv = np.load(V5B_CACHE / f"{self.name}_ab_counts_B.npy")
                self.ab_a = np.ascontiguousarray(
                    ab_a_hv[fr_to_hv_small][:, self.ab_cols], dtype=np.float16
                )
                self.ab_b = np.ascontiguousarray(
                    ab_b_hv[fr_to_hv_small][:, self.ab_cols], dtype=np.float16
                )
            if self.use_classic:
                tag = f"{self.name}_k3" if classic_k3 else self.name
                cls_hv = np.load(V5B_CACHE / f"{tag}_classic41_hv.npy")
                self.classic = np.ascontiguousarray(
                    cls_hv[fr_to_hv_small], dtype=np.float16
                )

        if self.name == "val":
            self.f5w_4d = np.ascontiguousarray(
                np.load(V5B_CACHE / "val_f5w_4d_fr.npy"), dtype=np.float16
            )
            self.f5w_old = np.ascontiguousarray(
                np.load(V5B_CACHE / "val_f5w_old_fr.npy"), dtype=np.float16
            )
            self.f5w = self.f5w_4d if self.f5_mode == "4d" else self.f5w_old
        else:
            self.f5w_4d = np.ascontiguousarray(
                np.load(V5B_CACHE / "test_f5w_4d_fr.npy"), dtype=np.float16
            )
            self.f5w = self.f5w_4d

        if self.use_ist:
            ist_arr = np.load(V5B_CACHE / f"{self.name}_ist2fk3.npy", mmap_mode="r")
            if len(ist_arr) != self.n_rows:
                raise ValueError(
                    f"{self.name}_ist2fk3 length mismatch: {len(ist_arr)} vs {self.n_rows}"
                )
            self.ist = np.ascontiguousarray(ist_arr, dtype=np.float16)

        if self.use_df:
            df_arr = np.load(V5B_CACHE / f"{self.name}_df13_fr.npy", mmap_mode="r")
            if len(df_arr) != self.n_rows:
                raise ValueError(
                    f"{self.name}_df13_fr length mismatch: {len(df_arr)} vs {self.n_rows}"
                )
            self.df_arr = np.ascontiguousarray(df_arr, dtype=np.float16)

    def switch_f5_mode(self, mode: str) -> None:
        """Switch val f5w array between honest 4-day (4d) and legacy 2-day (old) in fr order."""
        if self.name != "val":
            return
        if mode == "4d" and self.f5w_4d is not None:
            self.f5w = self.f5w_4d
            self.f5_mode = "4d"
        elif mode == "old" and self.f5w_old is not None:
            self.f5w = self.f5w_old
            self.f5_mode = "old"
        else:
            raise ValueError(f"Invalid f5_mode={mode}")
        if self.fast_buffers is not None:
            self.fast_buffers.f5w = torch.from_numpy(
                np.ascontiguousarray(self.f5w, dtype=np.float16)
            )

    def switch_classic_k3(self, use_k3: bool) -> None:
        """Swap classic41 array between K=1 and K=3 when use_classic is enabled."""
        if not self.use_classic or self.fr_to_hv_eval is None:
            return
        tag = f"{self.name}_k3" if use_k3 else self.name
        cls_hv = np.load(V5B_CACHE / f"{tag}_classic41_hv.npy")
        self.classic = np.ascontiguousarray(
            cls_hv[self.fr_to_hv_eval], dtype=np.float16
        )
        if self.fast_buffers is not None:
            self.fast_buffers.classic = torch.from_numpy(self.classic)

    def _pack_aux_and_targets(
        self,
        feed_ids: np.ndarray,
        row_cand: np.ndarray,
        col_cand: np.ndarray,
        src_fr: np.ndarray,
        bsz: int,
        max_c: int,
        ab_mode: str,
    ) -> dict[str, Any]:
        """Gather active auxiliary arrays, targets, positions, and prandom into padded CPU tensors."""
        f5_pad = np.zeros((bsz, max_c, self.f5w.shape[1]), dtype=np.float16)
        f5_pad[row_cand, col_cand] = self.f5w[src_fr]
        extra: dict[str, Any] = {"f5_raw": torch.from_numpy(f5_pad)}

        if self.name == "train":
            src_hv = self.fr_to_hv[src_fr] if self.fr_to_hv is not None else None
            if self.use_ab and self.ab_train is not None and src_hv is not None:
                ab_pad = np.zeros((bsz, max_c, len(self.ab_cols)), dtype=np.float16)
                ab_pad[row_cand, col_cand] = self.ab_train[src_hv][:, self.ab_cols]
                extra["ab_raw"] = torch.from_numpy(ab_pad)
            if self.use_classic and self.classic is not None and src_hv is not None:
                cls_pad = np.zeros(
                    (bsz, max_c, self.classic.shape[1]), dtype=np.float16
                )
                cls_pad[row_cand, col_cand] = self.classic[src_hv]
                extra["classic_raw"] = torch.from_numpy(cls_pad)
        else:
            if self.use_ab:
                ab_src = self.ab_a if ab_mode == "A" else self.ab_b
                if ab_src is None:
                    raise RuntimeError(f"Missing eval ab_{ab_mode}")
                ab_pad = np.zeros((bsz, max_c, len(self.ab_cols)), dtype=np.float16)
                ab_pad[row_cand, col_cand] = ab_src[src_fr]
                extra["ab_raw"] = torch.from_numpy(ab_pad)
            if self.use_classic and self.classic is not None:
                cls_pad = np.zeros(
                    (bsz, max_c, self.classic.shape[1]), dtype=np.float16
                )
                cls_pad[row_cand, col_cand] = self.classic[src_fr]
                extra["classic_raw"] = torch.from_numpy(cls_pad)

        if self.use_ist and self.ist is not None:
            ist_pad = np.zeros((bsz, max_c, N_IST_RAW), dtype=np.float16)
            ist_pad[row_cand, col_cand] = self.ist[src_fr]
            extra["ist_raw"] = torch.from_numpy(ist_pad)
        if self.use_df and self.df_arr is not None:
            df_pad = np.zeros((bsz, max_c, N_DF_RAW), dtype=np.float16)
            df_pad[row_cand, col_cand] = self.df_arr[src_fr]
            extra["df_raw"] = torch.from_numpy(df_pad)

        if self.targets is not None:
            y_pad = np.zeros((bsz, max_c), dtype=np.float32)
            y_pad[row_cand, col_cand] = self.targets[src_fr]
            extra["y"] = torch.from_numpy(y_pad)
        if self.positions is not None:
            pos_pad = np.zeros((bsz, max_c), dtype=np.float32)
            pos_pad[row_cand, col_cand] = self.positions[src_fr]
            extra["pos"] = torch.from_numpy(pos_pad)
        if self.prandom is not None:
            extra["prand"] = torch.from_numpy(self.prandom[feed_ids])
        return extra

    def make_batch(
        self, feed_ids: np.ndarray, ab_mode: str = "train", pin_memory: bool = False
    ) -> dict[str, Any]:
        """Assemble padded batch tensors in CPU memory (C++/OpenMP fast-RAM or legacy NumPy path)."""
        if self.fast_buffers is not None:
            return gather_batch_fast(
                self.fast_buffers,
                self.name,
                feed_ids,
                ab_mode,
                hmax=self.hmax,
                pad_mult=self.pad_mult,
                use_cpp=self.use_cpp_loader,
                pin_memory=pin_memory,
                need_src=self.name != "train",
            )
        bsz = len(feed_ids)
        m_b = self.sizes[feed_ids]
        h_b = np.minimum(self.hist_sizes[feed_ids], self.hmax)
        max_c = int(m_b.max())
        max_h = max(int(h_b.max()), 1)

        row_cand = np.repeat(np.arange(bsz), m_b)
        col_cand = np.arange(int(m_b.sum())) - np.repeat(np.cumsum(m_b) - m_b, m_b)
        src_fr = np.repeat(self.cand_off[feed_ids], m_b) + col_cand

        row_hist = np.repeat(np.arange(bsz), h_b)
        col_hist = np.arange(int(h_b.sum())) - np.repeat(np.cumsum(h_b) - h_b, h_b)
        src_h = np.repeat(self.hist_off[feed_ids], h_b) + col_hist

        cand_feat = np.zeros((bsz, max_c, 5), dtype=np.float32)
        cand_feat[row_cand, col_cand] = np.stack(
            [arr[src_fr] for arr in self.cand_f], axis=1
        )
        cand_emb_idx = np.full((bsz, max_c), -1, dtype=np.int64)
        cand_emb_idx[row_cand, col_cand] = self.cand_emb[src_fr]
        cand_cat = np.zeros((bsz, max_c), dtype=np.int64)
        cand_cat[row_cand, col_cand] = self.cand_cat[src_fr]
        cand_mask = np.zeros((bsz, max_c), dtype=bool)
        cand_mask[row_cand, col_cand] = True

        hist_emb_idx = np.full((bsz, max_h), -1, dtype=np.int64)
        hist_packed = np.zeros((bsz, max_h), dtype=np.int64)
        hist_mask = np.zeros((bsz, max_h), dtype=bool)
        hist_item = np.full((bsz, max_h), -1, dtype=np.int64)
        if len(src_h) > 0:
            hist_emb_idx[row_hist, col_hist] = self.hist_emb[src_h]
            hist_packed[row_hist, col_hist] = (
                self.hist_cat[src_h].astype(np.int64)
                | (self.hist_et[src_h].astype(np.int64) << 8)
                | (self.hist_es[src_h].astype(np.int64) << 16)
            )
            hist_mask[row_hist, col_hist] = True
            hist_item[row_hist, col_hist] = self.hist_item[src_h]

        out: dict[str, Any] = {
            "cf": torch.from_numpy(cand_feat),
            "ce": torch.from_numpy(cand_emb_idx),
            "cat": torch.from_numpy(cand_cat),
            "cm": torch.from_numpy(cand_mask),
            "he": torch.from_numpy(hist_emb_idx),
            "hx": torch.from_numpy(hist_packed),
            "hm": torch.from_numpy(hist_mask),
            "hi": torch.from_numpy(hist_item),
            "ue": torch.from_numpy(
                np.asarray(self.user_emb[feed_ids], dtype=np.float32)
            ),
            "uid_zero": torch.from_numpy(
                (self.user_ids[feed_ids] == 0).astype(np.float32)
            ),
            "Mb": torch.from_numpy(m_b.astype(np.float32)),
            "Hb": torch.from_numpy(self.hist_sizes[feed_ids].astype(np.float32)),
            "tfeat": torch.from_numpy(self.tfeat[feed_ids]),
            "src": src_fr,
        }
        out.update(
            self._pack_aux_and_targets(
                feed_ids, row_cand, col_cand, src_fr, bsz, max_c, ab_mode
            )
        )
        if pin_memory and torch.cuda.is_available():
            out = {
                key: (val.pin_memory() if torch.is_tensor(val) else val)
                for key, val in out.items()
            }
        return out

    def to_device(self, raw: dict[str, Any]) -> dict[str, Any]:
        """Move batch tensors to GPU and gather L2-normalized 128D embeddings + int8 norm/dot features."""
        dev = self.device
        out = {
            key: (val.to(dev, non_blocking=True) if torch.is_tensor(val) else val)
            for key, val in raw.items()
        }
        emb_table = self.emb_table
        ce_idx = out["ce"]
        he_idx = out["he"]

        if self.emb_pad_idx is not None:
            pad_idx = self.emb_pad_idx
            raw_c = emb_table[torch.where(ce_idx >= 0, ce_idx, pad_idx)].float()
            out["c_norm_log"] = torch.log1p(raw_c.norm(dim=-1))
            out["dot_user"] = (raw_c * out["ue"][:, None, :]).sum(dim=-1) / 10_000.0
            out["Ec"] = fn.normalize(raw_c, dim=-1)
            raw_h = emb_table[torch.where(he_idx >= 0, he_idx, pad_idx)].float()
            out["Eh"] = fn.normalize(raw_h, dim=-1)
            return out

        raw_c = (
            emb_table[ce_idx.clamp(min=0).to(emb_table.device)]
            .to(dev, non_blocking=True)
            .float()
        )
        valid_c = (ce_idx >= 0).unsqueeze(-1)
        raw_c = raw_c * valid_c
        out["c_norm_log"] = torch.log1p(raw_c.norm(dim=-1)) * (ce_idx >= 0).float()
        out["dot_user"] = (raw_c * out["ue"][:, None, :]).sum(dim=-1) / 10_000.0
        out["Ec"] = fn.normalize(raw_c, dim=-1) * valid_c

        raw_h = (
            emb_table[he_idx.clamp(min=0).to(emb_table.device)]
            .to(dev, non_blocking=True)
            .float()
        )
        valid_h = (he_idx >= 0).unsqueeze(-1)
        out["Eh"] = fn.normalize(raw_h, dim=-1) * valid_h
        return out


class BatchPrefetcher:
    """Multi-threaded CPU batch prefetcher keeping RTX 5090 fed without VRAM bloat."""

    def __init__(
        self,
        split: HybridZeroSplit,
        batches: list[np.ndarray],
        ab_mode: str = "train",
        workers: int = 6,
        depth: int = 16,
    ) -> None:
        self.split = split
        self.batches = batches
        self.ab_mode = ab_mode
        self.n_batches = len(batches)
        self.q: queue.Queue[dict[str, Any] | None] = queue.Queue(depth)
        self.lock = threading.Lock()
        self.cursor = 0
        self.threads = [
            threading.Thread(target=self._worker, daemon=True) for _ in range(workers)
        ]
        for thread in self.threads:
            thread.start()

    def _worker(self) -> None:
        while True:
            with self.lock:
                idx = self.cursor
                self.cursor += 1
            if idx >= self.n_batches:
                self.q.put(None)
                return
            self.q.put(self.split.make_batch(self.batches[idx], ab_mode=self.ab_mode))

    def __iter__(self) -> Iterator[dict[str, Any]]:
        done = 0
        while done < len(self.threads):
            item = self.q.get()
            if item is None:
                done += 1
                continue
            yield item


def measure_val_density(
    val_split: HybridZeroSplit,
) -> tuple[float, float, float, float, float, float]:
    """Measure val A feature densities (ab, classic_cf, f5_has_next, hist, et1_h64, et1_t64)."""
    ab_nz = (
        float((val_split.ab_a[:, 0] > 0.5).mean())
        if val_split.ab_a is not None
        else 0.0
    )
    cls_nz = (
        float((np.abs(val_split.classic[:, :24]).sum(axis=1) > 1e-6).mean())
        if val_split.classic is not None
        else 0.0
    )
    f5_nz = float((val_split.f5w[:, F5W_HAS_NEXT_COL] > 0.5).mean())
    h_nz = float(
        np.minimum(val_split.hist_sizes, val_split.hmax).mean() / float(val_split.hmax)
    )
    head_tot = head_et1 = tail_tot = tail_et1 = 0
    for fid in range(val_split.n_feeds):
        off = int(val_split.hist_off[fid])
        eff = min(int(val_split.hist_sizes[fid]), val_split.hmax)
        cut = min(eff, TAIL_START_POS)
        if cut > 0:
            head_tot += cut
            head_et1 += int((val_split.hist_et[off : off + cut] == 1).sum())
        if eff > cut:
            tail_tot += eff - cut
            tail_et1 += int((val_split.hist_et[off + cut : off + eff] == 1).sum())
    return (
        ab_nz,
        cls_nz,
        f5_nz,
        h_nz,
        head_et1 / max(head_tot, 1),
        tail_et1 / max(tail_tot, 1),
    )


class LocalValEvaluator:
    """Self-contained val evaluator using only fresh_1113 val ground truth (zero external caches required)."""

    def __init__(self) -> None:
        self.sizes = np.load(FRESH_ROOT / "val/M.npy").astype(np.int64)
        self.starts = np.r_[0, np.cumsum(self.sizes[:-1])]
        self.feed_idx = np.repeat(
            np.arange(len(self.sizes), dtype=np.int64), self.sizes
        )
        self.targets = np.load(FRESH_ROOT / "val/c_target.npy").astype(np.float64)
        self.timestamps = np.load(FRESH_ROOT / "val/ts.npy").astype(np.int64)
        mask_path = FRESH_ROOT / "feat/val_clean_feed_mask.npy"
        if mask_path.exists():
            self.clean = np.load(mask_path).astype(bool)
        else:
            self.clean = np.ones(len(self.sizes), dtype=bool)
        self.clean_rows = self.clean[self.feed_idx]
        d1_cut = int(self.timestamps.min()) + 86_400
        self.d1 = self.clean & (self.timestamps < d1_cut)
        self.d2 = self.clean & (self.timestamps >= d1_cut)
        ist_path = FRESH_ROOT / "feat/val_ist2.npy"
        if ist_path.exists():
            ist0 = np.load(ist_path, mmap_mode="r")[:, 0] == 0
            cold_frac = np.add.reduceat(
                ist0.astype(np.float64), self.starts
            ) / np.maximum(self.sizes, 1)
            self.b3 = self.clean & (cold_frac >= 0.45)
        else:
            self.b3 = self.clean
        c_cat = np.load(FRESH_ROOT / "val/c_cat.npy").astype(np.int32)
        h_cat = np.load(FRESH_ROOT / "val/h_cat.npy").astype(np.int32)
        h_sizes = np.load(FRESH_ROOT / "val/H.npy").astype(np.int64)
        h_starts = np.r_[0, np.cumsum(h_sizes[:-1])]
        mcat = np.zeros(len(self.sizes), dtype=bool)
        old_hc = np.zeros(len(self.sizes), dtype=bool)
        for fid in range(len(self.sizes)):
            c_sl = c_cat[self.starts[fid] : self.starts[fid] + self.sizes[fid]]
            mcat[fid] = len(np.unique(c_sl)) > 15
            pos_m = (
                self.targets[self.starts[fid] : self.starts[fid] + self.sizes[fid]]
                > 0.5
            )
            if pos_m.any() and h_sizes[fid] > 5:
                pos_cats = set(c_sl[pos_m].tolist())
                hc = h_cat[h_starts[fid] : h_starts[fid] + h_sizes[fid]]
                top5, older = set(hc[:5].tolist()), set(hc[5:].tolist())
                if any((cat not in top5) and (cat in older) for cat in pos_cats):
                    old_hc[fid] = True
        self.mcat15 = self.clean & mcat
        self.old_hc = self.clean & old_hc

    def evaluate_fr(self, scores_fr: np.ndarray) -> dict[str, float]:
        nd = ndcg_per_feed_np(scores_fr.astype(np.float64), self.targets, self.feed_idx)
        return {
            "clean": float(nd[self.clean].mean()),
            "d1": float(nd[self.d1].mean()) if self.d1.any() else 0.0,
            "d2": float(nd[self.d2].mean()) if self.d2.any() else 0.0,
            "b3": float(nd[self.b3].mean()) if self.b3.any() else 0.0,
            "mcat15": float(nd[self.mcat15].mean()) if self.mcat15.any() else 0.0,
            "old_hc": float(nd[self.old_hc].mean()) if self.old_hc.any() else 0.0,
            "r_c46a": 0.0,
            "r2_7": 0.0,
            "law_k_e4": 0.0,
            "add06_e4": 0.0,
            "add06_se": 0.0,
        }
