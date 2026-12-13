"""Zero-copy memmap CPU/GPU data loader and HMATCH 10.42% local val evaluator for Zero-V3 Cross on RTX 5090."""

from __future__ import annotations

import json
import logging
import os
import queue
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.nn import functional as fn

from fast_batch_loader import FastMmapBuffers, gather_batch_fast, prepare_fast_mmap_buffers
from zero_v3_model import AB_HAS_HIST_COL, F5W_HAS_NEXT_COL, TAIL_START_POS


LOGGER = logging.getLogger(__name__)
DATA_ROOT = Path(os.environ.get('DATA_ROOT', str(Path(os.environ.get('WORKSPACE_ROOT', '.')) / 'data')))
FRESH_ROOT = DATA_ROOT / 'unpack/fresh_1113/data'
F5WT_TRAIN_PATH = DATA_ROOT / 'unpack/fresh4_1118/data/feat/train_f5wt.npy'
EMB_ROOT = DATA_ROOT / 'emb'
CROSS_ROOT = DATA_ROOT / 'cross'
AUX_ROOT = DATA_ROOT / 'aux_eval'
EVAL_ROOT = AUX_ROOT / 'eval'
PRANDOM_FIXED_PATH = AUX_ROOT / 'train_prandom_fixed_full.npy'
X2_SCALE = 1.0 / 25.0


def z_by_feed_np(scores: np.ndarray, starts: np.ndarray, sizes: np.ndarray, feed_idx: np.ndarray) -> np.ndarray:
    """Zero-mean unit-std per-feed standardization of flat scores."""
    vals = scores.astype(np.float64, copy=False)
    means = np.add.reduceat(vals, starts) / sizes
    diff = vals - means[feed_idx]
    stds = np.sqrt(np.maximum(np.add.reduceat(diff * diff, starts) / np.maximum(sizes - 1, 1), 0.0))
    stds[sizes < 2] = 0.0
    return diff / (stds[feed_idx] + 1e-6)


def ndcg_per_feed_np(scores: np.ndarray, targets: np.ndarray, feed_idx: np.ndarray) -> np.ndarray:
    """Exact Avito per-feed NDCG (all positions, log2(rank+2) discount)."""
    n_feeds = int(feed_idx[-1]) + 1
    order = np.lexsort((targets, -scores, feed_idx))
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
    order = np.argsort(m_vals * 1000 + h_vals, kind='stable')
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
            if nxt_len * cand_m > max_candidates or nxt_len * (cand_m + cand_h) > token_budget:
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
                _pack_chunk_token_budget(chunk, sizes, hist_sizes, hmax, max_candidates, max_feeds, token_budget)
            )
            continue
        if bucket_2d and hist_sizes is not None:
            m_vals = sizes[chunk]
            h_vals = np.minimum(hist_sizes[chunk], hmax)
            chunk = chunk[np.lexsort((m_vals, h_vals, m_vals // 16))]
        else:
            chunk = chunk[np.argsort(sizes[chunk], kind='stable')]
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


def _load_emb_table(split_name: str, emb_gpu: bool, device: torch.device) -> tuple[torch.Tensor, int | None]:
    """Load int8 embedding memmap; when emb_gpu=True copy in 4M-row chunks to VRAM (0 large RAM spike)."""
    meta = json.loads((EMB_ROOT / split_name / 'data.meta').read_text())
    emb_mm = np.memmap(EMB_ROOT / split_name / 'data.memmap', dtype=np.int8, mode='r', shape=tuple(meta['shape']))
    if not emb_gpu:
        return torch.from_numpy(emb_mm), None
    n_emb, emb_dim = int(emb_mm.shape[0]), int(emb_mm.shape[1])
    table = torch.empty((n_emb + 1, emb_dim), dtype=torch.int8, device=device)
    step = 4_000_000
    for beg in range(0, n_emb, step):
        end = min(n_emb, beg + step)
        table[beg:end].copy_(torch.from_numpy(np.ascontiguousarray(emb_mm[beg:end])), non_blocking=False)
    table[n_emb].zero_()
    return table, n_emb


def read_train_x2_tmax_i8() -> int:
    """Read max int8 value of train X2 col 0 for clipping val/test X2 col 0."""
    x2_mm = np.load(CROSS_ROOT / 'x2/train_x2_all_i8.npy', mmap_mode='r')
    return int(x2_mm[::9973, 0].max())


class HybridZeroSplit:
    """Zero-copy memmap split reader for Zero-V3 + Sasha CF18 / POP6 / X2(37) on 57 GiB RAM RTX 5090."""

    def __init__(
        self,
        split_name: str,
        device: torch.device,
        hmax: int = 256,
        emb_gpu: bool = False,
        use_ab: bool = True,
        use_f5: bool = True,
        use_classic: bool = False,
        classic_k3: bool = False,
        use_ist: bool = False,
        use_df: bool = False,
        use_sasha_cf: bool = False,
        use_sasha_pop: bool = False,
        use_sasha_x2: bool = False,
        x2_tmax_i8: int | None = None,
        f5_mode: str = 'hmatch',
        fast_ram: bool = False,
        pad_mult: int = 1,
        use_cpp_loader: bool = False,
    ) -> None:
        self.name = split_name
        self.device = device
        self.hmax = hmax
        self.use_ab = use_ab
        self.use_f5 = use_f5
        self.use_classic = use_classic
        self.use_ist = use_ist
        self.use_df = use_df
        self.use_sasha_cf = use_sasha_cf
        self.use_sasha_pop = use_sasha_pop
        self.use_sasha_x2 = use_sasha_x2
        self.x2_tmax_i8 = x2_tmax_i8
        self.f5_mode = f5_mode
        self.pad_mult = pad_mult
        self.use_cpp_loader = use_cpp_loader
        self.fast_buffers: FastMmapBuffers | None = None
        is_train = split_name == 'train'
        base_dir = FRESH_ROOT / split_name

        def load_fr(fname: str) -> np.ndarray:
            return np.load(base_dir / f'{fname}.npy', mmap_mode='r' if is_train else None)

        self.sizes = np.array(load_fr('M'), dtype=np.int64)
        self.hist_sizes = np.array(load_fr('H'), dtype=np.int64)
        self.n_feeds = len(self.sizes)
        self.n_rows = int(self.sizes.sum())
        self.cand_off = np.r_[0, np.cumsum(self.sizes)]
        self.hist_off = np.r_[0, np.cumsum(self.hist_sizes)]
        self.timestamps = np.array(load_fr('ts'), dtype=np.int64)
        self.user_ids = np.array(load_fr('user_id'), dtype=np.int64)
        self.tfeat = build_feed_tfeat_np(self.timestamps)

        self.cand_f = [load_fr(f'c_f{idx}') for idx in range(1, 6)]
        self.cand_emb = load_fr('c_emb')
        self.cand_cat = load_fr('c_cat')
        self.targets = load_fr('c_target') if (base_dir / 'c_target.npy').exists() else None
        self.positions = load_fr('c_pos') if (base_dir / 'c_pos.npy').exists() else None
        self.hist_emb = load_fr('h_emb')
        self.hist_cat = load_fr('h_cat')
        self.hist_et = load_fr('h_etype')
        self.hist_es = load_fr('h_esrc')
        self.hist_item = load_fr('h_item_id')
        self.user_emb = load_fr('user_emb')

        self.emb_table, self.emb_pad_idx = _load_emb_table(split_name, emb_gpu, device)

        self.ab_train: np.ndarray | None = None
        self.ab_a: np.ndarray | None = None
        self.ab_b: np.ndarray | None = None
        self.classic: np.ndarray | None = None
        self.ist: np.ndarray | None = None
        self.df_arr: np.ndarray | None = None
        self.sasha_cf: np.ndarray | None = None
        self.sasha_pop_train: np.ndarray | None = None
        self.sasha_pop_a: np.ndarray | None = None
        self.sasha_pop_b: np.ndarray | None = None
        self.sasha_x2: np.ndarray | None = None
        self.prandom: np.ndarray | None = None
        self.f5w: np.ndarray | None = None
        self.f5w_hmatch: np.ndarray | None = None
        self.f5w_4d: np.ndarray | None = None
        self.f5w_old: np.ndarray | None = None

        if is_train:
            self._load_train_aux()
        else:
            self._load_eval_aux()
        if fast_ram:
            self.enable_fast_ram(pad_mult=pad_mult, use_cpp_loader=use_cpp_loader)

    def _check_len(self, arr: np.ndarray, label: str) -> None:
        if len(arr) != self.n_rows:
            raise ValueError(f'{label} row mismatch: {len(arr)} vs expected {self.n_rows}')

    def _load_train_aux(self) -> None:
        """Load train auxiliary arrays strictly as read-only memmap (already in fresh_1113 order)."""
        if self.use_ab:
            self.ab_train = np.load(CROSS_ROOT / 'ab23/train_ab23_fr.npy', mmap_mode='r')
            self._check_len(self.ab_train, 'train_ab23_fr')
        if self.use_f5:
            self.f5w = np.load(F5WT_TRAIN_PATH, mmap_mode='r')
            self._check_len(self.f5w, 'train_f5wt')
        if self.use_sasha_cf:
            self.sasha_cf = np.load(CROSS_ROOT / 'cf18/train_cf.npy', mmap_mode='r')
            self._check_len(self.sasha_cf, 'train_cf')
        if self.use_sasha_pop:
            self.sasha_pop_train = np.load(CROSS_ROOT / 'pop/train_cnt.npy', mmap_mode='r')
            self._check_len(self.sasha_pop_train, 'train_cnt')
        if self.use_sasha_x2:
            self.sasha_x2 = np.load(CROSS_ROOT / 'x2/train_x2_all_i8.npy', mmap_mode='r')
            self._check_len(self.sasha_x2, 'train_x2_all_i8')
        self.prandom = np.nan_to_num(np.load(PRANDOM_FIXED_PATH), nan=0.0).clip(0.0, 1.0).astype(np.float32)

    def _load_eval_aux(self) -> None:
        """Load val/test auxiliary arrays in fresh_1113 order."""
        if self.use_ab:
            self.ab_a = np.ascontiguousarray(np.load(CROSS_ROOT / f'ab23/{self.name}_ab23_A.npy'), dtype=np.float16)
            self.ab_b = np.ascontiguousarray(np.load(CROSS_ROOT / f'ab23/{self.name}_ab23_B.npy'), dtype=np.float16)
            self._check_len(self.ab_a, f'{self.name}_ab23_A')
            self._check_len(self.ab_b, f'{self.name}_ab23_B')
        if self.use_f5:
            if self.name == 'val':
                self.f5w_hmatch = np.ascontiguousarray(
                    np.load(AUX_ROOT / 'f5w/val_f5w_hmatch_fr.npy'), dtype=np.float16
                )
                self.f5w_4d = np.ascontiguousarray(np.load(AUX_ROOT / 'f5w/val_f5w_4d_fr.npy'), dtype=np.float16)
                self.f5w_old = np.ascontiguousarray(np.load(AUX_ROOT / 'f5w/val_f5w_old_fr.npy'), dtype=np.float16)
                self.switch_f5_mode(self.f5_mode)
            else:
                self.f5w_4d = np.ascontiguousarray(np.load(AUX_ROOT / 'f5w/test_f5w_4d_fr.npy'), dtype=np.float16)
                self.f5w = self.f5w_4d
            assert self.f5w is not None
            self._check_len(self.f5w, f'{self.name}_f5w')
        if self.use_sasha_cf:
            self.sasha_cf = np.ascontiguousarray(np.load(CROSS_ROOT / f'cf18/{self.name}_cf.npy'), dtype=np.float16)
            self._check_len(self.sasha_cf, f'{self.name}_cf')
        if self.use_sasha_pop:
            self.sasha_pop_a = np.ascontiguousarray(np.load(CROSS_ROOT / f'pop/{self.name}_cntA.npy'), dtype=np.float16)
            self.sasha_pop_b = np.ascontiguousarray(np.load(CROSS_ROOT / f'pop/{self.name}_cntB.npy'), dtype=np.float16)
            self._check_len(self.sasha_pop_a, f'{self.name}_cntA')
            self._check_len(self.sasha_pop_b, f'{self.name}_cntB')
        if self.use_sasha_x2:
            x2_a = np.array(np.load(CROSS_ROOT / f'x2/{self.name}_x2_i8.npy'), dtype=np.int8)
            if self.x2_tmax_i8 is not None:
                x2_a[:, 0] = np.minimum(x2_a[:, 0], np.int8(self.x2_tmax_i8))
            self.sasha_x2 = np.ascontiguousarray(x2_a, dtype=np.int8)
            self._check_len(self.sasha_x2, f'{self.name}_x2_i8')

    def enable_fast_ram(self, pad_mult: int = 16, use_cpp_loader: bool = True) -> None:
        """Wrap split arrays into zero-copy memmap tensors for C++/OpenMP gather (0 RAM duplication)."""
        self.pad_mult = pad_mult
        self.use_cpp_loader = use_cpp_loader
        if self.fast_buffers is not None:
            return
        self.fast_buffers = prepare_fast_mmap_buffers(
            split_name=self.name,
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
            ab_train=self.ab_train,
            ab_a=self.ab_a,
            ab_b=self.ab_b,
            classic=self.classic,
            ist=self.ist,
            df_arr=self.df_arr,
            sasha_cf=self.sasha_cf,
            sasha_pop_train=self.sasha_pop_train,
            sasha_pop_a=self.sasha_pop_a,
            sasha_pop_b=self.sasha_pop_b,
            sasha_x2=self.sasha_x2,
            targets=self.targets,
            positions=self.positions,
            prandom=self.prandom,
        )

    def switch_f5_mode(self, mode: str) -> None:
        """Switch val f5w array between hmatch (10.42%), 4d, and old in fr order."""
        if self.name != 'val' or not self.use_f5:
            return
        if mode == 'hmatch' and self.f5w_hmatch is not None:
            self.f5w = self.f5w_hmatch
            self.f5_mode = 'hmatch'
        elif mode == '4d' and self.f5w_4d is not None:
            self.f5w = self.f5w_4d
            self.f5_mode = '4d'
        elif mode == 'old' and self.f5w_old is not None:
            self.f5w = self.f5w_old
            self.f5_mode = 'old'
        else:
            raise ValueError(f'Invalid f5_mode={mode}')
        if self.fast_buffers is not None and self.f5w is not None:
            self.fast_buffers.f5w = torch.from_numpy(np.ascontiguousarray(self.f5w, dtype=np.float16))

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
        extra: dict[str, Any] = {}
        if self.use_f5 and self.f5w is not None:
            f5_pad = np.zeros((bsz, max_c, self.f5w.shape[1]), dtype=np.float16)
            f5_pad[row_cand, col_cand] = self.f5w[src_fr]
            extra['f5_raw'] = torch.from_numpy(f5_pad)

        if self.use_ab:
            ab_src = self.ab_train if self.name == 'train' else (self.ab_a if ab_mode == 'A' else self.ab_b)
            if ab_src is not None:
                ab_pad = np.zeros((bsz, max_c, ab_src.shape[1]), dtype=np.float16)
                ab_pad[row_cand, col_cand] = ab_src[src_fr]
                extra['ab_raw'] = torch.from_numpy(ab_pad)

        if self.use_sasha_cf and self.sasha_cf is not None:
            cf_pad = np.zeros((bsz, max_c, self.sasha_cf.shape[1]), dtype=np.float16)
            cf_pad[row_cand, col_cand] = self.sasha_cf[src_fr]
            extra['sasha_cf_raw'] = torch.from_numpy(cf_pad)

        if self.use_sasha_pop:
            pop_src = (
                self.sasha_pop_train
                if self.name == 'train'
                else (self.sasha_pop_a if ab_mode == 'A' else self.sasha_pop_b)
            )
            if pop_src is not None:
                pop_pad = np.zeros((bsz, max_c, pop_src.shape[1]), dtype=np.float16)
                pop_pad[row_cand, col_cand] = pop_src[src_fr]
                extra['sasha_pop_raw'] = torch.from_numpy(pop_pad)

        if self.use_sasha_x2 and self.sasha_x2 is not None:
            x2_pad = np.zeros((bsz, max_c, self.sasha_x2.shape[1]), dtype=np.int8)
            x2_pad[row_cand, col_cand] = self.sasha_x2[src_fr]
            extra['sasha_x2_i8'] = torch.from_numpy(x2_pad)

        if self.targets is not None:
            y_pad = np.zeros((bsz, max_c), dtype=np.float32)
            y_pad[row_cand, col_cand] = self.targets[src_fr]
            extra['y'] = torch.from_numpy(y_pad)
        if self.positions is not None:
            pos_pad = np.zeros((bsz, max_c), dtype=np.float32)
            pos_pad[row_cand, col_cand] = self.positions[src_fr]
            extra['pos'] = torch.from_numpy(pos_pad)
        if self.prandom is not None:
            extra['prand'] = torch.from_numpy(self.prandom[feed_ids])
        return extra

    def make_batch(self, feed_ids: np.ndarray, ab_mode: str = 'train', pin_memory: bool = False) -> dict[str, Any]:
        """Assemble padded batch tensors in CPU memory (C++/OpenMP memmap or legacy NumPy path)."""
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
                need_src=self.name != 'train',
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
        cand_feat[row_cand, col_cand] = np.stack([arr[src_fr] for arr in self.cand_f], axis=1)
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
            'cf': torch.from_numpy(cand_feat),
            'ce': torch.from_numpy(cand_emb_idx),
            'cat': torch.from_numpy(cand_cat),
            'cm': torch.from_numpy(cand_mask),
            'he': torch.from_numpy(hist_emb_idx),
            'hx': torch.from_numpy(hist_packed),
            'hm': torch.from_numpy(hist_mask),
            'hi': torch.from_numpy(hist_item),
            'ue': torch.from_numpy(np.asarray(self.user_emb[feed_ids], dtype=np.float32)),
            'uid_zero': torch.from_numpy((self.user_ids[feed_ids] == 0).astype(np.float32)),
            'Mb': torch.from_numpy(m_b.astype(np.float32)),
            'Hb': torch.from_numpy(self.hist_sizes[feed_ids].astype(np.float32)),
            'tfeat': torch.from_numpy(self.tfeat[feed_ids]),
            'src': src_fr,
        }
        out.update(self._pack_aux_and_targets(feed_ids, row_cand, col_cand, src_fr, bsz, max_c, ab_mode))
        if pin_memory and torch.cuda.is_available():
            out = {key: (val.pin_memory() if torch.is_tensor(val) else val) for key, val in out.items()}
        return out

    def to_device(self, raw: dict[str, Any]) -> dict[str, Any]:
        """Move batch tensors to GPU, scale int8 X2, and gather L2-normalized 128D embeddings."""
        dev = self.device
        out = {key: (val.to(dev, non_blocking=True) if torch.is_tensor(val) else val) for key, val in raw.items()}
        if 'sasha_x2_i8' in out:
            out['sasha_x2_raw'] = out.pop('sasha_x2_i8').to(torch.float16) * X2_SCALE
        emb_table = self.emb_table
        ce_idx = out['ce']
        he_idx = out['he']

        if self.emb_pad_idx is not None:
            pad_idx = self.emb_pad_idx
            raw_c = emb_table[torch.where(ce_idx >= 0, ce_idx, pad_idx)].float()
            out['c_norm_log'] = torch.log1p(raw_c.norm(dim=-1))
            out['dot_user'] = (raw_c * out['ue'][:, None, :]).sum(dim=-1) / 10_000.0
            out['Ec'] = fn.normalize(raw_c, dim=-1)
            raw_h = emb_table[torch.where(he_idx >= 0, he_idx, pad_idx)].float()
            out['Eh'] = fn.normalize(raw_h, dim=-1)
            return out

        raw_c = emb_table[ce_idx.clamp(min=0).to(emb_table.device)].to(dev, non_blocking=True).float()
        valid_c = (ce_idx >= 0).unsqueeze(-1)
        raw_c = raw_c * valid_c
        out['c_norm_log'] = torch.log1p(raw_c.norm(dim=-1)) * (ce_idx >= 0).float()
        out['dot_user'] = (raw_c * out['ue'][:, None, :]).sum(dim=-1) / 10_000.0
        out['Ec'] = fn.normalize(raw_c, dim=-1) * valid_c

        raw_h = emb_table[he_idx.clamp(min=0).to(emb_table.device)].to(dev, non_blocking=True).float()
        valid_h = (he_idx >= 0).unsqueeze(-1)
        out['Eh'] = fn.normalize(raw_h, dim=-1) * valid_h
        return out


class BatchPrefetcher:
    """Multi-threaded CPU batch prefetcher keeping RTX 5090 fed without VRAM bloat."""

    def __init__(
        self,
        split: HybridZeroSplit,
        batches: list[np.ndarray],
        ab_mode: str = 'train',
        workers: int = 4,
        depth: int = 8,
    ) -> None:
        self.split = split
        self.batches = batches
        self.ab_mode = ab_mode
        self.n_batches = len(batches)
        self.q: queue.Queue[dict[str, Any] | None] = queue.Queue(depth)
        self.lock = threading.Lock()
        self.cursor = 0
        self.threads = [threading.Thread(target=self._worker, daemon=True) for _ in range(workers)]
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


def measure_val_density(val_split: HybridZeroSplit) -> tuple[float, float, float, float, float, float, float, float]:
    """Measure val A feature densities (ab_c0, ab_c13, leak[f5/x2], pop, cf, hist, et1_h64, et1_t64)."""
    ab_nz = float((val_split.ab_a[:, 0] > 0.5).mean()) if val_split.ab_a is not None else 0.0
    ab13_nz = float((val_split.ab_a[:, AB_HAS_HIST_COL] > 0.5).mean()) if val_split.ab_a is not None else 0.0
    if val_split.f5w is not None:
        leak_nz = float((val_split.f5w[:, F5W_HAS_NEXT_COL] > 0.5).mean())
    elif val_split.sasha_x2 is not None:
        leak_nz = float((val_split.sasha_x2[:, -1] != 0).mean())
    else:
        leak_nz = 0.0
    pop_nz = float((val_split.sasha_pop_a[:, 0] > 1e-6).mean()) if val_split.sasha_pop_a is not None else 0.0
    cf_nz = float((val_split.sasha_cf[:, 0] > 1e-6).mean()) if val_split.sasha_cf is not None else 0.0
    h_nz = float(np.minimum(val_split.hist_sizes, val_split.hmax).mean() / float(val_split.hmax))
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
    return ab_nz, ab13_nz, leak_nz, pop_nz, cf_nz, h_nz, head_et1 / max(head_tot, 1), tail_et1 / max(tail_tot, 1)


class LocalValEvaluator:
    """Honest HMATCH 10.42% local evaluator (all+r, clean, early, late, b3, cal_NLL, rM3A, rzp9, M3A+0.06)."""

    def __init__(self) -> None:
        sv = np.load(EVAL_ROOT / 'stack_val.npz')
        self.vf = sv['feed_id'].astype(np.int64)
        self.vi = sv['item_id'].astype(np.int64)
        self.y = sv['y'].astype(np.float64)
        self.gi = sv['gi'].astype(np.int64)
        self.starts = sv['starts'].astype(np.int64)
        self.sizes = sv['sizes'].astype(np.int64)
        self.n_feeds = len(self.starts)
        self.late = sv['late'].astype(bool)
        self.clean = sv['clean'].astype(bool)
        self.rule = sv['rule'].astype(np.float64)
        self.eps = sv['eps'].astype(np.float64)
        kv = self.vf * (1 << 32) + self.vi

        r_pos = np.arange(len(self.y)) - np.repeat(self.starts, self.sizes) + 1
        self.disc = 1.0 / np.log2(1.0 + r_pos)
        self.idcg = np.add.reduceat(self.y[np.lexsort((-self.y, self.gi))] * self.disc, self.starts)

        fr_vf = np.repeat(
            np.load(FRESH_ROOT / 'val/feed_id.npy').astype(np.int64),
            np.load(FRESH_ROOT / 'val/M.npy').astype(np.int64),
        )
        fr_vi = np.load(FRESH_ROOT / 'val/c_item_id.npy').astype(np.int64)
        if np.array_equal(fr_vf, self.vf) and np.array_equal(fr_vi, self.vi):
            self.fr_v_pos: np.ndarray | None = None
        else:
            k = fr_vf * (1 << 32) + fr_vi
            order = np.argsort(k)
            self.fr_v_pos = order[np.searchsorted(k[order], kv)]
            assert np.array_equal(k[self.fr_v_pos], kv)

        def ld_pq(path: Path) -> np.ndarray:
            tbl = pq.read_table(path, columns=['feed_id', 'item_id', 'score'])
            f = tbl['feed_id'].to_numpy().astype(np.int64)
            i = tbl['item_id'].to_numpy().astype(np.int64)
            s = tbl['score'].to_numpy().astype(np.float64)
            if np.array_equal(f, self.vf) and np.array_equal(i, self.vi):
                return s
            k = f * (1 << 32) + i
            order = np.argsort(k)
            pos = order[np.searchsorted(k[order], kv)]
            assert np.array_equal(k[pos], kv)
            return s[pos]

        tr_it = pq.read_table(EVAL_ROOT / 'train_items.parquet')['item_id'].to_numpy().astype(np.int64)
        self.b3 = (np.add.reduceat((~np.isin(self.vi, tr_it)).astype(np.float64), self.starts) / self.sizes) >= 0.45

        k_c46a = self._zfeed(ld_pq(EVAL_ROOT / 'share_c51b/parts/c46a_main_hmatch_val.parquet'))
        self.zp9_z = self._zfeed(ld_pq(EVAL_ROOT / 'share_c51b/parts/zero_p9_v33_hmatch_val.parquet'))
        s_all11 = self._zfeed(ld_pq(EVAL_ROOT / 'handoff_1206/sasha_ALL11_3FAM_val.parquet'))
        s_j2 = self._zfeed(ld_pq(EVAL_ROOT / 'handoff_1206/sasha_JOINT2_s1801_val.parquet'))
        s_a11 = self._zfeed(sv['sA'] + 4.90 * s_all11)
        m1a = self._zfeed(0.28 * k_c46a + 0.30 * self.zp9_z + 0.42 * s_a11)
        self.m3a_z = self._zfeed(0.94 * m1a + 0.06 * s_j2)
        self.nd_m3a = self._ndcg_f(self.m3a_z + self.rule + self.eps)
        self.nll_m3a = self._cal_nll_f(self.m3a_z)[self.clean]
        self.clean_rows = self.clean[self.gi]

    def _fsum(self, x: np.ndarray) -> np.ndarray:
        return np.add.reduceat(x, self.starts)

    def _zfeed(self, s: np.ndarray) -> np.ndarray:
        return z_by_feed_np(s, self.starts, self.sizes, self.gi)

    def _ndcg_f(self, s: np.ndarray) -> np.ndarray:
        dcg = np.add.reduceat(self.y[np.lexsort((self.y, -s, self.gi))] * self.disc, self.starts)
        return np.divide(dcg, self.idcg, out=np.zeros(self.n_feeds), where=self.idcg > 0)

    def _cal_nll_f(self, s: np.ndarray) -> np.ndarray:
        sz = self._zfeed(s)
        ys = np.maximum(self._fsum(self.y), 1.0)
        best_t, best_m = 1.0, 1e9
        for t in np.linspace(0.8, 1.4, 13):
            u = t * sz
            mx = np.maximum.reduceat(u, self.starts)
            lse = np.log(self._fsum(np.exp(u - mx[self.gi]))) + mx
            nll = -(self._fsum(self.y * (u - lse[self.gi]))) / ys
            m = float(nll[self.clean].mean())
            if m < best_m:
                best_m, best_t = m, float(t)
        u = best_t * sz
        mx = np.maximum.reduceat(u, self.starts)
        lse = np.log(self._fsum(np.exp(u - mx[self.gi]))) + mx
        return -(self._fsum(self.y * (u - lse[self.gi]))) / ys

    def evaluate_fr(self, pred_fr: np.ndarray) -> dict[str, float]:
        """Compute HMATCH 10.42% metrics (all+r, clean, early, late, b3, cal_NLL, rM3A, rzp9, M3A+0.06)."""
        aligned = pred_fr[self.fr_v_pos] if self.fr_v_pos is not None else pred_fr
        zv = self._zfeed(aligned.astype(np.float64))
        nr = self._ndcg_f(zv + self.rule + self.eps)
        n0 = self._ndcg_f(zv + self.eps)
        nll = self._cal_nll_f(zv)[self.clean]

        sc06 = 0.94 * self.m3a_z + 0.06 * zv
        d06 = self._ndcg_f(sc06 + self.rule + self.eps) - self.nd_m3a
        dn06 = self._cal_nll_f(sc06)[self.clean] - self.nll_m3a
        return {
            'all_r': float(nr.mean()),
            'clean': float(n0[self.clean].mean()),
            'd1': float(nr[~self.late].mean()),
            'd2': float(nr[self.late].mean()),
            'b3': float(nr[self.b3].mean()),
            'nll': float(nll.mean()),
            'r_m3a': float(np.corrcoef(zv, self.m3a_z)[0, 1]),
            'r_zp9': float(np.corrcoef(zv, self.zp9_z)[0, 1]),
            'add06_e4': float(d06.mean()) * 1e4,
            'add06_se': float(d06.std(ddof=1) / np.sqrt(len(d06))) * 1e4,
            'dnll06_e4': float(dn06.mean()) * 1e4,
        }
