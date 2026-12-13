"""Zero-copy memmap split loader for 4x RTX 5090 ($DATA_ROOT) with optional f5w, cf18, ab23, pop6."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as fn

from fast_batch_loader import FastMmapBuffers, gather_batch_fast, prepare_fast_mmap_buffers

LOGGER = logging.getLogger(__name__)

DATA_ROOT = Path(os.environ.get('DATA_ROOT', str(Path(os.environ.get('WORKSPACE_ROOT', '.')) / 'data')))
FRESH_ROOT = DATA_ROOT / 'fresh_1113/data'
EMB_ROOT = DATA_ROOT / 'emb'
F5W_ROOT = DATA_ROOT / 'f5w'
CF18_ROOT = DATA_ROOT / 'cf18'
POP_ROOT = DATA_ROOT / 'pop'
AB23_ROOT = DATA_ROOT / 'ab23'
PRANDOM_PATH = DATA_ROOT / 'train_prandom_fixed.npy'


def build_feed_tfeat_np(timestamps: np.ndarray) -> np.ndarray:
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


def _pack_chunk_budgets(
    chunk: np.ndarray,
    sizes: np.ndarray,
    hist_sizes: np.ndarray,
    hmax: int,
    max_candidates: int,
    max_feeds: int,
    token_budget: int,
    m2_budget: int,
) -> list[np.ndarray]:
    m_vals = sizes[chunk]
    h_vals = np.minimum(hist_sizes[chunk], hmax)
    order = np.argsort(m_vals * 1000 + h_vals, kind='stable')
    chunk = chunk[order]
    m_s = m_vals[order]
    h_s = h_vals[order]

    out: list[np.ndarray] = []
    pos = 0
    n_c = len(chunk)
    while pos < n_c:
        end_lim = min(pos + max_feeds, n_c)
        cur_m = int(m_s[pos])
        cur_h = int(h_s[pos])
        blen = 1
        while pos + blen < end_lim:
            nm = int(m_s[pos + blen])
            nh = int(h_s[pos + blen])
            cm = nm if nm > cur_m else cur_m
            ch = nh if nh > cur_h else cur_h
            nl = blen + 1
            if nl * cm > max_candidates:
                break
            if token_budget > 0 and nl * (cm + ch) > token_budget:
                break
            if m2_budget > 0 and nl * cm * cm > m2_budget:
                break
            cur_m, cur_h, blen = cm, ch, nl
        out.append(chunk[pos : pos + blen])
        pos += blen
    return out


def plan_batches_budget(
    sizes: np.ndarray,
    hist_sizes: np.ndarray,
    feed_ids: np.ndarray,
    max_candidates: int,
    max_feeds: int,
    token_budget: int,
    m2_budget: int,
    hmax: int,
    shuffle: bool,
    rng: np.random.Generator,
    chunk_size: int = 65_536,
) -> list[np.ndarray]:
    ids = np.array(feed_ids, dtype=np.int64, copy=True)
    if shuffle:
        ids = rng.permutation(ids)
    batches: list[np.ndarray] = []
    for beg in range(0, len(ids), chunk_size):
        batches.extend(
            _pack_chunk_budgets(
                ids[beg : beg + chunk_size],
                sizes,
                hist_sizes,
                hmax,
                max_candidates,
                max_feeds,
                token_budget,
                m2_budget,
            )
        )
    if shuffle:
        perm = rng.permutation(len(batches))
        batches = [batches[i] for i in perm]
    return batches


def build_epoch_plan_budget(
    sizes: np.ndarray,
    hist_sizes: np.ndarray,
    feed_ids: np.ndarray,
    epochs: float,
    max_candidates: int,
    max_feeds: int,
    token_budget: int,
    m2_budget: int,
    hmax: int,
    seed: int,
) -> tuple[list[np.ndarray], int]:
    full_ep = int(np.ceil(epochs))
    all_b: list[np.ndarray] = []
    steps_per_ep = 0
    for ep in range(full_ep):
        rng = np.random.default_rng(seed + 1009 * ep)
        ep_b = plan_batches_budget(
            sizes, hist_sizes, feed_ids, max_candidates, max_feeds, token_budget, m2_budget, hmax, True, rng
        )
        if ep == 0:
            steps_per_ep = len(ep_b)
        all_b.extend(ep_b)
    target_steps = max(1, round(epochs * steps_per_ep))
    return all_b[:target_steps], steps_per_ep


def load_emb_table_int8(split_name: str, emb_gpu: bool, device: torch.device) -> tuple[torch.Tensor, int | None]:
    emb_dir = EMB_ROOT / split_name / 'item_embeddings'
    meta = json.loads((emb_dir / 'data.meta').read_text())
    mm = np.memmap(emb_dir / 'data.memmap', dtype=np.int8, mode='r', shape=tuple(meta['shape']))
    if not emb_gpu:
        return torch.from_numpy(mm), None
    n_emb, dim = int(mm.shape[0]), int(mm.shape[1])
    tbl = torch.empty((n_emb + 1, dim), dtype=torch.int8, device=device)
    step = 4_000_000
    for beg in range(0, n_emb, step):
        end = min(n_emb, beg + step)
        tbl[beg:end].copy_(torch.from_numpy(np.ascontiguousarray(mm[beg:end])), non_blocking=False)
    tbl[n_emb].zero_()
    return tbl, n_emb


class NightSplit:
    """Zero-copy memmap split loader on 4x5090 ($DATA_ROOT). Supports f5w_4d + CF18 + optional ab23/pop6."""

    def __init__(
        self,
        split_name: str,
        device: torch.device,
        hmax: int = 255,
        emb_gpu: bool = True,
        use_f5w: bool = True,
        use_cf18: bool = True,
        use_ab23: bool = False,
        use_pop6: bool = False,
        pad_mult: int = 16,
        use_cpp_loader: bool = True,
    ) -> None:
        self.name = split_name
        self.device = device
        self.hmax = hmax
        self.pad_mult = pad_mult
        self.use_cpp_loader = use_cpp_loader
        is_train = split_name == 'train'
        base = FRESH_ROOT / split_name

        def load_fr(fn_name: str) -> np.ndarray:
            return np.load(base / f'{fn_name}.npy', mmap_mode='r' if is_train else None)

        self.sizes = np.array(load_fr('M'), dtype=np.int64)
        self.hist_sizes = np.array(load_fr('H'), dtype=np.int64)
        self.n_feeds = len(self.sizes)
        self.n_rows = int(self.sizes.sum())
        self.cand_off = np.r_[0, np.cumsum(self.sizes)]
        self.hist_off = np.r_[0, np.cumsum(self.hist_sizes)]
        self.timestamps = np.array(load_fr('ts'), dtype=np.int64)
        self.user_ids = np.array(load_fr('user_id'), dtype=np.int64)
        self.tfeat = build_feed_tfeat_np(self.timestamps)

        self.cand_f = [load_fr(f'c_f{i}') for i in range(1, 6)]
        self.cand_emb = load_fr('c_emb')
        self.cand_cat = load_fr('c_cat')
        self.targets = load_fr('c_target') if (base / 'c_target.npy').exists() else None
        self.positions = load_fr('c_pos') if (base / 'c_pos.npy').exists() else None
        self.hist_emb = load_fr('h_emb')
        self.hist_cat = load_fr('h_cat')
        self.hist_et = load_fr('h_etype')
        self.hist_es = load_fr('h_esrc')
        self.hist_item = load_fr('h_item_id')
        self.user_emb = load_fr('user_emb')

        self.emb_table, self.emb_pad_idx = load_emb_table_int8(split_name, emb_gpu, device)

        f5w: np.ndarray | None = None
        ab_train: np.ndarray | None = None
        ab_a: np.ndarray | None = None
        ab_b: np.ndarray | None = None
        sasha_cf: np.ndarray | None = None
        sasha_pop_train: np.ndarray | None = None
        sasha_pop_a: np.ndarray | None = None
        sasha_pop_b: np.ndarray | None = None
        prandom: np.ndarray | None = None

        if is_train:
            if use_f5w:
                f5w = np.load(F5W_ROOT / 'train_f5wt.npy', mmap_mode='r')
            if use_cf18:
                sasha_cf = np.load(CF18_ROOT / 'train_cf.npy', mmap_mode='r')
            if use_ab23:
                ab_train = np.load(AB23_ROOT / 'train_ab23_fr.npy', mmap_mode='r')
            if use_pop6:
                sasha_pop_train = np.load(POP_ROOT / 'train_cnt.npy', mmap_mode='r')
            prandom = np.nan_to_num(np.load(PRANDOM_PATH), nan=0.0).clip(0.0, 1.0).astype(np.float32)
        else:
            if use_f5w:
                f5_path = F5W_ROOT / ('val_f5w_hmatch.npy' if split_name == 'val' else 'test_f5w_4d.npy')
                f5w = np.ascontiguousarray(np.load(f5_path), dtype=np.float16)
            if use_cf18:
                sasha_cf = np.ascontiguousarray(np.load(CF18_ROOT / f'{split_name}_cf.npy'), dtype=np.float16)
            if use_ab23:
                ab_a = np.ascontiguousarray(np.load(AB23_ROOT / f'{split_name}_ab23_A.npy'), dtype=np.float16)
                ab_b = np.ascontiguousarray(np.load(AB23_ROOT / f'{split_name}_ab23_B.npy'), dtype=np.float16)
            if use_pop6:
                sasha_pop_a = np.ascontiguousarray(np.load(POP_ROOT / f'{split_name}_cntA.npy'), dtype=np.float16)
                sasha_pop_b = np.ascontiguousarray(np.load(POP_ROOT / f'{split_name}_cntB.npy'), dtype=np.float16)

        for lbl, arr in (
            ('f5w', f5w),
            ('ab_train', ab_train),
            ('ab_a', ab_a),
            ('ab_b', ab_b),
            ('sasha_cf', sasha_cf),
            ('pop_train', sasha_pop_train),
            ('pop_a', sasha_pop_a),
            ('pop_b', sasha_pop_b),
        ):
            if arr is not None and len(arr) != self.n_rows:
                raise ValueError(f'{split_name}/{lbl} row mismatch: {len(arr)} vs {self.n_rows}')

        self.has_ab_dual = (ab_a is not None and ab_b is not None) or (
            sasha_pop_a is not None and sasha_pop_b is not None
        )
        self.feed_weights: np.ndarray | None = None
        self.fast_buffers: FastMmapBuffers = prepare_fast_mmap_buffers(
            split_name=split_name,
            cand_off=self.cand_off,
            hist_off=self.hist_off,
            sizes=self.sizes,
            hist_sizes=self.hist_sizes,
            cand_f=self.cand_f,
            cand_emb=self.cand_emb,
            cand_cat=self.cand_cat,
            f5w=f5w,
            hist_emb=self.hist_emb,
            hist_cat=self.hist_cat,
            hist_et=self.hist_et,
            hist_es=self.hist_es,
            hist_item=self.hist_item,
            user_emb=self.user_emb,
            user_ids=self.user_ids,
            tfeat=self.tfeat,
            ab_train=ab_train,
            ab_a=ab_a,
            ab_b=ab_b,
            classic=None,
            ist=None,
            df_arr=None,
            sasha_cf=sasha_cf,
            sasha_pop_train=sasha_pop_train,
            sasha_pop_a=sasha_pop_a,
            sasha_pop_b=sasha_pop_b,
            sasha_x2=None,
            targets=self.targets,
            positions=self.positions,
            prandom=prandom,
        )

    def make_batch(self, feed_ids: np.ndarray, ab_mode: str = 'train', pin_memory: bool = False) -> dict[str, Any]:
        raw = gather_batch_fast(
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
        if self.feed_weights is not None:
            fw = torch.from_numpy(np.ascontiguousarray(self.feed_weights[feed_ids], dtype=np.float32))
            raw['feed_w'] = fw.pin_memory() if pin_memory else fw
        return raw

    def to_device(self, raw: dict[str, Any]) -> dict[str, torch.Tensor]:
        dev = self.device
        out: dict[str, torch.Tensor] = {}
        for k, v in raw.items():
            if torch.is_tensor(v):
                out[k] = v.to(dev, non_blocking=True)

        ce = out['ce']
        he = out['he']
        cm = out['cm']
        hm = out['hm']
        cok = (ce >= 0) & cm
        hok = (he >= 0) & hm

        if self.emb_pad_idx is not None:
            ce_safe = torch.where(cok, ce, self.emb_pad_idx)
            he_safe = torch.where(hok, he, self.emb_pad_idx)
            ec_raw = self.emb_table[ce_safe].float()
            eh_raw = self.emb_table[he_safe].float()
        else:
            ce_cpu = torch.where(cok.cpu(), raw['ce'], 0)
            he_cpu = torch.where(hok.cpu(), raw['he'], 0)
            ec_raw = self.emb_table[ce_cpu].to(dev, non_blocking=True).float()
            eh_raw = self.emb_table[he_cpu].to(dev, non_blocking=True).float()

        out['c_norm_log'] = torch.log1p(ec_raw.norm(dim=-1)) * cok.float()
        out['dot_user'] = (ec_raw * out['ue'][:, None, :]).sum(dim=-1) / 10_000.0
        out['Ec'] = fn.normalize(ec_raw, dim=-1, eps=1e-6) * cok[..., None].float()
        out['Eh'] = fn.normalize(eh_raw, dim=-1, eps=1e-6) * hok[..., None].float()
        return out
