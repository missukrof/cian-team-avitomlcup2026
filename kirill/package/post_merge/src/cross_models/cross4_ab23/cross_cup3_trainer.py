"""H100 fast cross-feature trainer (Joint-V2 & PairEdge-V5) on fresh_1113 + X2(37) + CF18 + pop6 + ab23."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import queue
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FR_DIR = Path('work/fresh_1113/data')
COMP_DIR = Path('work/avito_jupyter_bundle/work/data/competition')
CROSS_DIR = Path('work/tmp/cross_full_0612')

NEG = -1e4
SC = 11.3
AB23_RANK_COLS = (1, 3, 5, 6, 9, 11, 14, 15)
AB_HAS_HIST_COL = 13


def get_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True)
    p.add_argument('--out', default='work/fresh12_1126/agy/cross_full_0612/runs')
    p.add_argument('--arch', default='joint', choices=['joint', 'xdec'])
    p.add_argument('--d', type=int, default=384)
    p.add_argument('--heads', type=int, default=8)
    p.add_argument('--le', type=int, default=2)
    p.add_argument('--ld', type=int, default=4)
    p.add_argument('--ff', type=int, default=4)
    p.add_argument('--drop', type=float, default=0.0)
    p.add_argument('--hcap', type=int, default=255)
    p.add_argument('--loss', default='sm')
    p.add_argument('--bias', type=int, default=0)
    p.add_argument('--cbias', type=int, default=0)
    p.add_argument('--xfeat', type=int, default=1)
    p.add_argument('--imlp', type=int, default=2)
    p.add_argument('--had', type=int, default=0)
    p.add_argument('--lsim', type=int, default=4)
    p.add_argument('--lsf', type=int, default=4)
    p.add_argument('--etsim', type=int, default=1)
    p.add_argument('--plr', type=int, default=8)
    p.add_argument('--plr_sigma', type=float, default=0.3)
    p.add_argument('--pop', type=int, default=6)
    p.add_argument('--pop_drop', type=float, default=0.60)
    p.add_argument('--x2', type=int, default=37)
    p.add_argument('--x2_drop', type=float, default=0.35)
    p.add_argument('--cf', type=int, default=18)
    p.add_argument('--cf_drop', type=float, default=0.25)
    p.add_argument('--ab23', type=int, default=1)
    p.add_argument('--ab_drop', type=float, default=0.60)
    p.add_argument('--ab_sync_pop', type=int, default=1)
    p.add_argument('--ab_extra_drop', type=float, default=0.05)
    p.add_argument('--ab_raw23', type=int, default=0, help='1=use raw 23D ab23 without feed_z/feed_rank (0 drift)')
    p.add_argument('--ab_zero_init', type=int, default=0, help='1=zero-init abin output layer (matches x2in)')
    p.add_argument(
        '--ab_feed_drop', type=float, default=0.0, help='feed-level dropout for pop6+ab23 (simulates cold b3 feeds)'
    )
    p.add_argument('--aux_w', type=float, default=5.0)
    p.add_argument('--aux_kind', default='list')
    p.add_argument('--aux_tau', type=float, default=10.0)
    p.add_argument('--aux_cat', type=float, default=5.0)
    p.add_argument('--aux_ctau', type=float, default=3.0)
    p.add_argument('--ssl_w', type=float, default=0.5)
    p.add_argument('--ssl_rate', type=float, default=0.15)
    p.add_argument('--ssl_temp', type=float, default=0.07)
    p.add_argument('--ssl_every', type=int, default=1)
    p.add_argument('--ssl_vt', type=int, default=8)
    p.add_argument('--ssl_bs', type=int, default=256)
    p.add_argument('--ssl_cap', type=int, default=6000)
    p.add_argument('--epochs', type=float, default=3.0)
    p.add_argument('--bs', type=int, default=256)
    p.add_argument('--tok', type=int, default=96000)
    p.add_argument(
        '--m2_budget', type=int, default=0, help='Quadratic B*M*M budget (0=auto: 4M for xdec cbias4, 8M for joint)'
    )
    p.add_argument('--lr', type=float, default=4.5e-4)
    p.add_argument('--wd', type=float, default=0.05)
    p.add_argument('--warm', type=int, default=1000)
    p.add_argument('--ema', type=float, default=0.9996)
    p.add_argument('--train_feeds', type=int, default=0)
    p.add_argument('--train_lo', type=int, default=0)
    p.add_argument('--eval_every', type=int, default=10000)
    p.add_argument('--seed', type=int, default=2001)
    p.add_argument('--threads', type=int, default=6)
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--no_test', type=int, default=0)
    p.add_argument('--pad_mult', type=int, default=16)
    p.add_argument('--compile', type=int, default=1)
    return p.parse_args()


def load_emb_table_gpu(split: str, device: torch.device) -> tuple[torch.Tensor, int]:
    emb_dir = COMP_DIR / split / 'item_embeddings'
    meta = json.loads((emb_dir / 'data.meta').read_text())
    mm = np.memmap(emb_dir / 'data.memmap', dtype=np.int8, mode='r', shape=tuple(meta['shape']))
    n_emb, dim = int(mm.shape[0]), int(mm.shape[1])
    tbl = torch.empty((n_emb + 1, dim), dtype=torch.int8, device=device)
    step = 4_000_000
    for beg in range(0, n_emb, step):
        end = min(n_emb, beg + step)
        tbl[beg:end].copy_(torch.from_numpy(np.ascontiguousarray(mm[beg:end])), non_blocking=False)
    tbl[n_emb].zero_()
    return tbl, n_emb


@dataclass
class SplitData:
    name: str
    n: int
    nc: int
    nh: int
    c_len: np.ndarray
    h_len: np.ndarray
    c_off: np.ndarray
    h_off: np.ndarray
    ts: np.ndarray
    uemb: np.ndarray
    c_eidx: np.ndarray
    c_cat: np.ndarray
    c_f: np.ndarray
    c_y: np.ndarray | None
    c_pos: np.ndarray | None
    h_eidx: np.ndarray
    h_cat: np.ndarray
    h_et: np.ndarray
    h_es: np.ndarray
    c_x2: np.ndarray | None
    x2_scale: float
    c_pop: np.ndarray | None
    c_pop2: np.ndarray | None
    c_cf: np.ndarray | None
    c_ab: np.ndarray | None
    c_ab2: np.ndarray | None
    row_base: int = 0


def load_split(
    name: str, a: argparse.Namespace, lo: int = 0, n_feeds: int = 0, tmax_i8: int | None = None
) -> SplitData:
    base = FR_DIR / name
    m_all = np.load(base / 'M.npy').astype(np.int32)
    h_all = np.load(base / 'H.npy').astype(np.int32)
    n_tot = len(m_all)
    hi = min(n_tot, lo + n_feeds) if n_feeds > 0 else n_tot
    c_off_full = np.concatenate([[0], np.cumsum(m_all, dtype=np.int64)])
    h_off_full = np.concatenate([[0], np.cumsum(h_all, dtype=np.int64)])
    ca, cb = int(c_off_full[lo]), int(c_off_full[hi])
    ha, hb = int(h_off_full[lo]), int(h_off_full[hi])

    c_len = np.ascontiguousarray(m_all[lo:hi])
    h_len = np.ascontiguousarray(h_all[lo:hi])
    c_off = np.concatenate([[0], np.cumsum(c_len[:-1], dtype=np.int64)])
    h_off = np.concatenate([[0], np.cumsum(h_len[:-1], dtype=np.int64)])
    ts = np.ascontiguousarray(np.load(base / 'ts.npy', mmap_mode='r')[lo:hi])
    uemb = np.ascontiguousarray(np.load(base / 'user_emb.npy', mmap_mode='r')[lo:hi])

    is_train_full = name == 'train' and (hi - lo) > 1_000_000
    if is_train_full:
        c_eidx = np.load(base / 'c_emb.npy', mmap_mode='r')[ca:cb]
        c_cat = np.load(base / 'c_cat.npy', mmap_mode='r')[ca:cb]
        h_eidx = np.load(base / 'h_emb.npy', mmap_mode='r')[ha:hb]
        h_cat = np.load(base / 'h_cat.npy', mmap_mode='r')[ha:hb]
        h_et = np.load(base / 'h_etype.npy', mmap_mode='r')[ha:hb]
        h_es = np.load(base / 'h_esrc.npy', mmap_mode='r')[ha:hb]
        c_y = np.load(base / 'c_target.npy', mmap_mode='r')[ca:cb] if (base / 'c_target.npy').exists() else None
        c_pos = np.load(base / 'c_pos.npy', mmap_mode='r')[ca:cb] if (base / 'c_pos.npy').exists() else None
        c_f = np.empty((cb - ca, 5), dtype=np.float16)
        f_mms = [np.load(base / f'c_f{k}.npy', mmap_mode='r') for k in range(1, 6)]
        step = 10_000_000
        for beg in range(0, cb - ca, step):
            end = min(cb - ca, beg + step)
            for k in range(5):
                c_f[beg:end, k] = f_mms[k][ca + beg : ca + end]
    else:
        c_eidx = np.ascontiguousarray(np.load(base / 'c_emb.npy', mmap_mode='r')[ca:cb])
        c_cat = np.ascontiguousarray(np.load(base / 'c_cat.npy', mmap_mode='r')[ca:cb])
        h_eidx = np.ascontiguousarray(np.load(base / 'h_emb.npy', mmap_mode='r')[ha:hb])
        h_cat = np.ascontiguousarray(np.load(base / 'h_cat.npy', mmap_mode='r')[ha:hb])
        h_et = np.ascontiguousarray(np.load(base / 'h_etype.npy', mmap_mode='r')[ha:hb])
        h_es = np.ascontiguousarray(np.load(base / 'h_esrc.npy', mmap_mode='r')[ha:hb])
        c_y = (
            np.ascontiguousarray(np.load(base / 'c_target.npy', mmap_mode='r')[ca:cb])
            if (base / 'c_target.npy').exists()
            else None
        )
        c_pos = (
            np.ascontiguousarray(np.load(base / 'c_pos.npy', mmap_mode='r')[ca:cb])
            if (base / 'c_pos.npy').exists()
            else None
        )
        c_f = np.stack([np.load(base / f'c_f{k}.npy', mmap_mode='r')[ca:cb] for k in range(1, 6)], axis=1).astype(
            np.float16 if name == 'train' else np.float32
        )

    c_x2 = None
    if a.x2 > 0:
        if name == 'train':
            x2_mm = np.load(CROSS_DIR / 'x2/train_x2_all_i8.npy', mmap_mode='r')[ca:cb]
            c_x2 = x2_mm if is_train_full else np.ascontiguousarray(x2_mm)
        else:
            x2_a = np.array(np.load(CROSS_DIR / f'x2/{name}_x2_i8.npy'), dtype=np.int8)
            if tmax_i8 is not None:
                x2_a[:, 0] = np.minimum(x2_a[:, 0], np.int8(tmax_i8))
            c_x2 = x2_a

    c_pop = c_pop2 = None
    if a.pop > 0:
        if name == 'train':
            p_mm = np.load(CROSS_DIR / 'pop/train_cnt.npy', mmap_mode='r')[ca:cb]
            c_pop = p_mm if is_train_full else np.ascontiguousarray(p_mm)
        else:
            c_pop = np.ascontiguousarray(np.load(CROSS_DIR / f'pop/{name}_cntA.npy'))
            c_pop2 = np.ascontiguousarray(np.load(CROSS_DIR / f'pop/{name}_cntB.npy'))

    c_cf = None
    if a.cf > 0:
        if name == 'train':
            cf_mm = np.load(CROSS_DIR / 'cf18/train_cf.npy', mmap_mode='r')[ca:cb]
            c_cf = cf_mm if is_train_full else np.ascontiguousarray(cf_mm)
        else:
            c_cf = np.ascontiguousarray(np.load(CROSS_DIR / f'cf18/{name}_cf.npy')[:, : a.cf])

    c_ab = c_ab2 = None
    if a.ab23 > 0:
        if name == 'train':
            ab_mm = np.load(CROSS_DIR / 'ab23/train_ab23_fr.npy', mmap_mode='r')[ca:cb]
            c_ab = ab_mm if is_train_full else np.ascontiguousarray(ab_mm)
        else:
            c_ab = np.ascontiguousarray(np.load(CROSS_DIR / f'ab23/{name}_ab23_A.npy'))
            c_ab2 = np.ascontiguousarray(np.load(CROSS_DIR / f'ab23/{name}_ab23_B.npy'))

    return SplitData(
        name=name,
        n=hi - lo,
        nc=cb - ca,
        nh=hb - ha,
        c_len=c_len,
        h_len=h_len,
        c_off=c_off,
        h_off=h_off,
        ts=ts,
        uemb=uemb,
        c_eidx=c_eidx,
        c_cat=c_cat,
        c_f=c_f,
        c_y=c_y,
        c_pos=c_pos,
        h_eidx=h_eidx,
        h_cat=h_cat,
        h_et=h_et,
        h_es=h_es,
        c_x2=c_x2,
        x2_scale=1.0 / 25.0,
        c_pop=c_pop,
        c_pop2=c_pop2,
        c_cf=c_cf,
        c_ab=c_ab,
        c_ab2=c_ab2,
        row_base=ca,
    )


def pad_m_up(v: int, m: int) -> int:
    return max(m, ((v + m - 1) // m) * m) if m > 1 else max(1, v)


def pad_h_for_user(v: int, m: int, hcap: int) -> int:
    """Pad H so that (1 + H) is a multiple of m (e.g. 15, 31, ..., 255 -> 1+H = 16, 32, ..., 256) for fast SDPA."""
    if m <= 1:
        return max(1, v)
    v1 = max(2, v + 1)
    p = ((v1 + m - 1) // m) * m
    # Keep H <= 256 (s.pos has 257 entries)
    return min(max(p - 1, v), max(hcap, 256))


def gather_cpu_batch(
    P: SplitData, idx: np.ndarray, hcap: int, pad_mult: int = 16, alt: bool = False, need_cp: bool = False
) -> dict[str, torch.Tensor]:
    B = len(idx)
    cl = P.c_len[idx].astype(np.int64)
    hl = np.minimum(P.h_len[idx].astype(np.int64), hcap)
    M = pad_m_up(int(cl.max()), pad_mult)
    H = pad_h_for_user(max(int(hl.max()), 1), pad_mult, hcap)

    ar_m = np.arange(M, dtype=np.int64)[None, :]
    cm = ar_m < cl[:, None]
    cp_full = np.where(cm, P.c_off[idx][:, None] + ar_m, 0)
    flat_cp = cp_full[cm]

    ar_h = np.arange(H, dtype=np.int64)[None, :]
    hm = ar_h < hl[:, None]
    hp_full = np.where(hm, P.h_off[idx][:, None] + ar_h, 0)
    flat_hp = hp_full[hm]

    c_eidx = np.full((B, M), -1, dtype=np.int32)
    c_eidx[cm] = P.c_eidx[flat_cp]
    c_cat = np.zeros((B, M), dtype=np.uint8)
    c_cat[cm] = P.c_cat[flat_cp]
    cf_dtype = np.float16 if P.c_f.dtype == np.float16 else np.float32
    c_f = np.zeros((B, M, 5), dtype=cf_dtype)
    c_f[cm] = P.c_f[flat_cp]

    h_eidx = np.full((B, H), -1, dtype=np.int32)
    h_eidx[hm] = P.h_eidx[flat_hp]
    h_cat = np.zeros((B, H), dtype=np.uint8)
    h_cat[hm] = P.h_cat[flat_hp]
    h_et = np.zeros((B, H), dtype=np.uint8)
    h_et[hm] = P.h_et[flat_hp]
    h_es = np.zeros((B, H), dtype=np.uint8)
    h_es[hm] = P.h_es[flat_hp]

    out: dict[str, torch.Tensor] = {
        'cm': torch.from_numpy(cm),
        'hm': torch.from_numpy(hm),
        'ce': torch.from_numpy(c_eidx),
        'he': torch.from_numpy(h_eidx),
        'ccat': torch.from_numpy(c_cat),
        'cf': torch.from_numpy(c_f),
        'hcat': torch.from_numpy(h_cat),
        'het': torch.from_numpy(h_et),
        'hes': torch.from_numpy(h_es),
        'ue': torch.from_numpy(np.ascontiguousarray(P.uemb[idx])),
    }
    if need_cp:
        out['cp'] = torch.from_numpy(cp_full)
    if P.c_y is not None:
        y = np.zeros((B, M), dtype=np.float32)
        y[cm] = P.c_y[flat_cp]
        out['y'] = torch.from_numpy(y)
    if P.c_pos is not None:
        pos = np.full((B, M), -1, dtype=np.int16)
        pos[cm] = P.c_pos[flat_cp]
        out['pos'] = torch.from_numpy(pos)
    if P.c_x2 is not None:
        x2 = np.zeros((B, M, P.c_x2.shape[1]), dtype=np.int8)
        x2[cm] = P.c_x2[flat_cp]
        out['x2_i8'] = torch.from_numpy(x2)
    if P.c_pop is not None:
        src = P.c_pop2 if (alt and P.c_pop2 is not None) else P.c_pop
        pop = np.zeros((B, M, src.shape[1]), dtype=np.float16)
        pop[cm] = src[flat_cp]
        out['pop'] = torch.from_numpy(pop)
    if P.c_cf is not None:
        cf = np.zeros((B, M, P.c_cf.shape[1]), dtype=np.float16)
        cf[cm] = P.c_cf[flat_cp]
        out['cf_feat'] = torch.from_numpy(cf)
    if P.c_ab is not None:
        src = P.c_ab2 if (alt and P.c_ab2 is not None) else P.c_ab
        ab = np.zeros((B, M, src.shape[1]), dtype=np.float16)
        ab[cm] = src[flat_cp]
        out['ab23'] = torch.from_numpy(ab)
    return out


def gather_hist_only(P: SplitData, idx: np.ndarray, hcap: int, pad_mult: int = 16) -> dict[str, torch.Tensor]:
    """Lightweight history-only gather for ssl_vt batches (0 candidate arrays copied)."""
    B = len(idx)
    hl = np.minimum(P.h_len[idx].astype(np.int64), hcap)
    H = pad_h_for_user(max(int(hl.max()), 1), pad_mult, hcap)
    ar_h = np.arange(H, dtype=np.int64)[None, :]
    hm = ar_h < hl[:, None]
    hp_full = np.where(hm, P.h_off[idx][:, None] + ar_h, 0)
    flat_hp = hp_full[hm]

    h_eidx = np.full((B, H), -1, dtype=np.int32)
    h_eidx[hm] = P.h_eidx[flat_hp]
    h_cat = np.zeros((B, H), dtype=np.uint8)
    h_cat[hm] = P.h_cat[flat_hp]
    h_et = np.zeros((B, H), dtype=np.uint8)
    h_et[hm] = P.h_et[flat_hp]
    h_es = np.zeros((B, H), dtype=np.uint8)
    h_es[hm] = P.h_es[flat_hp]

    return {
        'hm': torch.from_numpy(hm),
        'he': torch.from_numpy(h_eidx),
        'hcat': torch.from_numpy(h_cat),
        'het': torch.from_numpy(h_et),
        'hes': torch.from_numpy(h_es),
        'ue': torch.from_numpy(np.ascontiguousarray(P.uemb[idx])),
    }


def finalize_batch_gpu(
    cpu_b: dict[str, torch.Tensor],
    emb_tbl: torch.Tensor,
    pad_idx: int,
    device: torch.device,
    x2_scale: float = 1.0 / 25.0,
) -> dict[str, torch.Tensor]:
    b = {k: v.to(device, non_blocking=True) for k, v in cpu_b.items()}
    hm = b['hm']
    he = b.pop('he').long()
    hok = (he >= 0) & hm
    b['hok'] = hok
    b['hx'] = emb_tbl[torch.where(hok, he, pad_idx)].float()
    b['hcat'] = b['hcat'].long()
    b['het'] = b['het'].long()
    b['hes'] = b['hes'].long()
    b['ue'] = b['ue'].float()

    if 'ce' in b:
        cm = b['cm']
        ce = b.pop('ce').long()
        cok = (ce >= 0) & cm
        b['cok'] = cok
        b['cx'] = emb_tbl[torch.where(cok, ce, pad_idx)].float()
        b['ccat'] = b['ccat'].long()
        b['cf'] = b['cf'].float()
        if 'pos' in b:
            b['pos'] = b['pos'].long()
        if 'x2_i8' in b:
            b['x2'] = b.pop('x2_i8').float() * x2_scale
        if 'pop' in b:
            b['pop'] = b['pop'].float()
        if 'cf_feat' in b:
            b['cf_feat'] = b['cf_feat'].float()
        if 'ab23' in b:
            b['ab23'] = b['ab23'].float()
    return b


def bucket_batches(
    P: SplitData, feeds: np.ndarray, bs: int, shuffle: bool, rng: np.random.Generator, tok_budget: int, m2_budget: int
) -> list[np.ndarray]:
    if shuffle:
        feeds = feeds[rng.permutation(len(feeds))]
    cl, hl = P.c_len, P.h_len
    out = []
    step = bs * 64 if shuffle else len(feeds)
    for i in range(0, len(feeds), step):
        ch = feeds[i : i + step]
        key = cl[ch].astype(np.int64) * 1000 + np.minimum(hl[ch], 256)
        ch = ch[np.argsort(key)]
        j = 0
        while j < len(ch):
            k = min(j + bs, len(ch))
            if tok_budget > 0 or m2_budget > 0:
                while k - j > 4:
                    m = int(cl[ch[j:k]].max())
                    h = int(min(int(hl[ch[j:k]].max()), 256))
                    ok_tok = (tok_budget <= 0) or ((k - j) * (m + h) <= tok_budget)
                    ok_m2 = (m2_budget <= 0) or ((k - j) * m * m <= m2_budget)
                    if ok_tok and ok_m2:
                        break
                    k = j + max(4, int((k - j) * 0.78))
            out.append(ch[j:k])
            j = k
    if shuffle:
        perm = rng.permutation(len(out))
        out = [out[i] for i in perm]
    return out


class MultiWorkerPrefetcher:
    """Multi-threaded CPU gather + pin_memory prefetcher (keeps H100 saturated on 42GB mmap)."""

    def __init__(self, P: SplitData, batches: list[np.ndarray], hcap: int, pad_mult: int, workers: int = 3):
        self.P = P
        self.batches = batches
        self.hcap = hcap
        self.pad_mult = pad_mult
        self.workers = max(1, workers)
        self.q: queue.Queue = queue.Queue(maxsize=6)
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _work(self, idx: np.ndarray) -> dict[str, torch.Tensor]:
        b = gather_cpu_batch(self.P, idx, self.hcap, self.pad_mult, alt=False, need_cp=False)
        for k, v in b.items():
            b[k] = v.pin_memory()
        return b

    def _run(self) -> None:
        try:
            with ThreadPoolExecutor(max_workers=self.workers) as ex:
                in_flight = []
                max_inflight = self.workers * 2
                for idx in self.batches:
                    in_flight.append(ex.submit(self._work, idx))
                    if len(in_flight) >= max_inflight:
                        self.q.put(in_flight.pop(0).result())
                for fut in in_flight:
                    self.q.put(fut.result())
        except Exception as exc:
            self.q.put(exc)
        finally:
            self.q.put(None)

    def __iter__(self):
        while True:
            item = self.q.get()
            if item is None:
                break
            if isinstance(item, Exception):
                raise item
            yield item


# --- Model components (exact cup3_v6x_pe5.py + ab23 tower + shared cbias4 projection) ---


class MHA(nn.Module):
    def __init__(s, d: int, nh: int, drop: float):
        super().__init__()
        s.nh, s.drop = nh, drop
        s.q, s.k, s.v, s.o = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)

    def forward(s, x: torch.Tensor, mem: torch.Tensor, am: torch.Tensor) -> torch.Tensor:
        B, Lq, D = x.shape
        Lm, nh = mem.shape[1], s.nh
        q = s.q(x).view(B, Lq, nh, D // nh).transpose(1, 2)
        k = s.k(mem).view(B, Lm, nh, D // nh).transpose(1, 2)
        v = s.v(mem).view(B, Lm, nh, D // nh).transpose(1, 2)
        attn_mask = am if am.dtype == torch.bool else am.to(q.dtype)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=s.drop if s.training else 0.0)
        return s.o(y.transpose(1, 2).reshape(B, Lq, D))


class Block(nn.Module):
    def __init__(s, d: int, nh: int, ff: int, drop: float, cross: bool, selfa: bool):
        super().__init__()
        s.ca = MHA(d, nh, drop) if cross else None
        s.sa = MHA(d, nh, drop) if selfa else None
        s.n1 = nn.LayerNorm(d) if cross else None
        s.n2 = nn.LayerNorm(d) if selfa else None
        s.n3 = nn.LayerNorm(d)
        s.ff = nn.Sequential(nn.Linear(d, ff * d), nn.GELU(), nn.Dropout(drop), nn.Linear(ff * d, d))
        s.dp = nn.Dropout(drop)

    def forward(
        s, x: torch.Tensor, am_self: torch.Tensor, mem: torch.Tensor | None = None, am_cross: torch.Tensor | None = None
    ) -> torch.Tensor:
        if s.ca is not None:
            x = x + s.dp(s.ca(s.n1(x), mem, am_cross))
        if s.sa is not None:
            h = s.n2(x)
            x = x + s.dp(s.sa(h, h, am_self))
        return x + s.dp(s.ff(s.n3(x)))


class PLR(nn.Module):
    def __init__(s, n: int, d: int, k: int = 8, dout: int = 8, sigma: float = 0.3):
        super().__init__()
        s.c = nn.Parameter(torch.randn(n, k) * sigma)
        s.w = nn.Parameter(torch.randn(n, 2 * k, dout) * (2 * k) ** -0.5)
        s.b = nn.Parameter(torch.zeros(n, dout))
        s.out = nn.Sequential(nn.Linear(n * (dout + 1), d), nn.GELU(), nn.Linear(d, d))

    def forward(s, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        v = (2 * math.pi) * x[..., None] * s.c
        p = torch.cat([torch.sin(v), torch.cos(v)], -1)
        e = torch.relu(torch.einsum('...nk,nkd->...nd', p, s.w) + s.b)
        return s.out(torch.cat([e.to(x.dtype), x[..., None]], -1).flatten(-2))


def build_ab39(ab_raw: torch.Tensor, cm: torch.Tensor) -> torch.Tensor:
    """Build 39D ab23 block with 1 batched argsort for all 8 rank columns (0 Python loop overhead)."""
    ab_f = ab_raw.float()
    mf = cm.float()
    cnt = mf.sum(dim=1, keepdim=True).clamp_min(1.0)
    has_ab = (ab_f[..., 0] > 0.5) | (ab_f[..., AB_HAS_HIST_COL] > 0.5)
    feed_has = (has_ab & cm).any(dim=1).float()[:, None, None]

    sub = ab_f[..., AB23_RANK_COLS]  # (B, M, 8)
    mu = (sub * mf[..., None]).sum(dim=1, keepdim=True) / cnt[..., None]
    var = (((sub - mu) ** 2) * mf[..., None]).sum(dim=1, keepdim=True) / cnt[..., None]
    z8 = ((sub - mu) / (var + 1e-4).sqrt()).clamp(-6.0, 6.0) * mf[..., None]

    # Single batched argsort along M for all 8 columns simultaneously
    sub_m = sub.masked_fill(~cm[..., None], -1e9)
    order = sub_m.argsort(dim=1, descending=True)  # (B, M, 8)
    ranks = torch.empty_like(order, dtype=torch.float32)
    ar = torch.arange(sub.shape[1], device=sub.device, dtype=torch.float32)[None, :, None].expand_as(order)
    ranks.scatter_(1, order, ar)
    pct8 = (1.0 - 2.0 * (ranks / (cnt[..., None] - 1.0).clamp_min(1.0))) * mf[..., None]

    blk = torch.cat([ab_f, z8 * feed_has, pct8 * feed_has], dim=-1) * mf[..., None]
    return torch.nan_to_num(blk, nan=0.0, posinf=0.0, neginf=0.0)


def cand_feats(
    b: dict[str, torch.Tensor], S: torch.Tensor, ok: torch.Tensor, xfeat: int, etsim: int = 0, Sl=None, ex=None
) -> torch.Tensor:
    cm = b['cm']
    f = b['cf']
    cnt = cm.sum(1, keepdim=True).float()
    mu = (f * cm[..., None]).sum(1, keepdim=True) / cnt[..., None]
    sd = (((f - mu) ** 2 * cm[..., None]).sum(1, keepdim=True) / cnt[..., None]).sqrt().clamp(min=0.05)
    out = [f * 2 - 1, (f - mu) / sd]
    for k in (1.0, 2.0, 4.0):
        out += [torch.sin(2 * math.pi * k * f), torch.cos(2 * math.pi * k * f)]
    B, M = cm.shape
    out.append((cnt.log() / 3 - 1).expand(B, M)[..., None])
    out.append((~b['cok']).float()[..., None])
    if xfeat:
        H = S.shape[-1]
        okf = ok[:, None, :]
        hc = okf.sum(-1).float().clamp(min=1)
        Sm = S.masked_fill(~okf, -2.0)
        anyh = okf.any(-1).expand(B, M)
        smax = torch.where(anyh, Sm.max(-1).values, torch.zeros((), device=S.device))
        tk = Sm.topk(min(5, H), dim=-1).values
        tk = torch.where(tk > -1.5, tk, torch.zeros((), device=S.device)).sum(-1) / hc.clamp(max=5)
        smean = (S * okf).sum(-1) / hc
        w = torch.exp(-torch.arange(H, device=S.device).float() / 20.0)[None, None] * okf
        srw = (torch.relu(S) * w).sum(-1) / w.sum(-1).clamp(min=1e-6)
        un = F.normalize(b['ue'], dim=-1)
        su = (F.normalize(b['cx'], dim=-1) * un[:, None]).sum(-1)
        ceq = (b['ccat'][:, :, None] == b['hcat'][:, None, :]) & b['hm'][:, None, :]
        csh = ceq.sum(-1).float() / b['hm'].sum(-1).float().clamp(min=1)[:, None]
        xs = torch.stack([smax, tk, smean, srw, su, csh], -1)
        mu = (xs * cm[..., None]).sum(1, keepdim=True) / cnt[..., None]
        sd = (((xs - mu) ** 2 * cm[..., None]).sum(1, keepdim=True) / cnt[..., None]).sqrt().clamp(min=0.02)
        out += [xs * 3, (xs - mu) / sd]
    if Sl is not None:
        o4 = ok[:, None, :, None]
        hc4 = ok.sum(-1).float().clamp(min=1)[:, None, None]
        mx = Sl.masked_fill(~o4, -2.0).max(2).values
        mx = torch.where(mx > -1.5, mx, torch.zeros((), device=Sl.device, dtype=mx.dtype))
        w = torch.exp(-torch.arange(Sl.shape[2], device=Sl.device).float() / 20.0)[None, None, :, None] * o4
        xs = torch.cat(
            [mx, Sl.sum(2) / hc4, (torch.relu(Sl) * w).sum(2) / w.sum(2).clamp(min=1e-6)]
            + ([ex] if ex is not None else []),
            -1,
        ).float()
        mu = (xs * cm[..., None]).sum(1, keepdim=True) / cnt[..., None]
        sd = (((xs - mu) ** 2 * cm[..., None]).sum(1, keepdim=True) / cnt[..., None]).clamp(min=4e-4).sqrt()
        out += [xs * 3, (xs - mu) / sd]
    if etsim:
        # Vectorized max-sim per event_type 1..10 via scatter_reduce (0 Python loop)
        et_idx = (b['het'] * ok.long()).clamp(0, 10)[:, None, :].expand(B, M, S.shape[-1])
        buf = torch.full((B, M, 11), -2.0, device=S.device, dtype=S.dtype)
        buf.scatter_reduce_(2, et_idx, S.masked_fill(~ok[:, None, :], -2.0), reduce='amax', include_self=True)
        xs = torch.where(buf[..., 1:] > -1.5, buf[..., 1:], torch.zeros((), device=S.device, dtype=S.dtype))
        mu = (xs * cm[..., None]).sum(1, keepdim=True) / cnt[..., None]
        sd = (((xs - mu) ** 2 * cm[..., None]).sum(1, keepdim=True) / cnt[..., None]).sqrt().clamp(min=0.02)
        out += [xs * 3, (xs - mu) / sd]
    if 'pop' in b:
        xs = b['pop']
        mu = (xs * cm[..., None]).sum(1, keepdim=True) / cnt[..., None]
        sd = (((xs - mu) ** 2 * cm[..., None]).sum(1, keepdim=True) / cnt[..., None]).sqrt().clamp(min=0.1)
        out += [xs / 3 - 1, (xs - mu) / sd]
    return torch.cat(out, -1)


class CrossNet(nn.Module):
    def __init__(s, a: argparse.Namespace):
        super().__init__()
        d, s.a = a.d, a
        if a.imlp == 2:
            s.item = nn.Sequential(
                nn.Linear(128, 4 * d), nn.GELU(), nn.Linear(4 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)
            )
        elif a.imlp == 1:
            s.item = nn.Sequential(nn.Linear(128, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        else:
            s.item = nn.Linear(128, d)
        s.user = nn.Sequential(nn.Linear(128, d), nn.GELU(), nn.Linear(d, d))
        s.hcat, s.ccat = nn.Embedding(54, d), nn.Embedding(54, d)
        s.et, s.es, s.pos = nn.Embedding(11, d), nn.Embedding(32, d), nn.Embedding(257, d)
        s.noemb = nn.Parameter(torch.zeros(2, d))
        nf = (
            5
            + 5
            + 30
            + 2
            + (12 if a.xfeat else 0)
            + 2 * a.pop
            + (20 if a.etsim else 0)
            + 6 * a.lsim * {0: 0, 1: 1, 2: 2, 3: 2, 4: 3}[a.lsf]
        )
        if a.lsim:
            s.sv = nn.Linear(128, 32 * a.lsim, bias=False)
        if a.had:
            s.had = nn.Sequential(nn.Linear(128 * 3, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        s.cf = (
            PLR(nf, d, a.plr, 8, a.plr_sigma) if a.plr else nn.Sequential(nn.Linear(nf, d), nn.GELU(), nn.Linear(d, d))
        )
        s.in_h, s.in_c = nn.LayerNorm(d), nn.LayerNorm(d)
        if a.arch == 'joint':
            s.typ = nn.Parameter(torch.zeros(3, d))
            s.enc = nn.ModuleList([Block(d, a.heads, a.ff, a.drop, False, True) for _ in range(a.le + a.ld)])
            s.dec = nn.ModuleList()
            s.enc_norm = nn.LayerNorm(d)
        else:
            s.enc = nn.ModuleList([Block(d, a.heads, a.ff, a.drop, False, True) for _ in range(a.le)])
            s.dec = nn.ModuleList([Block(d, a.heads, a.ff, a.drop, True, True) for _ in range(a.ld)])
            s.enc_norm = nn.LayerNorm(d)
            if a.bias:
                s.bias_proj = nn.Linear(3 + a.lsim, a.ld * a.heads)
                nn.init.zeros_(s.bias_proj.weight)
                nn.init.zeros_(s.bias_proj.bias)
            if a.cbias == 4:
                p_d = min(a.pop, 6)
                c_d = 1 if a.cf > 0 else 0
                x_d = 4 if a.x2 >= 4 else (1 if a.x2 > 0 else 0)
                ab_d = 3 if a.ab23 > 0 else 0
                ce_dim = 2 + a.lsim + 15 + p_d + c_d + x_d + ab_d
                # Shared 64D projection + per-layer per-head output: saves 5x VRAM & compute!
                s.cb_proj = nn.Sequential(nn.Linear(ce_dim, 64), nn.GELU(), nn.Linear(64, a.ld * a.heads))
                nn.init.zeros_(s.cb_proj[2].weight)
                nn.init.zeros_(s.cb_proj[2].bias)
                loc_d = 5 + p_d + c_d + x_d + ab_d
                s.loc_in = nn.Sequential(nn.Linear(2 * loc_d, d), nn.GELU(), nn.Linear(d, d))
                nn.init.zeros_(s.loc_in[2].weight)
                nn.init.zeros_(s.loc_in[2].bias)
        s.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        if a.aux_w > 0:
            s.head2 = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        if a.aux_cat > 0:
            s.head3 = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        if a.ssl_w > 0:
            s.mask_tok = nn.Parameter(torch.zeros(d))
            s.ssl_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 128))
        if a.x2 > 0:
            s.x2in = (
                PLR(a.x2, d, a.plr, 8, a.plr_sigma)
                if a.plr
                else nn.Sequential(nn.Linear(a.x2, d), nn.GELU(), nn.Linear(d, d))
            )
        if a.cf > 0:
            s.cfin = (
                PLR(a.cf, d, a.plr, 8, a.plr_sigma)
                if a.plr
                else nn.Sequential(nn.Linear(a.cf, d), nn.GELU(), nn.Linear(d, d))
            )
        if a.ab23 > 0:
            ab_in_dim = 23 if a.ab_raw23 else 39
            s.abin = (
                PLR(ab_in_dim, d, a.plr, 8, a.plr_sigma)
                if a.plr
                else nn.Sequential(nn.Linear(ab_in_dim, d), nn.GELU(), nn.Linear(d, d))
            )
        s.aux_out = None
        s.aux3_out = None
        for m in s.modules():
            if isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
        if a.x2 > 0:
            xl = s.x2in.out[2] if a.plr else s.x2in[2]
            nn.init.zeros_(xl.weight)
            nn.init.zeros_(xl.bias)
        if a.ab23 > 0 and a.ab_zero_init:
            al = s.abin.out[2] if a.plr else s.abin[2]
            nn.init.zeros_(al.weight)
            nn.init.zeros_(al.bias)

    def encode(s, mem: torch.Tensor, am_h: torch.Tensor) -> torch.Tensor:
        for blk in s.enc:
            mem = blk(mem, am_h)
        return s.enc_norm(mem)

    def ssl_loss(s, b: dict[str, torch.Tensor], rate: float, temp: float, cap: int = 6000) -> torch.Tensor:
        hm = b['hm']
        B, H = hm.shape
        hn, un = F.normalize(b['hx'], dim=-1), F.normalize(b['ue'], dim=-1)
        m = hm & b['hok'] & (torch.rand(B, H, device=hm.device) < rate)
        pos = torch.arange(H, device=hm.device)
        it = s.item(hn * SC)
        it = torch.where(m[..., None], s.mask_tok.to(it.dtype)[None, None], it)
        h = (
            it
            + s.hcat(b['hcat']) * (~m)[..., None]
            + s.et(b['het'])
            + s.es(b['hes'])
            + s.pos(pos)[None]
            + (~b['hok']).float()[..., None] * s.noemb[0]
        )
        u = s.user(un * SC)
        h = s.in_h(h)
        mem = torch.cat([u[:, None], h], 1)
        mm = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=hm.device), hm], 1)
        am_h = mm[:, None, None, :]
        # For joint arch, run full enc (matches Sasha s1801)
        mem = s.encode(mem, am_h)
        o = mem[:, 1:][m]
        tg = hn[m].float()
        if o.shape[0] < 16:
            return hn.sum() * 0.0
        if o.shape[0] > cap:
            sel = torch.randperm(o.shape[0], device=hm.device)[:cap]
            o, tg = o[sel], tg[sel]
        pr = F.normalize(s.ssl_head(o).float(), dim=-1)
        n = pr.shape[0]
        eye = torch.eye(n, dtype=torch.bool, device=hm.device)
        lg = (pr @ tg.T) / temp
        lg = lg.masked_fill(((tg @ tg.T) > 0.999) & ~eye, NEG)
        return F.cross_entropy(lg, torch.arange(n, device=hm.device))

    def forward(s, b: dict[str, torch.Tensor]) -> torch.Tensor:
        a = s.a
        cm, hm = b['cm'], b['hm']
        B, M = cm.shape
        H = hm.shape[1]
        cn, hn, un = F.normalize(b['cx'], dim=-1), F.normalize(b['hx'], dim=-1), F.normalize(b['ue'], dim=-1)
        ok = hm & b['hok']
        S = cn @ hn.transpose(1, 2)
        pos = torch.arange(H, device=cm.device)
        h = (
            s.item(hn * SC)
            + s.hcat(b['hcat'])
            + s.et(b['het'])
            + s.es(b['hes'])
            + s.pos(pos)[None]
            + (~b['hok']).float()[..., None] * s.noemb[0]
        )
        u = s.user(un * SC)
        K = a.lsim
        Sl = None
        if K:
            zc = F.normalize(s.sv(cn).view(B, M, K, 32), dim=-1)
            zh = F.normalize(s.sv(hn).view(B, H, K, 32), dim=-1)
            Sl = torch.einsum('bmkd,bhkd->bmhk', zc, zh) * ok[:, None, :, None]
        exs = []
        Scc = None
        if K and (a.lsf in (2, 4) or a.cbias == 4):
            Scc = torch.einsum('bmkd,bnkd->bmnk', zc, zc)
        if K and a.lsf in (2, 4):
            Su = (zc * F.normalize(s.sv(un).view(B, 1, K, 32), dim=-1)).sum(-1)
            okc = b['cok'][:, None, :, None] & ~torch.eye(M, dtype=torch.bool, device=cm.device)[None, :, :, None]
            ccmax = Scc.masked_fill(~okc, -2.0).max(2).values
            exs += [
                Su,
                (Scc * okc).sum(2) / okc.sum(2).float().clamp(min=1),
                torch.where(ccmax > -1.5, ccmax, torch.zeros((), device=cm.device, dtype=ccmax.dtype)),
            ]
        if K and a.lsf in (3, 4):
            o4 = ok[:, None, :, None]
            Sm = Sl.masked_fill(~o4, -2.0)
            zero = torch.zeros((), device=cm.device, dtype=Sl.dtype)
            t3 = Sm.topk(min(3, H), dim=2).values
            t3 = torch.where(t3 > -1.5, t3, zero).sum(2) / ok.sum(-1).float().clamp(min=1, max=3)[:, None, None]
            m10 = Sm[:, :, :10].max(2).values
            exs += [
                t3,
                torch.where(m10 > -1.5, m10, zero),
                torch.log1p((torch.sigmoid((Sl.float() - 0.5) * 8.0) * o4).sum(2)),
            ]
        ex = torch.cat([e.float() for e in exs], -1) if exs else None
        c = (
            s.item(cn * SC)
            + s.ccat(b['ccat'])
            + s.cf(cand_feats(b, S, ok, a.xfeat, a.etsim, Sl if a.lsf else None, ex))
            + (~b['cok']).float()[..., None] * s.noemb[1]
        )
        if a.x2 > 0 and 'x2' in b:
            c = c + s.x2in(b['x2'])
        if a.cf > 0 and 'cf_feat' in b:
            c = c + s.cfin(b['cf_feat'])
        if a.ab23 > 0 and 'ab23' in b:
            ab_feat = (b['ab23'].float() * cm[..., None].float()) if a.ab_raw23 else build_ab39(b['ab23'], cm)
            c = c + s.abin(ab_feat)
        cos_cc = None
        if a.cbias == 4 and a.arch == 'xdec':
            cos_cc = cn @ cn.transpose(1, 2)
            same_cc = (b['ccat'][:, :, None] == b['ccat'][:, None, :]) & cm[:, None, :]
            eye_m = torch.eye(M, dtype=torch.bool, device=cm.device)[None]
            ok_nb = cm[:, None, :] & ~eye_m
            w_sim = F.softmax(cos_cc.float().masked_fill(~ok_nb, -1e4) * 6.0, dim=-1) * ok_nb.float()
            w_sim = w_sim / w_sim.sum(-1, keepdim=True).clamp(min=1e-6)
            w_cat = (same_cc & ~eye_m).float()
            w_cat = w_cat / w_cat.sum(-1, keepdim=True).clamp(min=1.0)
            lf_parts = [b['cf'].float()]
            if a.pop > 0 and 'pop' in b:
                lf_parts.append(b['pop'][..., : min(a.pop, 6)].float())
            if a.cf > 0 and 'cf_feat' in b:
                lf_parts.append(b['cf_feat'][..., :1].float())
            if a.x2 > 0 and 'x2' in b:
                x2_f = b['x2'].float()
                lf_parts.append(x2_f[..., [0, 1, 2, -1]] if a.x2 >= 4 else x2_f[..., -1:])
            if a.ab23 > 0 and 'ab23' in b:
                lf_parts.append(b['ab23'][..., [1, 3, 14]].float())
            lf_x = torch.cat(lf_parts, -1)
            d_sim = lf_x - torch.bmm(w_sim, lf_x)
            d_cat = lf_x - torch.bmm(w_cat, lf_x)
            c = c + s.loc_in(torch.cat([d_sim, d_cat], -1).to(c.dtype))
        if a.had:
            wa = ok.float()
            w8 = wa * (pos < 8).float()[None]
            ha = F.normalize((hn * wa[..., None]).sum(1), dim=-1)
            h8 = F.normalize((hn * w8[..., None]).sum(1), dim=-1)
            c = c + s.had(torch.cat([cn * un[:, None], cn * ha[:, None], cn * h8[:, None]], -1) * 128.0)
        h, c = s.in_h(h), s.in_c(c)
        um = torch.ones(B, 1, dtype=torch.bool, device=cm.device)
        if a.arch == 'joint':
            x = torch.cat([u[:, None] + s.typ[0], h + s.typ[1], c + s.typ[2]], 1)
            km = torch.cat([um, hm, cm], 1)
            am = km[:, None, None, :]
            for blk in s.enc:
                x = blk(x, am)
            c = x[:, 1 + H :]
        else:
            mem = torch.cat([u[:, None], h], 1)
            mm = torch.cat([um, hm], 1)
            am_h_bool = mm[:, None, None, :]
            mem = s.encode(mem, am_h_bool)
            am_h = torch.zeros(B, 1, 1, 1 + H, device=cm.device).masked_fill(~mm[:, None, None, :], float('-inf'))
            am_c = torch.zeros(B, 1, 1, M, device=cm.device).masked_fill(~cm[:, None, None, :], float('-inf'))
            bi_all = None
            if a.bias:
                ceq = ((b['ccat'][:, :, None] == b['hcat'][:, None, :]) & hm[:, None, :]).float()
                Sk = S * ok[:, None, :]
                bf = torch.stack([Sk, ceq, Sk * ceq], -1)
                if Sl is not None:
                    bf = torch.cat([bf, Sl], -1)
                bi_all = s.bias_proj(bf).view(B, M, H, a.ld, a.heads).permute(3, 0, 4, 1, 2) * 4.0
            cb_all = None
            cb = a.cbias == 4
            if cb:
                cc_sim = cos_cc if cos_cc is not None else (cn @ cn.transpose(1, 2))
                cf2 = torch.stack([cc_sim, (b['ccat'][:, :, None] == b['ccat'][:, None, :]).float()], -1)
                if Scc is not None:
                    cf2 = torch.cat([cf2, Scc.to(cf2.dtype)], -1)
                f5 = b['cf'].to(cf2.dtype)
                df5 = f5[:, :, None, :] - f5[:, None, :, :]
                sc_eq = (b['ccat'][:, :, None] == b['ccat'][:, None, :]).to(cf2.dtype)[..., None]
                tdf5 = torch.tanh(df5)
                e_parts = [cf2, tdf5, torch.exp(-df5.abs() * 4.0), sc_eq * tdf5]
                if a.pop > 0 and 'pop' in b:
                    p6 = b['pop'][..., : min(a.pop, 6)].to(cf2.dtype)
                    e_parts.append(torch.tanh((p6[:, :, None, :] - p6[:, None, :, :]) * 0.5))
                if a.cf > 0 and 'cf_feat' in b:
                    c1 = b['cf_feat'][..., :1].to(cf2.dtype)
                    e_parts.append(torch.tanh((c1[:, :, None, :] - c1[:, None, :, :]) * 0.5))
                if a.x2 > 0 and 'x2' in b:
                    x4 = b['x2'][..., [0, 1, 2, -1]].to(cf2.dtype)
                    e_parts.append(torch.tanh(x4[:, :, None, :] - x4[:, None, :, :]))
                if a.ab23 > 0 and 'ab23' in b:
                    ab3 = b['ab23'][..., [1, 3, 14]].to(cf2.dtype)
                    e_parts.append(torch.tanh((ab3[:, :, None, :] - ab3[:, None, :, :]) * 0.5))
                cf2 = torch.cat(e_parts, -1)
                cb_all = s.cb_proj(cf2).view(B, M, M, a.ld, a.heads).permute(3, 0, 4, 1, 2) * 4.0
            for i, blk in enumerate(s.dec):
                amc = am_c + cb_all[i] if cb_all is not None else am_c
                amx = am_h + F.pad(bi_all[i], (1, 0)) if bi_all is not None else am_h
                c = blk(c, amc, mem, amx)
        sc = s.head(c).squeeze(-1)
        s.aux_out = s.head2(c).squeeze(-1) if (a.aux_w > 0 and s.training and 'pos' in b) else None
        s.aux3_out = s.head3(c).squeeze(-1) if (a.aux_cat > 0 and s.training and 'pos' in b) else None
        return sc


def loss_sm(score: torch.Tensor, y: torch.Tensor, cm: torch.Tensor) -> torch.Tensor:
    sc = score.float().masked_fill(~cm, NEG)
    neg = torch.logsumexp(sc.masked_fill(y > 0, NEG), dim=1, keepdim=True)
    l = (torch.logaddexp(sc, neg) - sc) * y
    return (l.sum(1) / y.sum(1).clamp(min=1)).mean()


def aux_list_loss(s: torch.Tensor, pos: torch.Tensor, cm: torch.Tensor, tau: float) -> torch.Tensor:
    s = s.float()
    ok = cm & (pos >= 0)
    has = (ok.sum(1) > 1).float()
    t = F.softmax((-pos.float() / tau).masked_fill(~ok, NEG), 1)
    ls = F.log_softmax(s.masked_fill(~ok, NEG), 1)
    per_f = -(t * ls).masked_fill(~ok, 0.0).sum(1)
    return (per_f * has).sum() / has.sum().clamp_min(1.0)


def aux_cat_loss(s: torch.Tensor, pos: torch.Tensor, cm: torch.Tensor, cat: torch.Tensor, tau: float) -> torch.Tensor:
    s = s.float()
    ok = cm & (pos >= 0)
    same = (cat[:, :, None] == cat[:, None, :]) & ok[:, :, None] & ok[:, None, :]
    r = (same & (pos[:, None, :] < pos[:, :, None])).sum(-1).float()
    n = same.sum(-1)
    lse = torch.logsumexp(s[:, None, :].expand(-1, s.shape[1], -1).masked_fill(~same, NEG), -1)
    tw = torch.exp(-r / tau) * ok
    t = tw / (same.float() * tw[:, None, :]).sum(-1).clamp(min=1e-9)
    use = ok & (n > 1)
    l = -(t * (s - lse)) * use
    ng = (use.float() / n.clamp(min=1).float()).sum(1)
    has = (ng > 0).float()
    per_f = l.sum(1) / ng.clamp_min(1.0)
    return (per_f * has).sum() / has.sum().clamp_min(1.0)


class EMA:
    def __init__(s, model: nn.Module, decay: float):
        s.p = list(model.parameters())
        s.e = [p.detach().clone() for p in s.p]
        s.decay, s.n = decay, 0

    @torch.no_grad()
    def update(s) -> None:
        s.n += 1
        d = min(s.decay, (1 + s.n) / (10 + s.n))
        torch._foreach_mul_(s.e, d)
        torch._foreach_add_(s.e, s.p, alpha=1 - d)

    @torch.no_grad()
    def swap(s) -> None:
        for p, e in zip(s.p, s.e):
            t = p.detach().clone()
            p.copy_(e)
            e.copy_(t)


def ndcg_feeds(score: np.ndarray, y: np.ndarray, c_off: np.ndarray) -> np.ndarray:
    n = len(c_off) - 1
    lens = np.diff(c_off)
    fid = np.repeat(np.arange(n), lens)
    rng = np.random.default_rng(0)
    order = np.lexsort((rng.random(len(score)), -np.asarray(score, np.float64), fid))
    rank = np.arange(len(score)) - np.repeat(c_off[:-1], lens)
    disc = 1.0 / np.log2(rank + 2.0)
    ys = np.asarray(y)[order].astype(np.float64)
    dcg = np.add.reduceat(ys * disc, c_off[:-1])
    npos = np.add.reduceat(np.asarray(y, np.float64), c_off[:-1]).astype(np.int64)
    cd = np.concatenate([[0.0], np.cumsum(1.0 / np.log2(np.arange(int(lens.max())) + 2.0))])
    idcg = cd[npos]
    return np.where(idcg > 0, dcg / np.maximum(idcg, 1e-12), 0.0)


@torch.no_grad()
def predict_ab(
    model: nn.Module,
    P: SplitData,
    emb_tbl: torch.Tensor,
    pad_idx: int,
    a: argparse.Namespace,
    device: torch.device,
    m2_budget: int,
) -> np.ndarray:
    model.eval()
    out_gpu = torch.zeros(P.nc, dtype=torch.float32, device=device)
    rng = np.random.default_rng(0)
    batches = bucket_batches(
        P, np.arange(P.n, dtype=np.int64), a.bs, False, rng, tok_budget=max(a.tok, 100000), m2_budget=m2_budget
    )
    has_alt = (P.c_pop2 is not None) or (P.c_ab2 is not None)
    for idx in batches:
        bA = finalize_batch_gpu(
            gather_cpu_batch(P, idx, a.hcap, a.pad_mult, alt=False, need_cp=True), emb_tbl, pad_idx, device, P.x2_scale
        )
        with torch.autocast('cuda', dtype=torch.bfloat16):
            sc = model(bA).float()
        if has_alt:
            bB = finalize_batch_gpu(
                gather_cpu_batch(P, idx, a.hcap, a.pad_mult, alt=True, need_cp=False),
                emb_tbl,
                pad_idx,
                device,
                P.x2_scale,
            )
            with torch.autocast('cuda', dtype=torch.bfloat16):
                sc = 0.5 * (sc + model(bB).float())
        cm = bA['cm']
        out_gpu[bA['cp'][cm]] = sc[cm]
    model.train()
    return out_gpu.cpu().numpy()


def main() -> None:
    a = get_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.set_num_threads(a.threads)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch._dynamo.config.cache_size_limit = 32
    device = torch.device('cuda')

    m2_budget = a.m2_budget if a.m2_budget > 0 else (4_000_000 if (a.arch == 'xdec' and a.cbias == 4) else 8_000_000)

    out_dir = Path(a.out) / a.name
    out_dir.mkdir(parents=True, exist_ok=True)
    log_f = open(out_dir / 'log.txt', 'a')

    def log(*xs) -> None:
        s = ' '.join(str(v) for v in xs)
        print(s, flush=True)
        log_f.write(s + '\n')
        log_f.flush()

    (out_dir / 'args.json').write_text(json.dumps(vars(a), indent=2))
    log('ARGS', ' '.join(sys.argv[1:]))
    t0 = time.time()

    x2_tr_mm = np.load(CROSS_DIR / 'x2/train_x2_all_i8.npy', mmap_mode='r')
    tmax_i8 = int(x2_tr_mm[::9973, 0].max())
    del x2_tr_mm

    V = load_split('val', a, tmax_i8=tmax_i8)
    P = load_split('train', a, lo=a.train_lo, n_feeds=a.train_feeds, tmax_i8=tmax_i8)
    E_tr, pad_tr = load_emb_table_gpu('train', device)
    E_va, pad_va = load_emb_table_gpu('val', device)
    v_off = np.concatenate([V.c_off, [V.nc]])
    v_day = V.ts // 86400
    late = v_day > np.median(np.unique(v_day))
    log(
        f'Loaded data train={P.n:,} ({P.nc:,} rows) val={V.n:,} (late={int(late.sum())}) tmax_i8={tmax_i8} in {time.time() - t0:.1f}s | gpu_alloc={torch.cuda.memory_allocated() / 1e9:.2f}GB'
    )

    model = CrossNet(a).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    log(
        f'Model arch={a.arch} d={a.d} le={a.le} ld={a.ld} cbias={a.cbias} ab23={a.ab23} params={n_params:.2f}M m2_budget={m2_budget:,} compile={a.compile}'
    )

    if a.compile:
        for i in range(len(model.enc)):
            model.enc[i] = torch.compile(model.enc[i], dynamic=True)
        for i in range(len(model.dec)):
            model.dec[i] = torch.compile(model.dec[i], dynamic=True)

    dec = [p for n, p in model.named_parameters() if p.ndim >= 2 and 'bias.' not in n]
    nod = [p for n, p in model.named_parameters() if not (p.ndim >= 2 and 'bias.' not in n)]
    opt = torch.optim.AdamW(
        [{'params': dec, 'weight_decay': a.wd}, {'params': nod, 'weight_decay': 0.0}],
        lr=a.lr,
        betas=(0.9, 0.98),
        fused=True,
    )
    ema = EMA(model, a.ema)

    rng = np.random.default_rng(a.seed)
    all_feeds = np.arange(P.n, dtype=np.int64)
    n_ep = math.ceil(a.epochs)
    batches: list[np.ndarray] = []
    for ep in range(n_ep):
        bl = bucket_batches(P, all_feeds, a.bs, True, rng, a.tok, m2_budget)
        if ep + 1 > a.epochs:
            bl = bl[: int(len(bl) * (a.epochs - ep))]
        batches.extend(bl)
    total = len(batches)
    log(f'Planned {total:,} steps ({a.epochs} ep, bs={a.bs}, tok={a.tok}, m2={m2_budget:,})')

    def sched(step: int) -> float:
        return min(1.0, (step + 1) / max(1, a.warm)) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, step / total)))

    dc_n = 0
    dc_sum = {
        k: torch.zeros((), device=device)
        for k in ('pop0', 'pop1', 'ab0_0', 'ab0_1', 'ab13_0', 'ab13_1', 'x2_1', 'cf_1')
    }

    t_tr = time.time()
    t_win = t_tr
    run_l = torch.zeros((), device=device)
    run_a = torch.zeros((), device=device)
    run_c = torch.zeros((), device=device)
    run_s = torch.zeros((), device=device)
    nr = na = nc_ = ns = 0
    ssl_rng = np.random.default_rng(a.seed + 77)

    prefetch = MultiWorkerPrefetcher(P, batches, a.hcap, a.pad_mult, workers=a.workers)
    for step, cpu_b in enumerate(prefetch):
        lr_cur = a.lr * sched(step)
        for g in opt.param_groups:
            g['lr'] = lr_cur

        b = finalize_batch_gpu(cpu_b, E_tr, pad_tr, device, P.x2_scale)
        cm = b['cm']
        B = cm.shape[0]

        if dc_n < 200:
            mf = cm.float()
            denom = mf.sum().clamp_min(1.0)
            if 'pop' in b:
                dc_sum['pop0'] += ((b['pop'][..., 0] > 0) * mf).sum() / denom
            if 'ab23' in b:
                dc_sum['ab0_0'] += ((b['ab23'][..., 0] > 0.5) * mf).sum() / denom
                dc_sum['ab13_0'] += ((b['ab23'][..., 13] > 0.5) * mf).sum() / denom

        if a.ab23 > 0 and a.ab_sync_pop and 'pop' in b and 'ab23' in b:
            keep_shared = (torch.rand(cm.shape, device=device) >= a.pop_drop).float()[..., None]
            if a.ab_feed_drop > 0:
                keep_shared = keep_shared * (torch.rand(B, 1, 1, device=device) >= a.ab_feed_drop).float()
            if a.ab_extra_drop > 0:
                keep_ab = keep_shared * (torch.rand(cm.shape, device=device) >= a.ab_extra_drop).float()[..., None]
                keep_pop = keep_shared * (torch.rand(cm.shape, device=device) >= a.ab_extra_drop).float()[..., None]
            else:
                keep_ab = keep_shared
                keep_pop = keep_shared
            b['pop'] = b['pop'] * keep_pop
            b['ab23'] = b['ab23'] * keep_ab
        else:
            if a.pop_drop > 0 and 'pop' in b:
                b['pop'] = b['pop'] * (torch.rand(cm.shape, device=device) >= a.pop_drop).float()[..., None]
            if a.ab23 > 0 and a.ab_drop > 0 and 'ab23' in b:
                b['ab23'] = b['ab23'] * (torch.rand(cm.shape, device=device) >= a.ab_drop).float()[..., None]
            if a.ab_feed_drop > 0:
                fkeep = (torch.rand(B, 1, 1, device=device) >= a.ab_feed_drop).float()
                if 'pop' in b:
                    b['pop'] = b['pop'] * fkeep
                if 'ab23' in b:
                    b['ab23'] = b['ab23'] * fkeep

        if a.x2_drop > 0 and 'x2' in b:
            b['x2'] = b['x2'] * (torch.rand(B, 1, 1, device=device) >= a.x2_drop).float()
        if a.cf_drop > 0 and 'cf_feat' in b:
            b['cf_feat'] = b['cf_feat'] * (torch.rand(cm.shape, device=device) >= a.cf_drop).float()[..., None]

        if dc_n < 200:
            mf = cm.float()
            denom = mf.sum().clamp_min(1.0)
            if 'pop' in b:
                dc_sum['pop1'] += ((b['pop'][..., 0] > 0) * mf).sum() / denom
            if 'ab23' in b:
                dc_sum['ab0_1'] += ((b['ab23'][..., 0] > 0.5) * mf).sum() / denom
                dc_sum['ab13_1'] += ((b['ab23'][..., 13] > 0.5) * mf).sum() / denom
            if 'x2' in b:
                dc_sum['x2_1'] += ((b['x2'][..., -1] != 0) * mf).sum() / denom
            if 'cf_feat' in b:
                dc_sum['cf_1'] += ((b['cf_feat'][..., 0] > 0) * mf).sum() / denom
            dc_n += 1
            if dc_n == 200:
                dv = {k: float(v.item()) / 200.0 for k, v in dc_sum.items()}
                log(
                    f'BATCH DENSITY CHECK (200b): pop {dv["pop0"]:.3f}->{dv["pop1"]:.3f} | '
                    f'ab_c0 {dv["ab0_0"]:.3f}->{dv["ab0_1"]:.3f} | '
                    f'ab_c13 {dv["ab13_0"]:.3f}->{dv["ab13_1"]:.3f} | '
                    f'x2_after {dv["x2_1"]:.3f} | cf_after {dv["cf_1"]:.3f}'
                )

        with torch.autocast('cuda', dtype=torch.bfloat16):
            sc = model(b)
        loss = loss_sm(sc, b['y'], cm)
        if a.aux_w > 0 and model.aux_out is not None:
            la = aux_list_loss(model.aux_out, b['pos'], cm, a.aux_tau)
            loss = loss + a.aux_w * la
            run_a = run_a + la.detach()
            na += 1
        if a.aux_cat > 0 and model.aux3_out is not None:
            lc = aux_cat_loss(model.aux3_out, b['pos'], cm, b['ccat'], a.aux_ctau)
            loss = loss + a.aux_cat * lc
            run_c = run_c + lc.detach()
            nc_ += 1
        if a.ssl_w > 0 and (step % a.ssl_every == 0):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                ls = model.ssl_loss(b, a.ssl_rate, a.ssl_temp, a.ssl_cap)
                if a.ssl_vt and step % a.ssl_vt == 0:
                    vi = ssl_rng.integers(0, V.n, size=min(a.ssl_bs, V.n))
                    vb = finalize_batch_gpu(
                        gather_hist_only(V, vi, a.hcap, a.pad_mult), E_va, pad_va, device, V.x2_scale
                    )
                    ls = 0.5 * (ls + model.ssl_loss(vb, a.ssl_rate, a.ssl_temp, a.ssl_cap))
            loss = loss + a.ssl_w * ls
            run_s = run_s + ls.detach()
            ns += 1

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema.update()

        run_l = run_l + loss.detach()
        nr += 1
        if (step + 1) % 200 == 0 or step + 1 == total:
            now = time.time()
            el = now - t_tr
            ms_step = 1000.0 * (now - t_win) / max(nr, 1)
            t_win = now
            pk = torch.cuda.max_memory_allocated() / 1e9
            log(
                f'  step {step + 1}/{total} loss {run_l.item() / max(nr, 1):.4f} aux {run_a.item() / max(na, 1):.4f} '
                f'cat {run_c.item() / max(nc_, 1):.4f} ssl {run_s.item() / max(ns, 1):.4f} lr {lr_cur:.2e} '
                f'{ms_step:.1f}ms/st pk={pk:.1f}G {el:.0f}s eta {ms_step * (total - step - 1) / 60000:.1f}m'
            )
            run_l.zero_()
            run_a.zero_()
            run_c.zero_()
            run_s.zero_()
            nr = na = nc_ = ns = 0
        if a.eval_every > 0 and (step + 1) % a.eval_every == 0 and step + 1 < total:
            ema.swap()
            sv = predict_ab(model, V, E_va, pad_va, a, device, m2_budget)
            ema.swap()
            nd = ndcg_feeds(sv, V.c_y, v_off)
            log(
                f'EVAL step {step + 1} zs val all {float(nd.mean()):.5f} late {float(nd[late].mean()):.5f} early {float(nd[~late].mean()):.5f} [{(time.time() - t0) / 60:.1f}m]'
            )
            ema.swap()
            torch.save(model.state_dict(), out_dir / 'pre_tmp.pt')
            ema.swap()

    ema.swap()
    torch.save(model.state_dict(), out_dir / 'pre.pt')
    sv = predict_ab(model, V, E_va, pad_va, a, device, m2_budget)
    np.save(out_dir / 'val_zs.npy', sv)
    nd = ndcg_feeds(sv, V.c_y, v_off)
    metrics = {
        'zs_all': float(nd.mean()),
        'zs_late': float(nd[late].mean()),
        'zs_early': float(nd[~late].mean()),
        'elapsed_min': round((time.time() - t0) / 60.0, 2),
    }
    log('ZS_VAL', json.dumps(metrics))

    del P, E_tr, opt, ema
    torch.cuda.empty_cache()

    if not a.no_test:
        T = load_split('test', a, tmax_i8=tmax_i8)
        E_te, pad_te = load_emb_table_gpu('test', device)
        st = predict_ab(model, T, E_te, pad_te, a, device, m2_budget)
        np.save(out_dir / 'test_zs.npy', st)
        log(f'SAVED test_zs.npy shape={st.shape} mean={float(st.mean()):.4f} std={float(st.std()):.4f}')
        del T, E_te
        torch.cuda.empty_cache()

    (out_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    log('DONE', json.dumps(metrics), f'{(time.time() - t0) / 60:.1f}m')
    log_f.close()


if __name__ == '__main__':
    main()
