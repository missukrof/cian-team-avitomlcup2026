from __future__ import annotations

import gc
import math
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch

STORE_ROOT = Path('runs/avito_v5/store')
DATA_ROOT = Path('runs/avito_v5/data')
CACHE_ROOT = Path('runs/prism_phase1/cache')


SL_CROSSPOP = slice(0, 6)
SL_MODA = slice(6, 36)
SL_X2EXT = slice(36, 83)
SL_CF18 = slice(83, 101)
SL_HAWKES = slice(101, 129)
SL_SVD64 = slice(129, 145)
SL_OMNICTX = slice(145, 161)
SL_OMNIFUT = slice(161, 177)
SL_BBRIDGE = slice(177, 201)
N_UNION_DIM = 201


def _clean_fp16(a: np.ndarray, clip: float = 25.0) -> np.ndarray:
    x = a.astype(np.float32, copy=False)
    x = np.nan_to_num(x, nan=0.0, posinf=clip, neginf=-clip)

    big = np.abs(x) > 10.0
    if big.any():
        x = np.where(big, np.sign(x) * (10.0 + np.log1p(np.maximum(np.abs(x) - 10.0, 0.0))), x)
    return np.clip(x, -clip, clip).astype(np.float16)


def open_emb_memmap(split: str) -> np.memmap:
    import json

    d = DATA_ROOT / split / 'item_embeddings'
    meta = json.loads((d / 'data.meta').read_text())
    return np.memmap(d / 'data.memmap', mode='r', dtype=np.dtype(meta['dtype']), shape=tuple(meta['shape']))


class UnionShard:
    """In-memory single-shard container (~6-9 GB RAM total including compact unique int8 embeddings!)."""

    def __init__(
        self,
        shard_dir: Path,
        emb_split: str,
        horizon: str = 'fresh',
        is_train: bool = False,
        seed: int = 0,
    ):
        self.name = shard_dir.name
        self.is_train = is_train
        self.horizon = horizon

        with np.load(shard_dir / 'feeds.npz') as f:
            self.feed_id = f['feed_id']
            self.ts = f['ts']
            self.user_id = f['user_id']
            self.uemb = f['uemb']
            self.c_off = f['c_off']
            self.h_off = f['h_off']
        with np.load(shard_dir / 'cand.npz') as c:
            self.c_item = c['item']
            c_eidx = c['eidx']
            self.c_cat = np.clip(c['cat'], 0, 53).astype(np.int16)
            self.c_f = np.nan_to_num(c['f'], nan=0.0).astype(np.float32)
            self.c_tgt = c['tgt'].astype(np.int8)
            self.c_pos = c['pos'].astype(np.int16)
        with np.load(shard_dir / 'hist.npz') as h:
            h_eidx = h['eidx']
            self.h_cat = np.clip(h['cat'], 0, 53).astype(np.int16)
            self.h_typ = np.clip(h['typ'], 0, 10).astype(np.int16)
            self.h_src = np.clip(h['src'], 0, 30).astype(np.int16)

        self.n_feeds = len(self.feed_id)
        self.n_cands = len(self.c_cat)
        self.dom = (
            np.load(shard_dir / 'dom_e11.npy').astype(np.float32)
            if (shard_dir / 'dom_e11.npy').exists()
            else np.zeros(self.n_feeds, dtype=np.float32)
        )
        self.order_w = (
            np.load(shard_dir / 'order_w_e11.npy').astype(np.float32)
            if (shard_dir / 'order_w_e11.npy').exists()
            else np.ones(self.n_feeds, dtype=np.float32)
        )

        emb_mm = open_emb_memmap(emb_split)
        valid_c = c_eidx >= 0
        valid_h = h_eidx >= 0
        uniq_e = np.unique(np.concatenate([c_eidx[valid_c], h_eidx[valid_h]]))
        self.emb_table = np.zeros((len(uniq_e) + 1, 128), dtype=np.int8)

        for s in range(0, len(uniq_e), 500_000):
            e = min(s + 500_000, len(uniq_e))
            self.emb_table[1 + s : 1 + e] = emb_mm[uniq_e[s:e]]
        self.c_eidx = np.zeros(len(c_eidx), dtype=np.int32)
        self.c_eidx[valid_c] = np.searchsorted(uniq_e, c_eidx[valid_c]) + 1
        self.h_eidx = np.zeros(len(h_eidx), dtype=np.int32)
        self.h_eidx[valid_h] = np.searchsorted(uniq_e, h_eidx[valid_h]) + 1
        del uniq_e, emb_mm

        rng = np.random.default_rng(seed)
        X = np.empty((self.n_cands, N_UNION_DIM), dtype=np.float16)

        if is_train:
            cp_raw = np.load(shard_dir / 'crosspop.npy', mmap_mode='r')
            cp_a6 = np.load(shard_dir / 'crosspop_a6.npy', mmap_mode='r')

            M_f = np.diff(self.c_off)
            use_aged = np.repeat(rng.random(self.n_feeds) < 0.5, M_f)
            cp = np.where(use_aged[:, None], cp_a6.astype(np.float32) / 16.0, cp_raw.astype(np.float32))
            X[:, SL_CROSSPOP] = _clean_fp16(cp)
            del cp, use_aged
            modA_fn = (
                'modA_v2_e0.npy' if (seed % 2 == 0 or not (shard_dir / 'modA_v2_e1.npy').exists()) else 'modA_v2_e1.npy'
            )
            X[:, SL_MODA] = _clean_fp16(np.load(shard_dir / modA_fn, mmap_mode='r'))
            X[:, SL_X2EXT] = _clean_fp16(np.load(shard_dir / 'xcand_x2ext_e0.npy', mmap_mode='r'))
            X[:, SL_CF18] = _clean_fp16(np.load(shard_dir / 'xcand_cf18.npy', mmap_mode='r'))
            X[:, SL_HAWKES] = _clean_fp16(np.load(shard_dir / 'f5_hawkes_28d_e0.npy', mmap_mode='r'))
            X[:, SL_SVD64] = _clean_fp16(np.load(shard_dir / 'svd64_16d.npy', mmap_mode='r'))
        else:
            if horizon in ('k4', 'k7'):
                X[:, SL_CROSSPOP] = _clean_fp16(
                    np.load(shard_dir / f'crosspop_{horizon}.npy', mmap_mode='r').astype(np.float32) / 16.0
                )
                X[:, SL_X2EXT] = _clean_fp16(np.load(shard_dir / f'xcand_x2ext_{horizon}.npy', mmap_mode='r'))
                X[:, SL_HAWKES] = _clean_fp16(np.load(shard_dir / f'f5_hawkes_28d_{horizon}.npy', mmap_mode='r'))
                X[:, SL_SVD64] = _clean_fp16(np.load(shard_dir / f'svd64_16d_{horizon}.npy', mmap_mode='r'))
            else:
                X[:, SL_CROSSPOP] = _clean_fp16(np.load(shard_dir / 'crosspop.npy', mmap_mode='r'))
                X[:, SL_X2EXT] = _clean_fp16(np.load(shard_dir / 'xcand_x2ext.npy', mmap_mode='r'))
                X[:, SL_HAWKES] = _clean_fp16(np.load(shard_dir / 'f5_hawkes_28d.npy', mmap_mode='r'))
                X[:, SL_SVD64] = _clean_fp16(np.load(shard_dir / 'svd64_16d.npy', mmap_mode='r'))
            X[:, SL_MODA] = _clean_fp16(np.load(shard_dir / 'modA_v2.npy', mmap_mode='r'))
            X[:, SL_CF18] = _clean_fp16(np.load(shard_dir / 'xcand_cf18.npy', mmap_mode='r'))

        X[:, SL_OMNICTX] = _clean_fp16(np.load(shard_dir / 'omni_ctx_v5.npy', mmap_mode='r'))
        X[:, SL_OMNIFUT] = _clean_fp16(np.load(shard_dir / 'omni_fut_v5.npy', mmap_mode='r'))

        m4_path = CACHE_ROOT / shard_dir.name / 'prism_m4_bbridge_fp16.npy'
        if m4_path.exists():
            X[:, SL_BBRIDGE] = _clean_fp16(np.load(m4_path, mmap_mode='r'))
        else:
            X[:, SL_BBRIDGE] = 0

        self.X = X

    def iter_batches(
        self,
        batch_size: int = 64,
        shuffle: bool = True,
        hcap: int = 192,
        mcap: int = 256,
        seed: int = 0,
        fut_drop: float = 0.0,
        cold_drop: float = 0.0,
        feed_indices: Optional[np.ndarray] = None,
    ) -> Iterator[Dict[str, torch.Tensor]]:
        """Yield length-bucketed batches as CPU tensors ready for non-blocking GPU transfer."""
        rng = np.random.default_rng(seed)
        if feed_indices is None:
            fids = np.arange(self.n_feeds, dtype=np.int32)
        else:
            fids = np.asarray(feed_indices, dtype=np.int32)

        M_all = np.diff(self.c_off)[fids]
        H_all = np.minimum(np.diff(self.h_off)[fids], hcap)

        if shuffle:
            key = M_all.astype(np.float32) + rng.normal(0.0, 12.0, size=len(fids))
            fids = fids[np.argsort(key, kind='mergesort')]

            batches = [fids[i : i + batch_size] for i in range(0, len(fids), batch_size)]
            rng.shuffle(batches)
        else:
            order = np.argsort(M_all, kind='mergesort')
            fids_s = fids[order]
            batches = [fids_s[i : i + batch_size] for i in range(0, len(fids_s), batch_size)]

        for bf in batches:
            B = len(bf)
            ca = self.c_off[bf]
            cb = self.c_off[bf + 1]
            ha = self.h_off[bf]
            hb = self.h_off[bf + 1]
            m_lens = np.minimum(cb - ca, mcap) if self.is_train else (cb - ca)
            h_lens = np.minimum(hb - ha, hcap)
            M = int(m_lens.max())
            H = max(int(h_lens.max()), 1)
            if M == 0:
                continue

            c_eidx = np.zeros((B, M), dtype=np.int32)
            c_cat = np.zeros((B, M), dtype=np.int64)
            c_f = np.zeros((B, M, 5), dtype=np.float32)
            c_x = np.zeros((B, M, N_UNION_DIM), dtype=np.float16)
            c_tgt = np.zeros((B, M), dtype=np.float32)
            c_pos = np.zeros((B, M), dtype=np.int64)
            cm = np.zeros((B, M), dtype=bool)

            h_eidx = np.zeros((B, H), dtype=np.int32)
            h_cat = np.zeros((B, H), dtype=np.int64)
            h_typ = np.zeros((B, H), dtype=np.int64)
            h_src = np.zeros((B, H), dtype=np.int64)
            hm = np.zeros((B, H), dtype=bool)

            for i in range(B):
                ml = int(m_lens[i])
                a = int(ca[i])
                b = a + ml
                c_eidx[i, :ml] = self.c_eidx[a:b]
                c_cat[i, :ml] = self.c_cat[a:b]
                c_f[i, :ml] = self.c_f[a:b]
                c_x[i, :ml] = self.X[a:b]
                c_tgt[i, :ml] = self.c_tgt[a:b] > 0
                c_pos[i, :ml] = self.c_pos[a:b]
                cm[i, :ml] = True

                hl = int(h_lens[i])
                if hl > 0:
                    ha0 = int(ha[i])
                    hb0 = ha0 + hl
                    h_eidx[i, :hl] = self.h_eidx[ha0:hb0]
                    h_cat[i, :hl] = self.h_cat[ha0:hb0]
                    h_typ[i, :hl] = self.h_typ[ha0:hb0]
                    h_src[i, :hl] = self.h_src[ha0:hb0]
                    hm[i, :hl] = True

            cx = self.emb_table[c_eidx].astype(np.float32) * (1.0 / 128.0)
            hx = self.emb_table[h_eidx].astype(np.float32) * (1.0 / 128.0)
            ue = self.uemb[bf].astype(np.float32) * (1.0 / 128.0)
            cok = c_eidx > 0
            hok = h_eidx > 0

            if self.is_train:
                if fut_drop > 0.0:
                    fd = rng.random(B) < fut_drop
                    if fd.any():
                        c_x[fd, :, SL_X2EXT] = 0
                        c_x[fd, :, SL_HAWKES] = 0
                        c_x[fd, :, SL_OMNIFUT] = 0
                if cold_drop > 0.0:
                    cd = rng.random((B, M)) < cold_drop
                    if cd.any():
                        c_x[cd, SL_CROSSPOP] = 0
                        c_x[cd, SL_CF18] = 0
                        c_x[cd, SL_SVD64] = 0

                        c_x[cd, 200] = 0
                        c_x[cd, 177 + 6] = c_x[cd, 177 + 0]
                        c_x[cd, 177 + 7] = c_x[cd, 177 + 2]
                        c_x[cd, 177 + 8] = c_x[cd, 177 + 3]

            yield {
                'fids': torch.from_numpy(bf),
                'ts': torch.from_numpy(self.ts[bf].astype(np.int64)),
                'dom': torch.from_numpy(self.dom[bf]),
                'order_w': torch.from_numpy(self.order_w[bf]),
                'cx': torch.from_numpy(cx),
                'hx': torch.from_numpy(hx),
                'ue': torch.from_numpy(ue),
                'cok': torch.from_numpy(cok),
                'hok': torch.from_numpy(hok),
                'ccat': torch.from_numpy(c_cat),
                'hcat': torch.from_numpy(h_cat),
                'het': torch.from_numpy(h_typ),
                'hes': torch.from_numpy(h_src),
                'cf': torch.from_numpy(c_f),
                'x_union': torch.from_numpy(c_x),
                'tgt': torch.from_numpy(c_tgt),
                'pos': torch.from_numpy(c_pos),
                'cm': torch.from_numpy(cm),
                'hm': torch.from_numpy(hm),
            }


def to_device(b: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in b.items()}
