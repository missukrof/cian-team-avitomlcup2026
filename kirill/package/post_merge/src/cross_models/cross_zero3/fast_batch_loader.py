"""Zero-copy memmap buffer wrapper, C++17+OpenMP batch gather, and CUDA-stream pinned prefetcher."""

from __future__ import annotations

import logging
import queue
import threading
import time
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.utils.cpp_extension import load as load_cpp_extension


LOGGER = logging.getLogger(__name__)
CPP_BUILD_DIR = Path('work/tmp/zero_v3_cross_cpp_ext')
DEFAULT_OMP_THREADS = 8

_CPP_EXT_CACHE: dict[str, Any] = {'loaded': False, 'module': None}


@dataclass
class FastMmapBuffers:
    """Zero-copy CPU tensors backed by read-only memmap (train) or RAM (val/test) for C++ OpenMP gather."""

    cand_off: Tensor
    hist_off: Tensor
    sizes: Tensor
    hist_sizes: Tensor
    cand_f1: Tensor
    cand_f2: Tensor
    cand_f3: Tensor
    cand_f4: Tensor
    cand_f5: Tensor
    cand_emb: Tensor
    cand_cat: Tensor
    f5w: Tensor | None
    ab_train: Tensor | None
    ab_a: Tensor | None
    ab_b: Tensor | None
    classic: Tensor | None
    ist: Tensor | None
    df_arr: Tensor | None
    sasha_cf: Tensor | None
    sasha_pop_train: Tensor | None
    sasha_pop_a: Tensor | None
    sasha_pop_b: Tensor | None
    sasha_x2: Tensor | None
    targets: Tensor | None
    positions: Tensor | None
    hist_emb: Tensor
    hist_cat: Tensor
    hist_et: Tensor
    hist_es: Tensor
    hist_item: Tensor
    user_emb: Tensor
    uid_zero: Tensor
    tfeat: Tensor
    prandom: Tensor | None
    empty_f16: Tensor
    empty_f32: Tensor
    empty_i8: Tensor


def load_cpp_batch_ext() -> Any | None:
    """Lazily JIT-compile fast_batch_ext.cpp with OpenMP; fall back to None if compiler is unavailable."""
    if _CPP_EXT_CACHE['loaded']:
        return _CPP_EXT_CACHE['module']
    _CPP_EXT_CACHE['loaded'] = True
    cpp_path = Path(__file__).resolve().parent / 'fast_batch_ext.cpp'
    if not cpp_path.exists():
        LOGGER.warning('fast_batch_ext.cpp not found at %s; using NumPy fallback', cpp_path)
        return None
    try:
        CPP_BUILD_DIR.mkdir(parents=True, exist_ok=True)
        started = time.time()
        ext_mod = load_cpp_extension(
            name='fast_batch_cross_ext',
            sources=[str(cpp_path)],
            build_directory=str(CPP_BUILD_DIR),
            extra_cflags=['-O3', '-fopenmp', '-march=native'],
            extra_ldflags=['-fopenmp'],
            verbose=False,
        )
    except Exception as exc:
        LOGGER.warning('C++ fast_batch_cross_ext unavailable (%s); falling back to NumPy gather', exc)
        _CPP_EXT_CACHE['module'] = None
        return None
    else:
        _CPP_EXT_CACHE['module'] = ext_mod
        LOGGER.info('Loaded C++17+OpenMP fast_batch_cross_ext in %.1fs', time.time() - started)
        return ext_mod


def _as_zero_copy_tensor(arr: np.ndarray | None, copy_small: bool = False) -> Tensor | None:
    """Wrap NumPy array (including read-only memmap) into a CPU tensor with zero RAM copy."""
    if arr is None:
        return None
    if copy_small or not arr.flags['C_CONTIGUOUS']:
        return torch.from_numpy(np.ascontiguousarray(arr))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        return torch.from_numpy(arr)


def prepare_fast_mmap_buffers(
    split_name: str,
    cand_off: np.ndarray,
    hist_off: np.ndarray,
    sizes: np.ndarray,
    hist_sizes: np.ndarray,
    cand_f: list[np.ndarray],
    cand_emb: np.ndarray,
    cand_cat: np.ndarray,
    f5w: np.ndarray | None,
    hist_emb: np.ndarray,
    hist_cat: np.ndarray,
    hist_et: np.ndarray,
    hist_es: np.ndarray,
    hist_item: np.ndarray,
    user_emb: np.ndarray,
    user_ids: np.ndarray,
    tfeat: np.ndarray,
    ab_train: np.ndarray | None,
    ab_a: np.ndarray | None,
    ab_b: np.ndarray | None,
    classic: np.ndarray | None,
    ist: np.ndarray | None,
    df_arr: np.ndarray | None,
    sasha_cf: np.ndarray | None,
    sasha_pop_train: np.ndarray | None,
    sasha_pop_a: np.ndarray | None,
    sasha_pop_b: np.ndarray | None,
    sasha_x2: np.ndarray | None,
    targets: np.ndarray | None,
    positions: np.ndarray | None,
    prandom: np.ndarray | None,
) -> FastMmapBuffers:
    """Wrap split arrays into zero-copy tensors (read-only memmap for train, contiguous RAM for eval)."""
    started = time.time()
    copy_small = split_name != 'train'
    buffers = FastMmapBuffers(
        cand_off=torch.from_numpy(np.ascontiguousarray(cand_off, dtype=np.int64)),
        hist_off=torch.from_numpy(np.ascontiguousarray(hist_off, dtype=np.int64)),
        sizes=torch.from_numpy(np.ascontiguousarray(sizes, dtype=np.int64)),
        hist_sizes=torch.from_numpy(np.ascontiguousarray(hist_sizes, dtype=np.int64)),
        cand_f1=_as_zero_copy_tensor(cand_f[0], copy_small),  # type: ignore[arg-type]
        cand_f2=_as_zero_copy_tensor(cand_f[1], copy_small),  # type: ignore[arg-type]
        cand_f3=_as_zero_copy_tensor(cand_f[2], copy_small),  # type: ignore[arg-type]
        cand_f4=_as_zero_copy_tensor(cand_f[3], copy_small),  # type: ignore[arg-type]
        cand_f5=_as_zero_copy_tensor(cand_f[4], copy_small),  # type: ignore[arg-type]
        cand_emb=_as_zero_copy_tensor(cand_emb, copy_small),  # type: ignore[arg-type]
        cand_cat=_as_zero_copy_tensor(cand_cat, copy_small),  # type: ignore[arg-type]
        f5w=_as_zero_copy_tensor(f5w, copy_small),
        ab_train=_as_zero_copy_tensor(ab_train, False),
        ab_a=_as_zero_copy_tensor(ab_a, copy_small),
        ab_b=_as_zero_copy_tensor(ab_b, copy_small),
        classic=_as_zero_copy_tensor(classic, copy_small),
        ist=_as_zero_copy_tensor(ist, copy_small),
        df_arr=_as_zero_copy_tensor(df_arr, copy_small),
        sasha_cf=_as_zero_copy_tensor(sasha_cf, copy_small),
        sasha_pop_train=_as_zero_copy_tensor(sasha_pop_train, False),
        sasha_pop_a=_as_zero_copy_tensor(sasha_pop_a, copy_small),
        sasha_pop_b=_as_zero_copy_tensor(sasha_pop_b, copy_small),
        sasha_x2=_as_zero_copy_tensor(sasha_x2, copy_small),
        targets=_as_zero_copy_tensor(targets, copy_small),
        positions=_as_zero_copy_tensor(positions, copy_small),
        hist_emb=_as_zero_copy_tensor(hist_emb, copy_small),  # type: ignore[arg-type]
        hist_cat=_as_zero_copy_tensor(hist_cat, copy_small),  # type: ignore[arg-type]
        hist_et=_as_zero_copy_tensor(hist_et, copy_small),  # type: ignore[arg-type]
        hist_es=_as_zero_copy_tensor(hist_es, copy_small),  # type: ignore[arg-type]
        hist_item=_as_zero_copy_tensor(hist_item, copy_small),  # type: ignore[arg-type]
        user_emb=torch.from_numpy(np.ascontiguousarray(user_emb, dtype=np.float32)),
        uid_zero=torch.from_numpy(np.ascontiguousarray((user_ids == 0).astype(np.float32))),
        tfeat=torch.from_numpy(np.ascontiguousarray(tfeat, dtype=np.float32)),
        prandom=torch.from_numpy(np.ascontiguousarray(prandom, dtype=np.float32)) if prandom is not None else None,
        empty_f16=torch.empty(0, dtype=torch.float16),
        empty_f32=torch.empty(0, dtype=torch.float32),
        empty_i8=torch.empty(0, dtype=torch.int8),
    )
    LOGGER.info('FAST-MMAP wrapped split=%s (zero-copy=%s) in %.2fs', split_name, not copy_small, time.time() - started)
    return buffers


def compute_padded_dims(max_c: int, max_h: int, hmax: int, pad_mult: int) -> tuple[int, int]:
    """Round candidate and history batch lengths up to multiples of pad_mult (capped at hmax for history)."""
    safe_h = max(max_h, 1)
    if pad_mult <= 1:
        return max_c, safe_h
    pad_c = ((max_c + pad_mult - 1) // pad_mult) * pad_mult
    pad_h = min(hmax, ((safe_h + pad_mult - 1) // pad_mult) * pad_mult)
    return pad_c, max(pad_h, 1)


def _select_ab_tensor(buffers: FastMmapBuffers, split_name: str, ab_mode: str) -> Tensor:
    if split_name == 'train':
        return buffers.ab_train if buffers.ab_train is not None else buffers.empty_f16
    selected = buffers.ab_a if ab_mode == 'A' else buffers.ab_b
    return selected if selected is not None else buffers.empty_f16


def _select_pop_tensor(buffers: FastMmapBuffers, split_name: str, ab_mode: str) -> Tensor:
    if split_name == 'train':
        return buffers.sasha_pop_train if buffers.sasha_pop_train is not None else buffers.empty_f16
    selected = buffers.sasha_pop_a if ab_mode == 'A' else buffers.sasha_pop_b
    return selected if selected is not None else buffers.empty_f16


def gather_batch_numpy_fast(
    buffers: FastMmapBuffers,
    split_name: str,
    feed_ids: np.ndarray,
    ab_mode: str,
    pad_c: int,
    pad_h: int,
    hmax: int,
    pin_memory: bool,
) -> dict[str, Any]:
    """Vectorized NumPy fallback operating on zero-copy memmap buffers."""
    bsz = len(feed_ids)
    sizes_np = buffers.sizes.numpy()
    hist_sizes_np = buffers.hist_sizes.numpy()
    m_b = sizes_np[feed_ids]
    h_b = np.minimum(hist_sizes_np[feed_ids], hmax)

    row_cand = np.repeat(np.arange(bsz), m_b)
    col_cand = np.arange(int(m_b.sum())) - np.repeat(np.cumsum(m_b) - m_b, m_b)
    src_fr = np.repeat(buffers.cand_off.numpy()[feed_ids], m_b) + col_cand

    row_hist = np.repeat(np.arange(bsz), h_b)
    col_hist = np.arange(int(h_b.sum())) - np.repeat(np.cumsum(h_b) - h_b, h_b)
    src_h = np.repeat(buffers.hist_off.numpy()[feed_ids], h_b) + col_hist

    cf_pad = np.zeros((bsz, pad_c, 5), dtype=np.float32)
    cf_pad[row_cand, col_cand] = np.stack(
        [
            buffers.cand_f1.numpy()[src_fr],
            buffers.cand_f2.numpy()[src_fr],
            buffers.cand_f3.numpy()[src_fr],
            buffers.cand_f4.numpy()[src_fr],
            buffers.cand_f5.numpy()[src_fr],
        ],
        axis=1,
    )
    ce_pad = np.full((bsz, pad_c), -1, dtype=np.int64)
    ce_pad[row_cand, col_cand] = buffers.cand_emb.numpy()[src_fr]
    cat_pad = np.zeros((bsz, pad_c), dtype=np.int64)
    cat_pad[row_cand, col_cand] = buffers.cand_cat.numpy()[src_fr]
    cm_pad = np.zeros((bsz, pad_c), dtype=bool)
    cm_pad[row_cand, col_cand] = True

    he_pad = np.full((bsz, pad_h), -1, dtype=np.int64)
    hx_pad = np.zeros((bsz, pad_h), dtype=np.int64)
    hm_pad = np.zeros((bsz, pad_h), dtype=bool)
    hi_pad = np.full((bsz, pad_h), -1, dtype=np.int64)
    if len(src_h) > 0:
        he_pad[row_hist, col_hist] = buffers.hist_emb.numpy()[src_h]
        hx_pad[row_hist, col_hist] = (
            buffers.hist_cat.numpy()[src_h].astype(np.int64)
            | (buffers.hist_et.numpy()[src_h].astype(np.int64) << 8)
            | (buffers.hist_es.numpy()[src_h].astype(np.int64) << 16)
        )
        hm_pad[row_hist, col_hist] = True
        hi_pad[row_hist, col_hist] = buffers.hist_item.numpy()[src_h]

    out: dict[str, Any] = {
        'cf': torch.from_numpy(cf_pad),
        'ce': torch.from_numpy(ce_pad),
        'cat': torch.from_numpy(cat_pad),
        'cm': torch.from_numpy(cm_pad),
        'he': torch.from_numpy(he_pad),
        'hx': torch.from_numpy(hx_pad),
        'hm': torch.from_numpy(hm_pad),
        'hi': torch.from_numpy(hi_pad),
        'ue': torch.from_numpy(buffers.user_emb.numpy()[feed_ids].copy()),
        'uid_zero': torch.from_numpy(buffers.uid_zero.numpy()[feed_ids].copy()),
        'Mb': torch.from_numpy(m_b.astype(np.float32)),
        'Hb': torch.from_numpy(hist_sizes_np[feed_ids].astype(np.float32)),
        'tfeat': torch.from_numpy(buffers.tfeat.numpy()[feed_ids].copy()),
    }
    ab_t = _select_ab_tensor(buffers, split_name, ab_mode)
    pop_t = _select_pop_tensor(buffers, split_name, ab_mode)
    for key, opt_t in (
        ('f5_raw', buffers.f5w),
        ('ab_raw', ab_t if ab_t.numel() > 0 else None),
        ('classic_raw', buffers.classic),
        ('ist_raw', buffers.ist),
        ('df_raw', buffers.df_arr),
        ('sasha_cf_raw', buffers.sasha_cf),
        ('sasha_pop_raw', pop_t if pop_t.numel() > 0 else None),
    ):
        if opt_t is not None and opt_t.numel() > 0:
            src_np = opt_t.numpy()
            pad_np = np.zeros((bsz, pad_c, src_np.shape[1]), dtype=np.float16)
            pad_np[row_cand, col_cand] = src_np[src_fr]
            out[key] = torch.from_numpy(pad_np)
    if buffers.sasha_x2 is not None and buffers.sasha_x2.numel() > 0:
        src_np = buffers.sasha_x2.numpy()
        pad_i8 = np.zeros((bsz, pad_c, src_np.shape[1]), dtype=np.int8)
        pad_i8[row_cand, col_cand] = src_np[src_fr]
        out['sasha_x2_i8'] = torch.from_numpy(pad_i8)
    for key, opt_t in (('y', buffers.targets), ('pos', buffers.positions)):
        if opt_t is not None and opt_t.numel() > 0:
            pad_1d = np.zeros((bsz, pad_c), dtype=np.float32)
            pad_1d[row_cand, col_cand] = opt_t.numpy()[src_fr]
            out[key] = torch.from_numpy(pad_1d)
    if buffers.prandom is not None:
        out['prand'] = torch.from_numpy(buffers.prandom.numpy()[feed_ids].copy())
    if pin_memory and torch.cuda.is_available():
        out = {key: (val.pin_memory() if torch.is_tensor(val) else val) for key, val in out.items()}
    out['src'] = src_fr
    return out


def gather_batch_fast(
    buffers: FastMmapBuffers,
    split_name: str,
    feed_ids: np.ndarray,
    ab_mode: str,
    hmax: int,
    pad_mult: int,
    use_cpp: bool,
    pin_memory: bool,
    need_src: bool = False,
    omp_threads: int = DEFAULT_OMP_THREADS,
) -> dict[str, Any]:
    """Assemble padded batch via C++17+OpenMP memmap extension (with transparent NumPy fallback)."""
    m_b = buffers.sizes.numpy()[feed_ids]
    h_b = np.minimum(buffers.hist_sizes.numpy()[feed_ids], hmax)
    pad_c, pad_h = compute_padded_dims(int(m_b.max()), int(h_b.max()), hmax, pad_mult)

    ext_mod = load_cpp_batch_ext() if use_cpp else None
    if ext_mod is None:
        return gather_batch_numpy_fast(buffers, split_name, feed_ids, ab_mode, pad_c, pad_h, hmax, pin_memory)

    fids_t = torch.from_numpy(np.ascontiguousarray(feed_ids, dtype=np.int64))
    ab_t = _select_ab_tensor(buffers, split_name, ab_mode)
    pop_t = _select_pop_tensor(buffers, split_name, ab_mode)
    out: dict[str, Any] = ext_mod.gather_batch_mmap_cpp(
        fids_t,
        buffers.cand_off,
        buffers.hist_off,
        buffers.sizes,
        buffers.hist_sizes,
        buffers.cand_f1,
        buffers.cand_f2,
        buffers.cand_f3,
        buffers.cand_f4,
        buffers.cand_f5,
        buffers.cand_emb,
        buffers.cand_cat,
        buffers.f5w if buffers.f5w is not None else buffers.empty_f16,
        ab_t,
        buffers.classic if buffers.classic is not None else buffers.empty_f16,
        buffers.ist if buffers.ist is not None else buffers.empty_f16,
        buffers.df_arr if buffers.df_arr is not None else buffers.empty_f16,
        buffers.sasha_cf if buffers.sasha_cf is not None else buffers.empty_f16,
        pop_t,
        buffers.sasha_x2 if buffers.sasha_x2 is not None else buffers.empty_i8,
        buffers.targets if buffers.targets is not None else buffers.empty_f32,
        buffers.positions if buffers.positions is not None else buffers.empty_f32,
        buffers.hist_emb,
        buffers.hist_cat,
        buffers.hist_et,
        buffers.hist_es,
        buffers.hist_item,
        buffers.user_emb,
        buffers.uid_zero,
        buffers.tfeat,
        buffers.prandom if buffers.prandom is not None else buffers.empty_f32,
        int(pad_c),
        int(pad_h),
        int(hmax),
        int(omp_threads),
        bool(pin_memory),
    )
    if need_src:
        col_cand = np.arange(int(m_b.sum())) - np.repeat(np.cumsum(m_b) - m_b, m_b)
        out['src'] = np.repeat(buffers.cand_off.numpy()[feed_ids], m_b) + col_cand
    return out


class PinnedCudaPrefetcher:
    """Pinned CPU worker pool + dedicated CUDA H2D stream overlapping data transfer with GPU compute."""

    def __init__(
        self,
        split: Any,
        batches: list[np.ndarray],
        ab_mode: str = 'train',
        workers: int = 3,
        depth: int = 6,
    ) -> None:
        self.split = split
        self.batches = batches
        self.ab_mode = ab_mode
        self.n_batches = len(batches)
        self.use_cuda = split.device.type == 'cuda' and torch.cuda.is_available()
        self.queue: queue.Queue[dict[str, Any] | None] = queue.Queue(depth)
        self.lock = threading.Lock()
        self.cursor = 0
        self.threads = [threading.Thread(target=self._worker, daemon=True) for _ in range(max(workers, 1))]
        for thread in self.threads:
            thread.start()

    def _worker(self) -> None:
        while True:
            with self.lock:
                idx = self.cursor
                self.cursor += 1
            if idx >= self.n_batches:
                self.queue.put(None)
                return
            self.queue.put(self.split.make_batch(self.batches[idx], ab_mode=self.ab_mode, pin_memory=self.use_cuda))

    def _raw_iter(self) -> Iterator[dict[str, Any]]:
        done = 0
        while done < len(self.threads):
            item = self.queue.get()
            if item is None:
                done += 1
                continue
            yield item

    def __iter__(self) -> Iterator[dict[str, Any]]:
        raw_it = self._raw_iter()
        if not self.use_cuda:
            for raw_batch in raw_it:
                yield self.split.to_device(raw_batch)
            return

        stream = torch.cuda.Stream(device=self.split.device)  # type: ignore[no-untyped-call]
        first_raw = next(raw_it, None)
        if first_raw is None:
            return
        with torch.cuda.stream(stream):
            current_gpu = self.split.to_device(first_raw)

        for next_raw in raw_it:
            compute_stream = torch.cuda.current_stream(self.split.device)
            compute_stream.wait_stream(stream)
            for val in current_gpu.values():
                if torch.is_tensor(val) and val.is_cuda:
                    val.record_stream(compute_stream)
            ready_batch = current_gpu
            with torch.cuda.stream(stream):
                current_gpu = self.split.to_device(next_raw)
            yield ready_batch

        compute_stream = torch.cuda.current_stream(self.split.device)
        compute_stream.wait_stream(stream)
        for val in current_gpu.values():
            if torch.is_tensor(val) and val.is_cuda:
                val.record_stream(compute_stream)
        yield current_gpu
