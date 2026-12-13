"""Fast RAM pre-packing, JIT C++17+OpenMP batch gather, and CUDA-stream pinned prefetcher for Zero-V3."""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.utils.cpp_extension import load as load_cpp_extension


LOGGER = logging.getLogger(__name__)
CPP_BUILD_DIR = Path(
    os.environ.get(
        "AVITO_CPP_BUILD_DIR", str(Path(__file__).resolve().parent / "_cpp_ext")
    )
)
CHUNK_ROWS = 4_000_000
DEFAULT_OMP_THREADS = 8

_CPP_EXT_CACHE: dict[str, Any] = {"loaded": False, "module": None}


@dataclass
class FastRamBuffers:
    """Contiguous RAM arrays exposed as zero-copy CPU tensors for fast C++/NumPy batch gather."""

    cand_off: Tensor
    hist_off: Tensor
    sizes: Tensor
    hist_sizes: Tensor
    cand_f5: Tensor
    cand_emb: Tensor
    cand_cat: Tensor
    f5w: Tensor
    ab_train: Tensor | None
    ab_a: Tensor | None
    ab_b: Tensor | None
    classic: Tensor | None
    ist: Tensor | None
    df_arr: Tensor | None
    targets: Tensor | None
    positions: Tensor | None
    hist_emb: Tensor
    hist_packed: Tensor
    hist_item: Tensor
    user_emb: Tensor
    uid_zero: Tensor
    tfeat: Tensor
    prandom: Tensor | None
    empty_f16: Tensor
    empty_f32: Tensor


def load_cpp_batch_ext() -> Any | None:
    """Lazily JIT-compile fast_batch_ext.cpp with OpenMP; fall back to None if compiler is unavailable."""
    if _CPP_EXT_CACHE["loaded"]:
        return _CPP_EXT_CACHE["module"]
    _CPP_EXT_CACHE["loaded"] = True
    cpp_path = Path(__file__).resolve().parent / "fast_batch_ext.cpp"
    if not cpp_path.exists():
        LOGGER.warning(
            "fast_batch_ext.cpp not found at %s; using NumPy fast-RAM fallback",
            cpp_path,
        )
        return None
    try:
        CPP_BUILD_DIR.mkdir(parents=True, exist_ok=True)
        started = time.time()
        ext_mod = load_cpp_extension(
            name="fast_batch_ext",
            sources=[str(cpp_path)],
            build_directory=str(CPP_BUILD_DIR),
            extra_cflags=["-O3", "-fopenmp", "-march=native"],
            extra_ldflags=["-fopenmp"],
            verbose=False,
        )
    except Exception as exc:
        LOGGER.warning(
            "C++ fast_batch_ext unavailable (%s); falling back to NumPy RAM gather", exc
        )
        _CPP_EXT_CACHE["module"] = None
        return None
    else:
        _CPP_EXT_CACHE["module"] = ext_mod
        LOGGER.info(
            "Loaded C++17+OpenMP fast_batch_ext in %.1fs (cache=%s)",
            time.time() - started,
            CPP_BUILD_DIR,
        )
        return ext_mod


def _pack_cand_f5_ram(cand_f: list[np.ndarray], n_rows: int) -> np.ndarray:
    """Pack 5 separate candidate feature arrays into one contiguous [N, 5] float32 RAM array."""
    out = np.empty((n_rows, 5), dtype=np.float32)
    for start in range(0, n_rows, CHUNK_ROWS):
        end = min(n_rows, start + CHUNK_ROWS)
        for col_idx, arr in enumerate(cand_f):
            out[start:end, col_idx] = arr[start:end]
    return out


def _pack_hist_packed_ram(
    hist_cat: np.ndarray, hist_et: np.ndarray, hist_es: np.ndarray
) -> np.ndarray:
    """Pack (h_cat, h_etype, h_esrc) into one contiguous [N_h] int32 RAM array."""
    n_hist = len(hist_cat)
    out = np.empty(n_hist, dtype=np.int32)
    for start in range(0, n_hist, CHUNK_ROWS):
        end = min(n_hist, start + CHUNK_ROWS)
        out[start:end] = (
            hist_cat[start:end].astype(np.int32)
            | (hist_et[start:end].astype(np.int32) << 8)
            | (hist_es[start:end].astype(np.int32) << 16)
        )
    return out


def _reorder_hv_to_fr_f16(
    src_hv: np.ndarray,
    hv_to_fr: np.ndarray,
    keep_cols: np.ndarray | None = None,
) -> np.ndarray:
    """Sequentially stream a hv-ordered array into a contiguous fr-ordered float16 RAM array."""
    n_rows = len(hv_to_fr)
    width = len(keep_cols) if keep_cols is not None else int(src_hv.shape[1])
    out = np.empty((n_rows, width), dtype=np.float16)
    for start in range(0, n_rows, CHUNK_ROWS):
        end = min(n_rows, start + CHUNK_ROWS)
        chunk = src_hv[start:end]
        if keep_cols is not None:
            chunk = chunk[:, keep_cols]
        out[hv_to_fr[start:end]] = chunk
    return out


def _as_contig_tensor(
    arr: np.ndarray | None, dtype: np.dtype[Any] | None = None
) -> Tensor | None:
    """Convert optional NumPy array to a contiguous RAM-backed CPU tensor."""
    if arr is None:
        return None
    contig = (
        np.ascontiguousarray(arr, dtype=dtype)
        if dtype is not None
        else np.ascontiguousarray(arr)
    )
    return torch.from_numpy(contig)


def _tensor_nbytes(tensor: Tensor | None) -> int:
    return int(tensor.numel() * tensor.element_size()) if tensor is not None else 0


def prepare_fast_ram_buffers(
    split_name: str,
    n_rows: int,
    cand_off: np.ndarray,
    hist_off: np.ndarray,
    sizes: np.ndarray,
    hist_sizes: np.ndarray,
    cand_f: list[np.ndarray],
    cand_emb: np.ndarray,
    cand_cat: np.ndarray,
    f5w: np.ndarray,
    hist_emb: np.ndarray,
    hist_cat: np.ndarray,
    hist_et: np.ndarray,
    hist_es: np.ndarray,
    hist_item: np.ndarray,
    user_emb: np.ndarray,
    user_ids: np.ndarray,
    tfeat: np.ndarray,
    ab_cols: np.ndarray,
    hv_to_fr: np.ndarray | None,
    ab_train: np.ndarray | None,
    ab_a: np.ndarray | None,
    ab_b: np.ndarray | None,
    classic: np.ndarray | None,
    ist: np.ndarray | None,
    df_arr: np.ndarray | None,
    targets: np.ndarray | None,
    positions: np.ndarray | None,
    prandom: np.ndarray | None,
) -> FastRamBuffers:
    """Pre-pack split arrays into contiguous RAM tensors (fr-aligned ab23/classic, packed hist, f5w)."""
    started = time.time()
    cand_f5_t = torch.from_numpy(_pack_cand_f5_ram(cand_f, n_rows))
    hist_packed_t = torch.from_numpy(_pack_hist_packed_ram(hist_cat, hist_et, hist_es))

    ab_train_t: Tensor | None = None
    cls_t: Tensor | None = None
    if split_name == "train":
        if ab_train is not None and hv_to_fr is not None:
            ab_train_t = torch.from_numpy(
                _reorder_hv_to_fr_f16(ab_train, hv_to_fr, keep_cols=ab_cols)
            )
        if classic is not None and hv_to_fr is not None:
            cls_t = torch.from_numpy(
                _reorder_hv_to_fr_f16(classic, hv_to_fr, keep_cols=None)
            )
    else:
        cls_t = _as_contig_tensor(classic, np.dtype(np.float16))

    buffers = FastRamBuffers(
        cand_off=torch.from_numpy(np.ascontiguousarray(cand_off, dtype=np.int64)),
        hist_off=torch.from_numpy(np.ascontiguousarray(hist_off, dtype=np.int64)),
        sizes=torch.from_numpy(np.ascontiguousarray(sizes, dtype=np.int64)),
        hist_sizes=torch.from_numpy(np.ascontiguousarray(hist_sizes, dtype=np.int64)),
        cand_f5=cand_f5_t,
        cand_emb=torch.from_numpy(np.ascontiguousarray(cand_emb)),
        cand_cat=torch.from_numpy(np.ascontiguousarray(cand_cat)),
        f5w=torch.from_numpy(np.ascontiguousarray(f5w, dtype=np.float16)),
        ab_train=ab_train_t,
        ab_a=_as_contig_tensor(ab_a, np.dtype(np.float16)),
        ab_b=_as_contig_tensor(ab_b, np.dtype(np.float16)),
        classic=cls_t,
        ist=_as_contig_tensor(ist, np.dtype(np.float16)),
        df_arr=_as_contig_tensor(df_arr, np.dtype(np.float16)),
        targets=_as_contig_tensor(targets),
        positions=_as_contig_tensor(positions),
        hist_emb=torch.from_numpy(np.ascontiguousarray(hist_emb)),
        hist_packed=hist_packed_t,
        hist_item=torch.from_numpy(np.ascontiguousarray(hist_item)),
        user_emb=torch.from_numpy(np.ascontiguousarray(user_emb, dtype=np.float32)),
        uid_zero=torch.from_numpy(
            np.ascontiguousarray((user_ids == 0).astype(np.float32))
        ),
        tfeat=torch.from_numpy(np.ascontiguousarray(tfeat, dtype=np.float32)),
        prandom=_as_contig_tensor(prandom, np.dtype(np.float32)),
        empty_f16=torch.empty(0, dtype=torch.float16),
        empty_f32=torch.empty(0, dtype=torch.float32),
    )
    total_gb = (
        sum(
            _tensor_nbytes(tensor)
            for tensor in (
                buffers.cand_f5,
                buffers.cand_emb,
                buffers.cand_cat,
                buffers.f5w,
                buffers.ab_train,
                buffers.ab_a,
                buffers.ab_b,
                buffers.classic,
                buffers.ist,
                buffers.df_arr,
                buffers.targets,
                buffers.positions,
                buffers.hist_emb,
                buffers.hist_packed,
                buffers.hist_item,
                buffers.user_emb,
            )
        )
        / 1e9
    )
    LOGGER.info(
        "FAST-RAM pre-packed split=%s: %.2f GB in %.1fs",
        split_name,
        total_gb,
        time.time() - started,
    )
    return buffers


def compute_padded_dims(
    max_c: int, max_h: int, hmax: int, pad_mult: int
) -> tuple[int, int]:
    """Round candidate and history batch lengths up to multiples of pad_mult (capped at hmax for history)."""
    safe_h = max(max_h, 1)
    if pad_mult <= 1:
        return max_c, safe_h
    pad_c = ((max_c + pad_mult - 1) // pad_mult) * pad_mult
    pad_h = min(hmax, ((safe_h + pad_mult - 1) // pad_mult) * pad_mult)
    return pad_c, max(pad_h, 1)


def _select_ab_tensor(buffers: FastRamBuffers, split_name: str, ab_mode: str) -> Tensor:
    if split_name == "train":
        return buffers.ab_train if buffers.ab_train is not None else buffers.empty_f16
    selected = buffers.ab_a if ab_mode == "A" else buffers.ab_b
    return selected if selected is not None else buffers.empty_f16


def _pack_optional_numpy_fields(
    out: dict[str, Any],
    buffers: FastRamBuffers,
    split_name: str,
    feed_ids: np.ndarray,
    ab_mode: str,
    row_cand: np.ndarray,
    col_cand: np.ndarray,
    src_fr: np.ndarray,
    bsz: int,
    pad_c: int,
) -> None:
    """Populate optional ab23/classic/ist/df/y/pos/prand tensors in the NumPy fast-RAM fallback."""
    ab_t = _select_ab_tensor(buffers, split_name, ab_mode)
    if ab_t.numel() > 0:
        ab_src = ab_t.numpy()
        ab_pad = np.zeros((bsz, pad_c, ab_src.shape[1]), dtype=np.float16)
        ab_pad[row_cand, col_cand] = ab_src[src_fr]
        out["ab_raw"] = torch.from_numpy(ab_pad)
    for key, opt_t in (
        ("classic_raw", buffers.classic),
        ("ist_raw", buffers.ist),
        ("df_raw", buffers.df_arr),
    ):
        if opt_t is not None and opt_t.numel() > 0:
            src_np = opt_t.numpy()
            pad_np = np.zeros((bsz, pad_c, src_np.shape[1]), dtype=np.float16)
            pad_np[row_cand, col_cand] = src_np[src_fr]
            out[key] = torch.from_numpy(pad_np)
    for key, opt_t in (("y", buffers.targets), ("pos", buffers.positions)):
        if opt_t is not None and opt_t.numel() > 0:
            pad_1d = np.zeros((bsz, pad_c), dtype=np.float32)
            pad_1d[row_cand, col_cand] = opt_t.numpy()[src_fr]
            out[key] = torch.from_numpy(pad_1d)
    if buffers.prandom is not None:
        out["prand"] = torch.from_numpy(buffers.prandom.numpy()[feed_ids].copy())


def gather_batch_numpy_fast(
    buffers: FastRamBuffers,
    split_name: str,
    feed_ids: np.ndarray,
    ab_mode: str,
    pad_c: int,
    pad_h: int,
    hmax: int,
    pin_memory: bool,
) -> dict[str, Any]:
    """Vectorized NumPy fallback operating on pre-packed FastRamBuffers without hv indirection."""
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
    cf_pad[row_cand, col_cand] = buffers.cand_f5.numpy()[src_fr]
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
        hx_pad[row_hist, col_hist] = buffers.hist_packed.numpy()[src_h]
        hm_pad[row_hist, col_hist] = True
        hi_pad[row_hist, col_hist] = buffers.hist_item.numpy()[src_h]

    f5_src = buffers.f5w.numpy()
    f5_pad = np.zeros((bsz, pad_c, f5_src.shape[1]), dtype=np.float16)
    f5_pad[row_cand, col_cand] = f5_src[src_fr]

    out: dict[str, Any] = {
        "cf": torch.from_numpy(cf_pad),
        "ce": torch.from_numpy(ce_pad),
        "cat": torch.from_numpy(cat_pad),
        "cm": torch.from_numpy(cm_pad),
        "he": torch.from_numpy(he_pad),
        "hx": torch.from_numpy(hx_pad),
        "hm": torch.from_numpy(hm_pad),
        "hi": torch.from_numpy(hi_pad),
        "ue": torch.from_numpy(buffers.user_emb.numpy()[feed_ids].copy()),
        "uid_zero": torch.from_numpy(buffers.uid_zero.numpy()[feed_ids].copy()),
        "Mb": torch.from_numpy(m_b.astype(np.float32)),
        "Hb": torch.from_numpy(hist_sizes_np[feed_ids].astype(np.float32)),
        "tfeat": torch.from_numpy(buffers.tfeat.numpy()[feed_ids].copy()),
        "f5_raw": torch.from_numpy(f5_pad),
    }
    _pack_optional_numpy_fields(
        out,
        buffers,
        split_name,
        feed_ids,
        ab_mode,
        row_cand,
        col_cand,
        src_fr,
        bsz,
        pad_c,
    )
    if pin_memory and torch.cuda.is_available():
        out = {
            key: (val.pin_memory() if torch.is_tensor(val) else val)
            for key, val in out.items()
        }
    out["src"] = src_fr
    return out


def gather_batch_fast(
    buffers: FastRamBuffers,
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
    """Assemble padded batch via C++17+OpenMP extension (with transparent NumPy RAM fallback)."""
    m_b = buffers.sizes.numpy()[feed_ids]
    h_b = np.minimum(buffers.hist_sizes.numpy()[feed_ids], hmax)
    pad_c, pad_h = compute_padded_dims(int(m_b.max()), int(h_b.max()), hmax, pad_mult)

    ext_mod = load_cpp_batch_ext() if use_cpp else None
    if ext_mod is None:
        return gather_batch_numpy_fast(
            buffers, split_name, feed_ids, ab_mode, pad_c, pad_h, hmax, pin_memory
        )

    fids_t = torch.from_numpy(np.ascontiguousarray(feed_ids, dtype=np.int64))
    ab_t = _select_ab_tensor(buffers, split_name, ab_mode)
    out: dict[str, Any] = ext_mod.gather_batch_cpp(
        fids_t,
        buffers.cand_off,
        buffers.hist_off,
        buffers.sizes,
        buffers.hist_sizes,
        buffers.cand_f5,
        buffers.cand_emb,
        buffers.cand_cat,
        buffers.f5w,
        ab_t,
        buffers.classic if buffers.classic is not None else buffers.empty_f16,
        buffers.ist if buffers.ist is not None else buffers.empty_f16,
        buffers.df_arr if buffers.df_arr is not None else buffers.empty_f16,
        buffers.targets if buffers.targets is not None else buffers.empty_f32,
        buffers.positions if buffers.positions is not None else buffers.empty_f32,
        buffers.hist_emb,
        buffers.hist_packed,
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
        out["src"] = np.repeat(buffers.cand_off.numpy()[feed_ids], m_b) + col_cand
    return out


class PinnedCudaPrefetcher:
    """Pinned CPU worker pool + dedicated CUDA H2D stream overlapping data transfer with GPU compute."""

    def __init__(
        self,
        split: Any,
        batches: list[np.ndarray],
        ab_mode: str = "train",
        workers: int = 4,
        depth: int = 8,
    ) -> None:
        self.split = split
        self.batches = batches
        self.ab_mode = ab_mode
        self.n_batches = len(batches)
        self.use_cuda = split.device.type == "cuda" and torch.cuda.is_available()
        self.queue: queue.Queue[dict[str, Any] | None] = queue.Queue(depth)
        self.lock = threading.Lock()
        self.cursor = 0
        self.threads = [
            threading.Thread(target=self._worker, daemon=True)
            for _ in range(max(workers, 1))
        ]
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
            self.queue.put(
                self.split.make_batch(
                    self.batches[idx], ab_mode=self.ab_mode, pin_memory=self.use_cuda
                )
            )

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
