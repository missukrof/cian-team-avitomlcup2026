"""Pack classic41 (cf[16] + covis2[8] + prev2t[14] + multigap[3], 0% ist2c) in ranker row order."""

from __future__ import annotations

import argparse
import gc
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np


LOGGER = logging.getLogger(__name__)
FRESH_DATA = Path(os.environ.get("AVITO_FRESH_ROOT", "work/fresh_1113/data"))
FRESH7_MG = (
    Path(os.environ.get("AVITO_FRESH7_ROOT", "work/fresh7_1120/data"))
    / "matching/multigap"
)
K3_FEAT_DIR = Path(
    os.environ.get("AVITO_K3_FEAT_ROOT", "work/fresh12_1126/c46a/feat_k3")
)
CACHE_DIR = Path(os.environ.get("AVITO_ZERO_CACHE", "work/fresh12_1126/zero_v3/cache"))
N_CLASSIC_COLS = 41


def _clean_f16(arr: np.ndarray) -> np.ndarray:
    clean = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(clean, -50.0, 50.0).astype(np.float16)


def _invert_fr_to_hv(fr_to_hv: np.ndarray) -> np.ndarray:
    hv_to_fr = np.empty(len(fr_to_hv), dtype=np.int64)
    hv_to_fr[fr_to_hv] = np.arange(len(fr_to_hv), dtype=np.int64)
    return hv_to_fr


def pack_split(split_name: str, use_k3: bool) -> None:
    """Pack cf[16] + covis2[8] + prev2t[14] + multigap[3] -> float16[N, 41] in ranker order."""
    tag = f"{split_name}_k3" if use_k3 else split_name
    out_path = CACHE_DIR / f"{tag}_classic41_hv.npy"
    if out_path.exists():
        LOGGER.info("Reusing existing %s", out_path.name)
        return

    started = time.time()
    cf_path = (
        K3_FEAT_DIR / f"{split_name}_cf_k3.npy"
        if use_k3
        else FRESH_DATA / f"feat/{split_name}_cf.npy"
    )
    cv_path = (
        K3_FEAT_DIR / f"{split_name}_covis2_k3.npy"
        if use_k3
        else FRESH_DATA / f"feat/{split_name}_covis2.npy"
    )
    p2_path = FRESH_DATA / f"feat/{split_name}_prev2t.npy"
    mg_path = FRESH7_MG / f"{split_name}.npy"

    cf_mm = np.load(cf_path, mmap_mode="r")
    cv_mm = np.load(cv_path, mmap_mode="r")
    p2_mm = np.load(p2_path, mmap_mode="r")
    mg_mm = np.load(mg_path, mmap_mode="r")
    n_rows = cf_mm.shape[0]

    if split_name == "train":
        hv_to_fr = np.load(CACHE_DIR / "train_hv_to_fr.npy", mmap_mode="r")
        tmp_fr = CACHE_DIR / "_tmp_train_classic41_fr.npy"
        fr_mm = np.lib.format.open_memmap(
            tmp_fr, mode="w+", dtype=np.float16, shape=(n_rows, N_CLASSIC_COLS)
        )
        for start in range(0, n_rows, 15_000_000):
            end = min(n_rows, start + 15_000_000)
            fr_mm[start:end, 0:16] = _clean_f16(cf_mm[start:end, :16])
            fr_mm[start:end, 16:24] = _clean_f16(cv_mm[start:end, :8])
            fr_mm[start:end, 24:38] = _clean_f16(p2_mm[start:end, :14])
            fr_mm[start:end, 38:41] = _clean_f16(mg_mm[start:end, :3])
        fr_mm.flush()

        out_mm = np.lib.format.open_memmap(
            out_path, mode="w+", dtype=np.float16, shape=(n_rows, N_CLASSIC_COLS)
        )
        for start in range(0, n_rows, 10_000_000):
            end = min(n_rows, start + 10_000_000)
            out_mm[start:end] = fr_mm[hv_to_fr[start:end]]
        out_mm.flush()
        del fr_mm
        tmp_fr.unlink(missing_ok=True)
    else:
        hv_to_fr = _invert_fr_to_hv(
            np.load(CACHE_DIR / f"{split_name}_fr_to_hv.npy").astype(np.int64)
        )
        fr_all = np.concatenate(
            [
                _clean_f16(cf_mm[:, :16]),
                _clean_f16(cv_mm[:, :8]),
                _clean_f16(p2_mm[:, :14]),
                _clean_f16(mg_mm[:, :3]),
            ],
            axis=1,
        )
        np.save(out_path, np.ascontiguousarray(fr_all[hv_to_fr], dtype=np.float16))
        del fr_all

    gc.collect()
    LOGGER.info(
        "Saved %s shape=(%d, %d) in %.1fs",
        out_path.name,
        n_rows,
        N_CLASSIC_COLS,
        time.time() - started,
    )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout
    )
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", default="val,val_k3,test,test_k3,train")
    args = parser.parse_args()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for spec in [s.strip() for s in args.splits.split(",") if s.strip()]:
        if spec.endswith("_k3"):
            pack_split(spec.removesuffix("_k3"), use_k3=True)
        else:
            pack_split(spec, use_k3=False)


if __name__ == "__main__":
    main()
