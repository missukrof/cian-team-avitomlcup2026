from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np

HEADROOM = 1.02
MIN_SPARE_BYTES = 1 << 30


def npz_size(arrays: dict[str, np.ndarray]) -> int:
    """Bytes an uncompressed npz of these arrays takes on disk (payload plus a small margin)."""
    return int(sum(np.asarray(a).nbytes for a in arrays.values()) * HEADROOM) + 4096 * len(arrays)


def check_free_space(directory: Path, need: int) -> None:
    free = shutil.disk_usage(directory).free
    if free < need + MIN_SPARE_BYTES:
        raise OSError(
            f'not enough disk space in {directory}: need {need / 2**30:.1f} GiB (+1 GiB spare), '
            f'free {free / 2**30:.1f} GiB - free space (e.g. `uv cache clean`, old artifacts) and rerun'
        )


def save_npz_atomic(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path = Path(path)
    if path.suffix != '.npz':
        raise ValueError(f'store files end with .npz, got {path.name}')
    check_free_space(path.parent, npz_size(arrays))
    tmp = path.with_name(path.stem + '.tmp.npz')
    try:
        np.savez(tmp, **arrays)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
