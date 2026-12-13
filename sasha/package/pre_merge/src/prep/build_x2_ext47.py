#!/usr/bin/env python3
"""Build 47-col Stage-2 X2_EXT47 matrix for F7L1x3 (Lever-1 warm-start: zero-init x2in 37 -> 47):
  - Cols 0..36: original X2(37) features (supports both quantized int8 / 25.0 and float16 from p72_x2_prep.py)
  - Cols 37..46: 10 zero-drift contextual baseline anomaly cols [0..9] from fnew_fast.cpp
Outputs float16 arrays in $CUP3_X2_EXT47/{train_x2_d1113,val_x2,test_x2,train_feeds_d1113}.npy
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np


def _load_x2_split(x2_dir: Path, split: str) -> np.ndarray:
    p_i8 = x2_dir / f'{split}_x2_i8.npy'
    if p_i8.exists():
        return np.load(p_i8)
    return np.load(x2_dir / f'{split}_x2.npy')


def _to_f32_x2(arr: np.ndarray) -> np.ndarray:
    a = arr.astype(np.float32)
    return (a / 25.0) if arr.dtype == np.int8 else a


def main() -> None:
    t0 = time.time()
    here = Path(__file__).resolve().parent
    data_dir = Path(os.environ.get('CUP3_DATA', './data/cup3'))
    x2_dir = Path(os.environ.get('CUP3_X2', './data/x2_37'))
    out_dir = Path(os.environ.get('CUP3_X2_EXT47', './data/x2_ext_47'))
    out_dir.mkdir(parents=True, exist_ok=True)

    d1113_feeds = x2_dir / 'train_feeds_d1113.npy'
    if not d1113_feeds.exists():
        ts = np.load(data_dir / 'train/ts.npy')
        tfe_arr = np.flatnonzero(ts >= 1789592448).astype(np.int64)
        d1113_feeds = out_dir / 'train_feeds_d1113.npy'
        np.save(d1113_feeds, tfe_arr)
    else:
        shutil.copy2(d1113_feeds, out_dir / 'train_feeds_d1113.npy')

    with tempfile.TemporaryDirectory(dir=str(out_dir)) as tmpd:
        tmp = Path(tmpd)
        cpp_src = here / 'fnew_fast.cpp'
        bin_cpp = tmp / 'fnew_fast'
        print(f'[x2_ext47] Compiling {cpp_src.name} ...', flush=True)
        subprocess.check_call(['g++', '-O3', '-std=c++17', '-fopenmp', str(cpp_src), '-o', str(bin_cpp)])
        env = os.environ.copy()
        env.setdefault('OMP_NUM_THREADS', str(min(16, os.cpu_count() or 8)))
        print('[x2_ext47] Running fnew_fast C++17 OpenMP ...', flush=True)
        subprocess.check_call([str(bin_cpp), str(data_dir), str(d1113_feeds), str(tmp)], env=env)

        va_x2 = _load_x2_split(x2_dir, 'val')
        te_x2 = _load_x2_split(x2_dir, 'test')
        tfe = np.load(out_dir / 'train_feeds_d1113.npy').astype(np.int64)
        tr_clen = np.load(data_dir / 'train/c_len.npy')
        tr_off = np.r_[0, np.cumsum(tr_clen, dtype=np.int64)]
        st, ln = tr_off[tfe], tr_clen[tfe]
        n_rows = int(ln.sum())

        c_va = np.memmap(tmp / 'val_c26.f32', dtype=np.float32, mode='r', shape=(len(va_x2), 26))
        c_te = np.memmap(tmp / 'test_c26.f32', dtype=np.float32, mode='r', shape=(len(te_x2), 26))
        c_tr = np.memmap(tmp / 'd1113_c26.f32', dtype=np.float32, mode='r', shape=(n_rows, 26))

        sub10 = np.array(c_tr[::15, :10], dtype=np.float32)
        mu = sub10.mean(axis=0).astype(np.float32)
        sd = np.maximum(sub10.std(axis=0), 1e-4).astype(np.float32)

        def pack10(x2_raw: np.ndarray, c10_raw: np.ndarray) -> np.ndarray:
            a = _to_f32_x2(x2_raw)
            b = np.clip((c10_raw.astype(np.float32) - mu) / sd, -5.0, 5.0)
            return np.nan_to_num(np.concatenate([a, b], axis=1), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float16)

        np.save(out_dir / 'val_x2.npy', pack10(va_x2, c_va[:, :10]))
        np.save(out_dir / 'test_x2.npy', pack10(te_x2, c_te[:, :10]))

        out_mm = np.lib.format.open_memmap(
            out_dir / 'train_x2_d1113.npy', mode='w+', dtype=np.float16, shape=(n_rows, 47)
        )
        tr_x2_d = x2_dir / 'train_x2_d1113.npy'
        if tr_x2_d.exists():
            tr_x2_mm = np.load(tr_x2_d, mmap_mode='r')
            for s in range(0, n_rows, 5_000_000):
                e = min(n_rows, s + 5_000_000)
                out_mm[s:e] = pack10(tr_x2_mm[s:e], np.asarray(c_tr[s:e, :10], dtype=np.float32))
        else:
            tr_x2_all = np.load(x2_dir / 'train_x2_all_i8.npy', mmap_mode='r')
            cur = 0
            for fs in range(0, len(tfe), 100_000):
                fe = min(fs + 100_000, len(tfe))
                r_idx = np.concatenate(
                    [np.arange(s_i, s_i + l_i, dtype=np.int64) for s_i, l_i in zip(st[fs:fe], ln[fs:fe])]
                )
                n = len(r_idx)
                out_mm[cur : cur + n] = pack10(tr_x2_all[r_idx], c_tr[cur : cur + n, :10])
                cur += n
            assert cur == n_rows
        out_mm.flush()
        del out_mm, c_va, c_te, c_tr

    print(f'[x2_ext47] Built {out_dir} ({n_rows:,} x 47) in {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
