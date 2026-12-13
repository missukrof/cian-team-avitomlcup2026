#!/usr/bin/env python3
"""Build candidate-level transductive history popularity bins `{train,val,test}_hpop.npy`
(`uint8`, values `0..18`) for PairEdge-V4-Pro / KFEAT59 (`--hpop 1 --hpop_dir ./data/hpop`).

Counts exact item appearances across all user history sequences (`train + val + test` `h_item.npy`,
0% click/target usage) and maps candidate `c_item.npy` via the 19 Fibonacci thresholds:
  edges = [1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987, 1597, 2584, 4181, 6765]
  bin = searchsorted(edges, count, side="right")  # 0 if unseen in histories, else 1..18
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np

FIB_EDGES = np.array(
    [1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987, 1597, 2584, 4181, 6765],
    dtype=np.int32,
)


def build_cand_hpop(cup3_data_dir: Path, out_dir: Path, splits: tuple[str, ...] = ('train', 'val', 'test')) -> None:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    hs = [np.load(cup3_data_dir / sp / 'h_item.npy', mmap_mode='r') for sp in ('train', 'val', 'test')]
    mx = max(int(h[::97].max()) for h in hs) + 100_000
    for h in hs:
        # exact max check on tail & stride
        mx = max(mx, int(h[-100_000:].max()) + 10_000)
    cnt = np.zeros(mx, dtype=np.int32)
    for sp, h in zip(('train', 'val', 'test'), hs):
        n = len(h)
        for i in range(0, n, 25_000_000):
            ch = np.asarray(h[i : i + 25_000_000], dtype=np.int64)
            ch = ch[ch >= 0]
            if len(ch) == 0:
                continue
            ch_max = int(ch.max())
            if ch_max >= len(cnt):
                cnt = np.pad(cnt, (0, ch_max + 100_000 - len(cnt)))
            bc = np.bincount(ch)
            cnt[: len(bc)] += bc.astype(np.int32)
        print(f'  [hpop] counted {sp} h_item ({n:,}) in {time.time() - t0:.1f}s', flush=True)

    mx_len = len(cnt)
    for sp in splits:
        ci_path = cup3_data_dir / sp / 'c_item.npy'
        if not ci_path.exists():
            continue
        ci = np.load(ci_path, mmap_mode='r')
        out = np.zeros(len(ci), dtype=np.uint8)
        for i in range(0, len(ci), 25_000_000):
            ch = np.asarray(ci[i : i + 25_000_000], dtype=np.int64)
            ok = (ch >= 0) & (ch < mx_len)
            v = np.zeros(len(ch), dtype=np.int32)
            v[ok] = cnt[ch[ok]]
            out[i : i + 25_000_000] = np.searchsorted(FIB_EDGES, v, side='right').astype(np.uint8)
        np.save(out_dir / f'{sp}_hpop.npy', out)
        print(
            f'  [hpop] saved {sp}_hpop.npy shape={out.shape} mean_bin={out.mean():.2f} '
            f'>0={(out > 0).mean():.3f} ({time.time() - t0:.1f}s)',
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--cup3-data', type=Path, default=Path(os.environ.get('CUP3_DATA', './data/cup3')))
    ap.add_argument('--out-dir', type=Path, default=Path(os.environ.get('HPOP_DIR', './data/hpop')))
    ap.add_argument('--splits', default='train,val,test')
    args = ap.parse_args()
    splits = tuple(s.strip() for s in args.splits.split(',') if s.strip())
    build_cand_hpop(args.cup3_data, args.out_dir, splits=splits)


if __name__ == '__main__':
    main()
