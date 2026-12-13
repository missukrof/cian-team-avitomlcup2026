from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys

from . import common as C


def ram_gb() -> tuple[float, float]:
    """(total, available) GB; available falls back to total where /proc/meminfo is absent (macOS)"""
    total = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 2**30
    avail = total
    try:
        with open('/proc/meminfo') as f:
            info = {line.split(':')[0]: int(line.split()[1]) for line in f}
        avail = info.get('MemAvailable', info['MemFree']) / 2**20
    except OSError:
        pass
    return total, avail


def disk_gb(path) -> float:
    p = path
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free / 2**30


def driver_cuda() -> str | None:
    try:
        out = subprocess.run(['nvidia-smi'], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r'CUDA Version:\s*([0-9.]+)', out)
    return m.group(1) if m else None


def check(need_cuda: bool = False, expect: str = '512,64,64') -> dict:
    import numpy, polars, torch

    problems = []
    print(
        f'python {sys.version.split()[0]}, torch {torch.__version__}, numpy {numpy.__version__}, polars {polars.__version__}'
    )
    print(f'paths: data {C.DATA} | stores {C.STORE} | artifacts {C.ART}')
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f'GPU {p.name}, {p.total_memory / 2**30:.0f} GB, compute {p.major}.{p.minor}')
    elif torch.backends.mps.is_available():
        print('GPU: Apple MPS')
    else:
        print('GPU: none')
    drv = driver_cuda()
    if drv and not torch.cuda.is_available():
        problems.append(
            f'nvidia-smi: the driver supports CUDA {drv}, but torch {torch.__version__} is built for CUDA {torch.version.cuda} '
            f'and cannot use the GPU — rebuild the environment: scripts/setup_env.sh'
        )
    elif need_cuda and not torch.cuda.is_available():
        problems.append('no CUDA device visible to torch (no GPU / no driver)')
    for split, n in zip(('train', 'val', 'test'), map(int, expect.split(','))):
        k = len(C.impression_files(split))
        e = C.DATA / split / 'item_embeddings'
        ok = (e / 'data.meta').exists() and (e / 'data.memmap').exists()
        shape = json.loads((e / 'data.meta').read_text())['shape'] if ok else None
        print(f'{split}: {k} parquet files (expected {n}), embeddings {shape if ok else "MISSING"}')
        if k != n or not ok:
            problems.append(f'data of {split} incomplete')
    if not (C.DATA / 'sample_submission.parquet').exists():
        problems.append('sample_submission.parquet missing')
    total, avail = ram_gb()
    free = disk_gb(C.STORE)
    print(f'RAM {total:.0f} GB (available {avail:.0f}), free disk at stores {free:.0f} GB, {os.cpu_count()} CPUs')
    for msg in problems:
        print('PROBLEM:', msg)
    return {'ok': not problems, 'ram_total': total, 'ram_avail': avail, 'disk_free': free, 'problems': problems}
