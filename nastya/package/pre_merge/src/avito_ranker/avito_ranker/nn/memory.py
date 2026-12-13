from __future__ import annotations

import resource
import sys


def memory_report() -> str:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_gb = peak / 2**30 if sys.platform == 'darwin' else peak / 2**20
    out = f'peak RSS {peak_gb:.1f} GB'
    torch = sys.modules.get('torch')
    if torch is not None and torch.backends.mps.is_available():
        out += f', MPS driver {torch.mps.driver_allocated_memory() / 2**30:.1f} GB'
    return out
