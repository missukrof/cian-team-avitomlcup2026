"""Batch throughput of the training DataLoader (seed128 settings), CPU only, no GPU."""

import json, sys, time, torch, numpy as np

sys.path.insert(0, "work/avito_claude")
import train_nn_v10 as T

c = json.load(open("work/avito_claude/runs/seed128_pre1_nce3/config.json"))
print(
    "micro",
    c["micro"],
    "accum",
    c.get("accum"),
    "maxc",
    c["maxc"],
    "workers",
    c["workers"],
    "ssl_every",
    c.get("ssl_every"),
    flush=True,
)
tr = T.Split("train", True)
tr.st = np.load(f"{T.PACK}/train/c_stats_lag.npy", mmap_mode="r")
for w in [0, 4]:
    dl = torch.utils.data.DataLoader(
        T.Batches(tr, c["micro"], c["maxc"], 1, True),
        batch_size=None,
        num_workers=w,
        pin_memory=False,
        prefetch_factor=4 if w else None,
    )
    it = iter(dl)
    for _ in range(10):
        next(it)
    t = time.time()
    n = 200
    for _ in range(n):
        next(it)
    print(f"workers {w}: {n / (time.time() - t) * 60:.0f} batches/min", flush=True)
