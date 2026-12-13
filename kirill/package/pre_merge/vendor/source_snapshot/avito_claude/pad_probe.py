"""Share of padding in training batches (history and candidates), seed128 settings."""

import json, sys, numpy as np

sys.path.insert(0, "work/avito_claude")
import train_nn_v10 as T

c = json.load(open("work/avito_claude/runs/seed128_pre1_nce3/config.json"))
tr = T.Split("train", True)
tr.st = np.load(f"{T.PACK}/train/c_stats_lag.npy", mmap_mode="r")
it = iter(T.Batches(tr, c["micro"], c["maxc"], 1, True))
H = Hr = C = Cr = 0
for _ in range(300):
    b = next(it)
    hm, cm = b["h_mask"].numpy(), b["c_mask"].numpy()
    H += hm.size
    Hr += hm.sum()
    C += cm.size
    Cr += cm.sum()
print("h shape", hm.shape, "c shape", cm.shape)
print(
    f"history real {Hr / H:.3f}  candidates real {Cr / C:.3f}  tokens real {(Hr + Cr) / (H + C):.3f}  attn-pairs real ~{((Hr + Cr) / (H + C)) ** 2:.3f}"
)
