"""Compare fine-tune variants: NDCG alone (no correction), by quartile of feed cold share, and the base blend with
replacement pairs.  python ft_compare.py run1 run2 ...   (missing runs are skipped)
"""

import os
import sys

import numpy as np

from blend import RUNS, combine, evaluate
from train_nn import Split

va = Split("val", stats=True)
nf = len(va)
fid = np.repeat(np.arange(nf), va.n_cand)
cold = (
    np.bincount(fid, weights=(np.asarray(va.st)[:, 0] == 0), minlength=nf) / va.n_cand
)
cq = np.digitize(cold, np.quantile(cold, [0.25, 0.5, 0.75]))
for r in sys.argv[1:]:
    p = f"{RUNS}/{r}/val_scores.npy"
    if not os.path.exists(p):
        print(f"{r:34s} missing")
        continue
    nd = evaluate(va, np.load(p).astype(np.float64))[1]
    print(
        f"{r:34s} all {nd.mean():.5f} | cold q "
        + " ".join(f"{nd[cq == k].mean():.5f}" for k in range(4)),
        flush=True,
    )
