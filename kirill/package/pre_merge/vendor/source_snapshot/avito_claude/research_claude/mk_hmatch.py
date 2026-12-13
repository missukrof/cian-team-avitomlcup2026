"""Horizon-matched OOF: for each val feed pick one future-horizon version (val_scores_h{H}) with test's horizon distribution; writes runs/hm_<run>/."""

import json, os, sys

sys.path.insert(0, os.path.expanduser("~/avito_claude"))
os.chdir(os.path.expanduser("~/avito_claude"))
import numpy as np
from train_nn_v10 import RUNS, Split

HS = [1, 3, 6, 12, 24, 48, 72]
va = Split("val", False)
nc = np.asarray(va.n_cand)
probs = None
for run in sys.argv[1:]:
    out = f"{RUNS}/hm_{run}"
    if os.path.exists(out):
        print("skip", run)
        continue
    if probs is None:
        probs = np.array(
            json.load(open(f"{RUNS}/fut2mix_m30c3_s0/result.json"))["probs"][: len(HS)]
        )
        probs = probs / probs.sum()
        ver = np.random.default_rng(12345).choice(len(HS), size=len(nc), p=probs)
        rv = np.repeat(ver, nc)
    S = np.stack([np.load(f"{RUNS}/{run}/val_scores_h{h}.npy") for h in HS])
    assert S.shape[1] == len(rv), (S.shape, len(rv))
    os.makedirs(out)
    np.save(f"{out}/val_scores.npy", S[rv, np.arange(len(rv))])
    os.symlink(f"{RUNS}/{run}/test_scores.npy", f"{out}/test_scores.npy")
    print("wrote", out, flush=True)
