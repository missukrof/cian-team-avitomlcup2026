"""Honest leak4 adjustment on val: leak4_A applied to futX_val_h* with per-feed horizon drawn from test's horizon distribution (same draw as mk_hmatch.py). Writes research_claude/adj/leak4hm_*; leak4_* linked from research_fable (read-only)."""

import json, os, sys

sys.path.insert(0, os.path.expanduser("~/avito_claude"))
os.chdir(os.path.expanduser("~/avito_claude"))
import numpy as np, lightgbm as lgb
from train_nn_v10 import RUNS, Split

HS = [1, 3, 6, 12, 24, 48, 72]
D = "research_claude/adj"
os.makedirs(D, exist_ok=True)
for f in ["adj_val", "adj_test", "X_val", "hasfut_test"]:
    for V in ["leak3", "leak4"]:
        p = f"{D}/{V}_{f}.npy"
        if not os.path.exists(p):
            os.symlink(os.path.abspath(f"research_fable/{V}_{f}.npy"), p)
mA = lgb.Booster(model_file="research_fable/leak4_A.txt")
Xf = np.load("research_claude/futX_val.npy")
chk = mA.predict(Xf[:200000], raw_score=True, num_threads=16)
ref = np.load("research_fable/leak4_adj_val.npy")[:200000]
print("check max abs diff", float(np.abs(chk - ref).max()), flush=True)
va = Split("val", False)
nc = np.asarray(va.n_cand)
probs = np.array(
    json.load(open(f"{RUNS}/fut2mix_m30c3_s0/result.json"))["probs"][: len(HS)]
)
probs = probs / probs.sum()
rv = np.repeat(np.random.default_rng(12345).choice(len(HS), size=len(nc), p=probs), nc)
X = np.empty_like(Xf)
for v, h in enumerate(HS):
    m = rv == v
    X[m] = np.load(f"research_claude/futX_val_h{h}.npy", mmap_mode="r")[m]
adj = mA.predict(X, raw_score=True, num_threads=16)
np.save(f"{D}/leak4hm_adj_val.npy", adj.astype(np.float32))
np.save(f"{D}/leak4hm_X_val.npy", X)
for f in ["adj_test", "hasfut_test"]:
    p = f"{D}/leak4hm_{f}.npy"
    if not os.path.exists(p):
        os.symlink(os.path.abspath(f"research_fable/leak4_{f}.npy"), p)
hv = lambda Z: np.isfinite(Z[:, 5]) | (Z[:, 21] > 0) | (Z[:, 22] > 0)
print(
    "cover full",
    float(hv(Xf).mean()),
    "cover hm",
    float(hv(X).mean()),
    "adj std full",
    float(ref.std()),
    "hm",
    float(adj.std()),
    flush=True,
)
