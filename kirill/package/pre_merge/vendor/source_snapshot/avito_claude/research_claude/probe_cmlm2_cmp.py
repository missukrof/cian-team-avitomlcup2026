"""09.11: set-MLM over candidates - probe_cmlm_c03 / c10 / probe_cmlm2_c10 (content-only mask) against probe_aux_ctrl (same recipe and seed), c1 snapshot, paired per-feed NDCG difference by halves and cold share."""

import json, os, sys, numpy as np

os.environ["OMP_NUM_THREADS"] = "4"
os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
from blend import RUNS
from train_nn import Split

va = Split("val")
nf = len(va)
y = np.asarray(va.a["c_y"]).astype(np.float64)
ts = np.asarray(va.a["timestamp"]).astype(np.int64)
fidr = np.repeat(np.arange(nf), va.n_cand)
pos_in = np.arange(len(y)) - va.c_off[fidr]
disc = 1.0 / np.log2(pos_in + 2.0)
npos = np.bincount(fidr, weights=y, minlength=nf)
cd = np.cumsum(1.0 / np.log2(np.arange(2, va.n_cand.max() + 2)))
idcg = np.where(npos > 0, cd[np.maximum(npos.astype(int) - 1, 0)], 1.0)


def ndcg(s):
    o = np.lexsort((y, -s, fidr))
    return np.where(
        npos > 0, np.bincount(fidr, weights=y[o] * disc, minlength=nf) / idcg, 1.0
    )


early = ts < np.median(ts)
cold = np.load("runs/_cold_val.npy").astype(bool)
cs = np.bincount(fidr, weights=cold, minlength=nf) / va.n_cand
base = ndcg(
    np.load(f"{RUNS}/probe_aux_ctrl/snapshots/c1/val_scores.npy").astype(np.float64)
)
OUT = {
    "ctrl": {
        "all": round(float(base.mean()), 6),
        "cold>=0.5": round(float(base[cs >= 0.5].mean()), 6),
        "n_cold_feeds": int((cs >= 0.5).sum()),
    }
}
for r in ["probe_cmlm_c03", "probe_cmlm_c10", "probe_cmlm2_c10"]:
    m = ndcg(np.load(f"{RUNS}/{r}/snapshots/c1/val_scores.npy").astype(np.float64))
    d = m - base
    OUT[r] = {
        "all": round(float(m.mean()), 6),
        "d": round(float(d.mean()), 6),
        "se": round(float(d.std() / np.sqrt(nf)), 6),
        "early": round(float(d[early].mean()), 6),
        "late": round(float(d[~early].mean()), 6),
        "cold>=0.5": round(float(d[cs >= 0.5].mean()), 6),
        "se_cold": round(float(d[cs >= 0.5].std() / np.sqrt((cs >= 0.5).sum())), 6),
        "cold<0.5": round(float(d[cs < 0.5].mean()), 6),
    }
print(json.dumps(OUT, ensure_ascii=False, indent=1))
json.dump(
    OUT, open("research_claude/probe_cmlm2_cmp.json", "w"), indent=1, ensure_ascii=False
)
