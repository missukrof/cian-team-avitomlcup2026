"""06.11: honest weight search for the blend with the new lines (m24c1/c2, m28c2/c3) and the f5 correction:
coordinate ascent of integer weights 0..6 on one half of val (by feed time), score on the other half, both directions;
f5 lifts for the scoring half come from the fitting half. research_fable/wopt.{log,json}. CPU, 2 threads, read-only."""

import json, os, sys, time

os.environ["OMP_NUM_THREADS"] = "2"
os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
import numpy as np
from blend import RUNS, feed_rank, future_flags
from train_nn import Split

t0 = time.time()
out = {}


def log(*a):
    print(*a, round(time.time() - t0), flush=True)


va = Split("val")
nf = len(va)
y = np.asarray(va.a["c_y"]).astype(np.float64)
ts = np.asarray(va.a["timestamp"]).astype(np.int64)
fh, fc, _ = future_flags(va)
corr = 10.0 * fh - 0.5 * fc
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


def grp(runs):
    return sum(
        feed_rank(va, np.load(f"{RUNS}/{r}/val_scores.npy").astype(np.float64))
        for r in runs
    ) / len(runs)


names = [
    "lag",
    "main",
    "n3c2",
    "s103c3",
    "s103c4",
    "m17c3",
    "m24c2",
    "m24c1",
    "m28c3",
    "m28c2",
]
files = {
    "lag": "lagc2",
    "main": "t4c4",
    "n3c2": "n3ac2_lo",
    "s103c3": "sslc3_lo",
    "s103c4": "s103c4_lo",
    "m17c3": "m17c3_lo",
    "m24c2": "m24c2_lo",
    "m24c1": "m24c1_lo",
    "m28c3": "m28c3_lo",
    "m28c2": "m28c2_lo",
}
R = np.stack([grp([f"ftval_{files[k]}_s0", f"ftval_{files[k]}_s1"]) for k in names])
early = ts < np.median(ts)
er = early[fidr]
bv6 = np.load("research_claude/f5_bucket_val_g1800.npy")


def lifts(mask):
    bs = y[mask].mean()
    return np.r_[[y[mask & (bv6 == k)].mean() / bs - 1 for k in range(6)], 0.0]


L_e, L_l = lifts(er), lifts(~er)
f5_oof = np.where(
    er, L_l[bv6], L_e[bv6]
)  # lifts for each half estimated on the other half


def score(w, k5):
    w = np.asarray(w, float)
    s = (w[:, None] * R).sum(0) / w.sum() + corr + k5 * f5_oof
    return ndcg(s)


sub = [2, 2, 2, 2, 2, 4, 4, 0, 2, 0]
best = [2, 2, 2, 2, 2, 4, 0, 0, 0, 0]
for nm, w in [("best", best), ("sub", sub)]:
    for k5 in [0.0, 0.07]:
        n = score(w, k5)
        out[f"{nm}_k{k5}"] = {
            "all": round(float(n.mean()), 6),
            "early": round(float(n[early].mean()), 6),
            "late": round(float(n[~early].mean()), 6),
        }
log("ref", json.dumps(out))


def ascent(fit_mask, w0, k5, tag):
    w = list(w0)
    cur = score(w, k5)[fit_mask].mean()
    improved = True
    it = 0
    while improved and it < 6:
        improved = False
        it += 1
        for i in range(len(w)):
            for cand in range(0, 7):
                if cand == w[i]:
                    continue
                w2 = list(w)
                w2[i] = cand
                if sum(w2) == 0:
                    continue
                v = score(w2, k5)[fit_mask].mean()
                if v > cur + 1e-6:
                    cur, w, improved = v, w2, True
        log(tag, "iter", it, w, round(float(cur), 6))
    return w, cur


res = {}
for k5 in [0.0, 0.07]:
    for fit_name, fit_mask in [("fit_early", early), ("fit_late", ~early)]:
        w, cur = ascent(fit_mask, sub, k5, f"k{k5} {fit_name}")
        n = score(w, k5)
        n_sub = score(sub, k5)
        res[f"k{k5}_{fit_name}"] = {
            "w": dict(zip(names, w)),
            "fit": round(float(cur), 6),
            "other": round(float(n[~fit_mask].mean()), 6),
            "sub_other": round(float(n_sub[~fit_mask].mean()), 6),
            "d_other": round(float((n - n_sub)[~fit_mask].mean()), 6),
            "d_other_se": round(
                float((n - n_sub)[~fit_mask].std() / np.sqrt((~fit_mask).sum())), 6
            ),
            "all": round(float(n.mean()), 6),
        }
        log(json.dumps(res[f"k{k5}_{fit_name}"]))
# k5 grid on the sub weights, OOF lifts
res["k5_grid_sub"] = {}
for k5 in [0.0, 0.03, 0.05, 0.07, 0.1, 0.12, 0.15]:
    n = score(sub, k5)
    res["k5_grid_sub"][str(k5)] = {
        "all": round(float(n.mean()), 6),
        "early": round(float(n[early].mean()), 6),
        "late": round(float(n[~early].mean()), 6),
    }
log("k5 grid", json.dumps(res["k5_grid_sub"]))
out["res"] = res
json.dump(out, open("research_fable/wopt.json", "w"), indent=1, ensure_ascii=False)
log("done")
