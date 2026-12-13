"""09.11 (research_improve, probe6): production-order imitation probe - control vs --pos-aux 0.3 (d384 x 6, 6000 steps, no pretrain, seed 7).
Reads runs/probe_aux_{ctrl,a03}/train.jsonl (evals at 3000 / 6000, snapshot c1) and the aux scores of a03: NDCG of the aux head alone,
correlation with the main score, blend main z + lam x aux z on val. Writes research_improve/probe6.{log,json}."""

import json, os, sys, time, numpy as np

os.environ["OMP_NUM_THREADS"] = "4"
os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
from blend import RUNS
from train_nn import Split

t0 = time.time()
OUT = {}
LOG = open("research_improve/probe6.log", "a")


def log(*a):
    s = " ".join(str(x) for x in a) + f" [{time.time() - t0:.0f}s]"
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


for r in ["probe_aux_ctrl", "probe_aux_a03"]:
    rows = [json.loads(l) for l in open(f"{RUNS}/{r}/train.jsonl") if l.strip()]
    ev = [
        {
            k: v
            for k, v in x.items()
            if k in ("event", "step", "cycle", "val_all", "val_early", "val_late")
        }
        for x in rows
        if "val_all" in x
    ]
    OUT[r] = ev
    log(r, ev)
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


def z(s):
    mu = np.bincount(fidr, weights=s, minlength=nf) / va.n_cand
    sd = (
        np.sqrt(
            np.maximum(
                np.bincount(fidr, weights=s * s, minlength=nf) / va.n_cand - mu * mu, 0
            )
        )
        + 1e-9
    )
    return (s - mu[fidr]) / sd[fidr]


early = ts < np.median(ts)
cold = np.load("runs/_cold_val.npy").astype(bool)
cs = np.bincount(fidr, weights=cold, minlength=nf) / va.n_cand
for r in ["probe_aux_ctrl", "probe_aux_a03"]:
    p = f"{RUNS}/{r}/snapshots/c1/val_scores.npy"
    if not os.path.exists(p):
        log("no snapshot", r)
        continue
    m = np.load(p).astype(np.float64)
    nm = ndcg(m)
    OUT[f"{r}|main"] = {
        "all": round(float(nm.mean()), 6),
        "early": round(float(nm[early].mean()), 6),
        "late": round(float(nm[~early].mean()), 6),
        "cold>=0.5": round(float(nm[cs >= 0.5].mean()), 6),
    }
    log(r, "main c1", OUT[f"{r}|main"])
    pa = f"{RUNS}/{r}/snapshots/c1/val_aux_scores.npy"
    if os.path.exists(pa):
        a = np.load(pa).astype(np.float64)
        na = ndcg(a)
        zm, za = z(m), z(a)
        OUT[f"{r}|aux"] = {
            "ndcg_aux_alone": round(float(na.mean()), 6),
            "corr_z_main_aux": round(float(np.corrcoef(zm, za)[0, 1]), 4),
        }
        log(r, "aux alone", OUT[f"{r}|aux"])
        for lam in [0.1, 0.2, 0.3, 0.5, 1.0]:
            nb = ndcg(zm + lam * za)
            d = nb - nm
            OUT[f"{r}|blend|{lam}"] = {
                "all": round(float(nb.mean()), 6),
                "d": round(float(d.mean()), 6),
                "se": round(float(d.std() / np.sqrt(nf)), 6),
                "early": round(float(d[early].mean()), 6),
                "late": round(float(d[~early].mean()), 6),
                "cold>=0.5": round(float(d[cs >= 0.5].mean()), 6),
            }
            log(
                f"  main z + {lam} aux z: {nb.mean():.6f} d {d.mean():+.6f} (se {d.std() / np.sqrt(nf):.6f}) early {d[early].mean():+.6f} late {d[~early].mean():+.6f} cold>=0.5 {d[cs >= 0.5].mean():+.6f}"
            )
if all(
    os.path.exists(f"{RUNS}/{r}/snapshots/c1/val_scores.npy")
    for r in ["probe_aux_ctrl", "probe_aux_a03"]
):
    d = ndcg(
        np.load(f"{RUNS}/probe_aux_a03/snapshots/c1/val_scores.npy").astype(np.float64)
    ) - ndcg(
        np.load(f"{RUNS}/probe_aux_ctrl/snapshots/c1/val_scores.npy").astype(np.float64)
    )
    OUT["a03_minus_ctrl_c1"] = {
        "d": round(float(d.mean()), 6),
        "se": round(float(d.std() / np.sqrt(nf)), 6),
        "early": round(float(d[early].mean()), 6),
        "late": round(float(d[~early].mean()), 6),
        "cold>=0.5": round(float(d[cs >= 0.5].mean()), 6),
        "cold<0.5": round(float(d[cs < 0.5].mean()), 6),
    }
    log("a03 - ctrl (c1 main):", OUT["a03_minus_ctrl_c1"])
json.dump(OUT, open("research_improve/probe6.json", "w"), indent=1, ensure_ascii=False)
log("DONE")
