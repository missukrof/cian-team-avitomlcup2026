"""10.11 claude: blends on val restricted to the last feed of each user (new metric: only the last test feed per user counts).
CPU server without torch: a stub torch package (research_claude/notorch) lets train_nn/blend import; only numpy paths are used.
argv: sub names (research_claude/subs/<name>.json). Recomputes base and +corr val scores as sub_leak_r.py (ADJ_DIR=research_claude/adj),
checks val_all against the json, writes research_claude/lastfeed/<name>_val_{base,corr}.npy and research_claude/lastfeed/eval_<tag>.json."""

import json, os, sys

os.environ["OMP_NUM_THREADS"] = "8"
os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, "research_claude/notorch")
sys.path.insert(1, os.getcwd())
import numpy as np
import blend as B
from train_nn import Split

OUTD = "research_claude/lastfeed"
os.makedirs(OUTD, exist_ok=True)
ADJ = "research_claude/adj"
va = Split("val")
nf = len(va)
y = np.asarray(va.a["c_y"]).astype(np.float64)
base = y.mean()
u = np.asarray(va.a["user_id"])
ts = np.asarray(va.a["timestamp"]).astype(np.int64)
o = np.lexsort((np.arange(nf), ts, u))
last = np.zeros(nf, bool)
last[o[np.r_[u[o][1:] != u[o][:-1], True]]] = True
half = ts < np.median(ts)


def load_adj(V):
    av = np.load(f"{ADJ}/{V}_adj_val.npy").astype(np.float64)
    Xv = np.load(f"{ADJ}/{V}_X_val.npy")
    hv = np.isfinite(Xv[:, 5]) | (Xv[:, 21] > 0) | (Xv[:, 22] > 0)
    c = av[hv].mean()
    return np.where(hv, av - c, 0.0), hv


def corr_of(CFG):
    a_v, hf = load_adj(CFG.get("ver", "leak3"))
    AVG = CFG.get("avg_with") or []
    AVG = [AVG] if isinstance(AVG, str) else list(AVG)
    for V2 in AVG:
        b_v, h2 = load_adj(V2)
        a_v = a_v + b_v
        hf = hf | h2
    a_v = a_v / (1 + len(AVG))
    if CFG.get("tanh"):
        T = CFG["tanh"]
        cv = CFG["k"] * T * np.tanh(a_v / T)
    else:
        C = CFG.get("clip", 99.0)
        cv = CFG["k"] * np.clip(a_v, -C, C)
    if CFG.get("ext"):
        bv = np.load("research_fable/f5_bucket_ext_val.npy")
        G = {
            "<30m": [0, 1, 2],
            "30m-24h": [3, 4, 5, 6, 7, 8],
            "1-2d": [9, 10, 11],
            "2-4d": [12, 13, 14],
        }
        KG = CFG.get("ext_k", {"<30m": 0.1, "30m-24h": 0.07, "1-2d": 0.1, "2-4d": 0.1})
        lift = np.zeros(19)
        for g, ks in G.items():
            for k in ks:
                m = bv == k
                lift[k] = KG[g] * (y[m].mean() / base - 1) if m.sum() > 50 else 0.0
        cv = cv + lift[bv]
    assert not CFG.get("f5_6") and not CFG.get("min_h")
    return cv


def summ(nd):
    return {
        "all": round(float(nd.mean()), 6),
        "last": round(float(nd[last].mean()), 6),
        "notlast": round(float(nd[~last].mean()), 6),
        "last_early": round(float(nd[last & half].mean()), 6),
        "last_late": round(float(nd[last & ~half].mean()), 6),
    }


res = {"n_feeds": nf, "n_last": int(last.sum())}
for name in sys.argv[1:]:
    J = json.load(open(f"research_claude/subs/{name}.json"))
    runs = [(n, float(w)) for n, w in J["runs"]]
    CFG = J["cfg"]
    vs, _ = B.combine(va, "val", runs, True)
    if CFG.get("z_eps"):
        B.MODE = "z"
        z, _ = B.combine(va, "val", runs, False)
        B.MODE = "rank"
        vs = vs + CFG["z_eps"] * z
    cv = corr_of(CFG)
    m0, nd0 = B.evaluate(va, vs)
    m1, nd1 = B.evaluate(va, vs + cv)
    ok = abs(m1["val_all"] - J["val_corr"]["val_all"]) < 2e-6
    np.save(f"{OUTD}/{name}_val_base.npy", vs.astype(np.float32))
    np.save(f"{OUTD}/{name}_val_corr.npy", (vs + cv).astype(np.float32))
    np.save(f"{OUTD}/{name}_nd_base.npy", nd0)
    np.save(f"{OUTD}/{name}_nd_corr.npy", nd1)
    res[name] = {
        "matches_json": bool(ok),
        "json_val_corr": J["val_corr"]["val_all"],
        "base": summ(nd0),
        "corr": summ(nd1),
        "corr_gain": summ(nd1 - nd0),
    }
    print(name, json.dumps(res[name]), flush=True)
tag = os.environ.get("TAG", "x")
p = f"{OUTD}/eval_{tag}.json"
assert not os.path.exists(p)
json.dump(res, open(p, "w"), indent=1)
print("WROTE", p)
