# Test-time averaging over history lengths for one trained net (no training). usage: python src/tta.py <run> <tag> [hmax list]
import sys, json, numpy as np, torch

sys.path.insert(0, "work/fresh_1113/src")
run, tag = sys.argv[1:3]
HS = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "256,128,64").split(",")]
sys.argv = ["x"]
from nn import *

dev = "cuda"
W = "work/fresh_1113"
ck = torch.load(f"{W}/runs/{run}/{tag}.pt", map_location=dev)
a = ck["args"]


def split(name, h):
    return Split(
        name, dev, h, cf=a.get("cf", False), xf=a.get("xf", ""), xfr=a.get("xfr", "")
    )


va = split("val", a["hmax"])
m = Ranker(
    a["d"],
    a["heads"],
    a["nh"],
    a["nc"],
    a["drop"],
    a["hmax"],
    not a["noself"],
    not a["nosim"],
    not a.get("nofeedctx", False),
    0,
    a.get("cf", False),
    [x.shape[1] for x in va.xfs],
    [x.shape[1] for x in va.xrs],
).to(dev)
m.load_state_dict(ck["model"], strict=False)
m.eval()
clean = np.load(f"{D}/feat/val_clean_feed_mask.npy")
fidx = np.repeat(np.arange(va.N), va.M)
start = np.r_[0, np.cumsum(va.M)[:-1]]
inv = fidx


def z(x):
    mu = np.add.reduceat(x, start) / va.M
    d = x - mu[inv]
    sd = np.sqrt(np.add.reduceat(d * d, start) / va.M)
    return d / (sd[inv] + 1e-9)


def nd(s):
    n = ndcg_np(s.astype(np.float64), va.tg.astype(np.float64), fidx)
    return f"all {n.mean():.4f} clean {n[clean].mean():.4f}"


P = {}
for h in HS:
    sp = va if h == a["hmax"] else split("val", h)
    p = predict(m, sp, budget=60000, bmax=512)
    P[h] = z((p[:, 0] + 0.25 * p[:, 1]).astype(np.float64))
    print(f"{run}:{tag} hmax {h}: {nd(P[h])}", flush=True)
acc = 0
for i, h in enumerate(HS):
    acc = acc + P[h]
    if i:
        print(f"  average of hmax {HS[: i + 1]}: {nd(acc)}", flush=True)
if len(HS) >= 2:
    print(
        f"  0.7*{HS[0]} + 0.3*{HS[1]}: {nd(0.7 * P[HS[0]] + 0.3 * P[HS[1]])}",
        flush=True,
    )
print("done", flush=True)
