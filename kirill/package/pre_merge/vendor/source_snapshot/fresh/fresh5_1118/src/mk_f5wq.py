# private-like world for the network input f5w on val: val ∪ 15% of test feeds (same subset as f5q.py q=0.15), next-obs coverage ~0.143
import sys, os, time, numpy as np

sys.path.insert(0, "work/fresh_1113/pylib")
os.environ.setdefault("POLARS_MAX_THREADS", "6")
import polars as pl

D = "work/fresh_1113/data"
O = "work/fresh5_1118/data/feat"
s = open("work/fresh_1113/src/f5w.py").read()
a = s.index("def world_feats")
b = s.index("NC=22", a)
ns = {"np": np, "pl": pl}
exec(s[a:b], ns)
wf = ns["world_feats"]


def rows(sp):
    M = np.load(f"{D}/{sp}/M.npy").astype(np.int64)
    ts = np.load(f"{D}/{sp}/ts.npy")
    return (
        M,
        np.load(f"{D}/{sp}/c_item_id.npy"),
        np.repeat(ts, M),
        np.load(f"{D}/{sp}/c_f5.npy"),
    )


Mv, iv, tv, fv = rows("val")
Mt, it, tt, ft = rows("test")
nv = len(iv)
keep = (np.random.default_rng(5).random(len(Mt)) < 0.15)[
    np.repeat(np.arange(len(Mt)), Mt)
]
X = wf(
    np.concatenate([iv, it[keep]]),
    np.concatenate([tv, tt[keep]]),
    np.concatenate([fv, ft[keep]]),
)[:nv]
np.save(f"{O}/val_f5wq.npy", X.astype(np.float16))
old = np.load(f"{D}/feat/val_f5w.npy")
print(
    "next-obs: val world",
    float(old[:, 19].astype(np.float32).mean()),
    "q world",
    float(X[:, 19].astype(np.float32).mean()),
    "f5wq done",
    flush=True,
)
