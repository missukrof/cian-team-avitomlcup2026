# fresh4 H12: "val-f5x" — f5w features for val computed in the world val ∪ test (horizon of future f5 observations 2-7 days, public-like / longer),
# instead of the val-only world (horizon <= 2 days). Also writes raw f5corr-world features for val in the same world.
import sys, os, time, numpy as np

sys.path.insert(0, "work/fresh_1113/pylib")
os.environ.setdefault("POLARS_MAX_THREADS", "8")
import polars as pl

D = "work/fresh_1113/data"
O = "work/fresh4_1118/data/feat"
t0 = time.time()


def grab(path, start, end):
    s = open(path).read()
    a = s.index(start)
    b = s.index(end, a)
    return s[a:b]


ns = {"np": np, "pl": pl}
exec(grab("work/fresh_1113/src/f5w.py", "def world_feats", "NC=22"), ns)
wf_net = ns["world_feats"]
ns2 = {"np": np, "pl": pl}
exec(grab("work/fresh_1113/src/f5corr.py", "def world_feats", "names=json.load"), ns2)
wf_corr = ns2["world_feats"]


def rows(s):
    M = np.load(f"{D}/{s}/M.npy").astype(np.int64)
    ts = np.load(f"{D}/{s}/ts.npy")
    return (
        np.load(f"{D}/{s}/c_item_id.npy"),
        np.repeat(ts, M),
        np.load(f"{D}/{s}/c_f5.npy"),
    )


iv, tv, fv = rows("val")
it, tt, ft = rows("test")
nv = len(iv)
I = np.concatenate([iv, it])
T = np.concatenate([tv, tt])
F5 = np.concatenate([fv, ft])
X = wf_net(I, T, F5)[:nv]
np.save(f"{O}/val_f5wx.npy", X.astype(np.float16))
old = np.load(f"{D}/feat/val_f5w.npy")
chk = wf_net(iv, tv, fv)
print(
    "sanity val-only world vs stored f5w max diff",
    float(np.abs(chk.astype(np.float32) - old.astype(np.float32)).max()),
    flush=True,
)
print(
    "val next-obs: val world",
    float(old[:, 19].astype(np.float32).mean()),
    "val∪test world",
    float(X[:, 19].astype(np.float32).mean()),
    round(time.time() - t0),
    flush=True,
)
Xc = wf_corr(I, T, F5)[:nv]
np.save(f"{O}/val_f5corrx_raw.npy", Xc)
print("done", round(time.time() - t0), flush=True)
