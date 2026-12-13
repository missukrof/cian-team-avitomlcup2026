# fresh4 H13: add the PAST to the f5 world. Public test rows (26.09) have no past in the test-only world, train rows have up to 14 days of past.
# For val: world = random 1/35 of train feeds of days 17-19 (val-like density, gap 2 days like val 24 -> test 26) ∪ val [∪ test].
# Writes val_f5wp (past+val) and val_f5wxp (past+val+test). For test (with arg "test"): world = val ∪ test -> test_f5wv.
import sys, os, time, numpy as np

sys.path.insert(0, "work/fresh_1113/pylib")
os.environ.setdefault("POLARS_MAX_THREADS", "4")
import polars as pl

D = "work/fresh_1113/data"
O = "work/fresh4_1118/data/feat"
t0 = time.time()
s = open("work/fresh_1113/src/f5w.py").read()
a = s.index("def world_feats")
b = s.index("NC=22", a)
ns = {"np": np, "pl": pl}
exec(s[a:b], ns)
wf = ns["world_feats"]


def rows(s, feeds=None):
    M = np.load(f"{D}/{s}/M.npy").astype(np.int64)
    ts = np.load(f"{D}/{s}/ts.npy")
    if feeds is None:
        return (
            np.load(f"{D}/{s}/c_item_id.npy"),
            np.repeat(ts, M),
            np.load(f"{D}/{s}/c_f5.npy"),
        )
    off = np.r_[0, np.cumsum(M)]
    r = np.concatenate([np.arange(off[i], off[i + 1]) for i in feeds])
    return (
        np.asarray(np.load(f"{D}/{s}/c_item_id.npy", mmap_mode="r")[r]),
        np.repeat(ts[feeds], M[feeds]),
        np.asarray(np.load(f"{D}/{s}/c_f5.npy", mmap_mode="r")[r]),
    )


def cat(*xs):
    return [np.concatenate(z) for z in zip(*xs)]


iv, tv, fv = rows("val")
it, tt, ft = rows("test")
nv = len(iv)
if len(sys.argv) > 1 and sys.argv[1] == "test":
    I, T, F = cat((it, tt, ft), (iv, tv, fv))
    X = wf(I, T, F)[: len(it)]
    np.save(f"{O}/test_f5wv.npy", X)
    old = np.load(f"{D}/feat/test_f5w.npy", mmap_mode="r")
    print(
        "test has-prev: test world",
        float(np.asarray(old[:, 20]).astype(np.float32).mean()),
        "val∪test",
        float(X[:, 20].astype(np.float32).mean()),
        round(time.time() - t0),
        flush=True,
    )
    sys.exit()
tts = np.load(f"{D}/train/ts.npy").astype(np.int64)
td = (tts + 3 * 3600) // 86400
dn = np.array([int(time.strftime("%d", time.gmtime(int(x) * 86400))) for x in td])
pool = np.flatnonzero((dn >= 17) & (dn <= 19))
rg = np.random.default_rng(5)
feeds = np.sort(pool[rg.random(len(pool)) < 1 / 35])
print("train past feeds", len(feeds), flush=True)
ip, tp, fp = rows("train", feeds)
for tag, parts in [
    ("f5wp", [(iv, tv, fv), (ip, tp, fp)]),
    ("f5wxp", [(iv, tv, fv), (it, tt, ft), (ip, tp, fp)]),
]:
    I, T, F = cat(*parts)
    X = wf(I, T, F)[:nv]
    np.save(f"{O}/val_{tag}.npy", X)
    print(
        tag,
        "has-next",
        round(float(X[:, 19].astype(np.float32).mean()), 3),
        "has-prev",
        round(float(X[:, 20].astype(np.float32).mean()), 3),
        round(time.time() - t0),
        flush=True,
    )
old = np.load(f"{D}/feat/val_f5w.npy")
x5 = np.load(f"{O}/val_f5wx.npy")
print(
    "ref has-prev: val world",
    round(float(old[:, 20].astype(np.float32).mean()), 3),
    "val∪test",
    round(float(x5[:, 20].astype(np.float32).mean()), 3),
    flush=True,
)
