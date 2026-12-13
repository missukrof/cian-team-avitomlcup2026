# horizon shift of f5w "future" features: train worlds (random 1/31 of all train days) vs val (2 days) vs test public/private
import numpy as np

D = "work/fresh_1113/data"
rg = np.random.default_rng(0)


def stats(s, sel=None, tag=None):
    X = np.load(f"{D}/feat/{s}_f5w.npy", mmap_mode="r")
    M = np.load(f"{D}/{s}/M.npy").astype(np.int64)
    ts = np.load(f"{D}/{s}/ts.npy").astype(np.int64)
    off = np.r_[0, np.cumsum(M)]
    feeds = np.arange(len(M)) if sel is None else np.flatnonzero(sel(ts))
    if len(feeds) > 8000:
        feeds = np.sort(rg.choice(feeds, 8000, replace=False))
    rows = np.concatenate([np.arange(off[f], off[f + 1]) for f in feeds])
    A = np.asarray(X[rows]).astype(np.float32)
    nxt = A[:, 19]
    dtn = np.expm1(np.abs(A[:, 1]))
    span = np.expm1(A[:, 10])
    nafter = np.expm1(A[:, 7])
    dnr = A[:, 11] != 0
    print(
        f"{tag or s:14s} next-obs {nxt.mean():.3f} | next f5 run change {dnr.mean():.3f} | span_after h: median {np.median(span):.1f} p90 {np.percentile(span, 90):.1f} | n_after mean {nafter.mean():.2f} | dt_next h median(when obs) {np.median(dtn[nxt > 0]):.2f}",
        flush=True,
    )


stats("train")
stats("val")
tsT = np.load(f"{D}/test/ts.npy").astype(np.int64)
cut = np.quantile(tsT, 0.3)
stats("test", lambda t: t <= cut, "test public")
stats("test", lambda t: t > cut, "test private")
