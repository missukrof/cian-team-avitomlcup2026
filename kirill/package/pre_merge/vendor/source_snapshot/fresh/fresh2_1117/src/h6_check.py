# H6: can older history be stitched from the user's earlier train feeds? For val/test feeds of users seen in train:
# events in the earliest train feed's history that are absent from the current history.
import numpy as np

D = "work/fresh_1113/data"
tu = np.load(f"{D}/train/user_id.npy").astype(np.int64)
tts = np.load(f"{D}/train/ts.npy").astype(np.int64)
tH = np.load(f"{D}/train/H.npy").astype(np.int64)
thoff = np.r_[0, np.cumsum(tH)]
thi = np.load(f"{D}/train/h_item_id.npy", mmap_mode="r")
o = np.lexsort((tts, tu))
tu_s = tu[o]
for s in ["val", "test"]:
    u = np.load(f"{D}/{s}/user_id.npy").astype(np.int64)
    H = np.load(f"{D}/{s}/H.npy").astype(np.int64)
    hoff = np.r_[0, np.cumsum(H)]
    hi = np.load(f"{D}/{s}/h_item_id.npy")
    j = np.searchsorted(tu_s, u)
    has = (u > 0) & (j < len(tu_s)) & (tu_s[np.minimum(j, len(tu_s) - 1)] == u)
    idx = np.flatnonzero(has)
    rng = np.random.default_rng(0)
    smp = rng.choice(idx, min(3000, len(idx)), replace=False)
    extra = []
    capped = []
    for i in smp:
        f0 = o[j[i]]  # earliest train feed of this user
        old = np.asarray(thi[thoff[f0] : thoff[f0 + 1]])
        cur = hi[hoff[i] : hoff[i + 1]]
        extra.append(len(np.setdiff1d(old, cur)))
        capped.append(H[i] >= 256)
    extra = np.array(extra)
    capped = np.array(capped)
    print(
        s,
        "feeds",
        len(u),
        "user in train",
        has.mean().round(3),
        "| H>=256 among them",
        capped.mean().round(3),
        "| extra old events: mean",
        extra.mean().round(1),
        "median",
        np.median(extra),
        "| among capped",
        extra[capped].mean().round(1),
        "| among uncapped",
        extra[~capped].mean().round(1),
        "| share feeds capped & extra>=64",
        (capped & (extra >= 64)).mean().round(3) * has.mean().round(3),
    )
