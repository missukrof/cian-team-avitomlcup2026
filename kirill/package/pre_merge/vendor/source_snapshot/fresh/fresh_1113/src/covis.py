# Item-item co-visitation from all histories (pairs within window W), restricted to pairs whose target side is a val/test candidate.
import sys, os, time, json
import numpy as np

D = "work/fresh_1113/data"
W = 3
t0 = time.time()
vt = np.unique(
    np.concatenate([np.load(f"{D}/{s}/c_item_id.npy") for s in ["val", "test"]])
)
print("vt cand items", len(vt), flush=True)


def in_vt(x):
    j = np.searchsorted(vt, x)
    j[j >= len(vt)] = 0
    return (vt[j] == x), j


keys = []
for s in ["train", "val", "test"]:
    h = np.load(f"{D}/{s}/h_item_id.npy", mmap_mode="r")
    H = np.load(f"{D}/{s}/H.npy").astype(np.int64)
    hoff = np.r_[0, np.cumsum(H)]
    CH = 400000
    for i0 in range(0, len(H), CH):
        i1 = min(len(H), i0 + CH)
        a0, a1 = hoff[i0], hoff[i1]
        x = np.asarray(h[a0:a1]).astype(np.int64)
        fidx = np.repeat(np.arange(i1 - i0), H[i0:i1])
        m, j = in_vt(x)
        for w in range(1, W + 1):
            same = (fidx[:-w] == fidx[w:]) & (x[:-w] != x[w:])
            # target = later-in-array? history is newest-first: x[k] newer than x[k+w]. Keep both directions, tag direction in key lowest bit
            sel = same & m[w:]
            keys.append(
                ((x[:-w][sel]) << 23 | j[w:][sel]) << 1 | 0
            )  # ctx newer, target older
            sel = same & m[:-w]
            keys.append(
                ((x[w:][sel]) << 23 | j[:-w][sel]) << 1 | 1
            )  # ctx older, target newer (target viewed AFTER ctx)
        print(
            s,
            i1,
            len(H),
            sum(len(k) for k in keys),
            round(time.time() - t0),
            flush=True,
        )
K = np.concatenate(keys)
del keys
print("pairs", len(K), flush=True)
u, c = np.unique(K, return_counts=True)
print("unique", len(u), round(time.time() - t0), flush=True)
np.save(f"{D}/covis_keys.npy", u)
np.save(f"{D}/covis_cnt.npy", c.astype(np.int32))
np.save(f"{D}/covis_vt.npy", vt)
