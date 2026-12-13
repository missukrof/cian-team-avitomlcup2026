# De-leaked history corpus for collaborative item embeddings.
# Removes from every history the events whose item was a candidate in ANY feed of the same user (so feed labels cannot leak via later histories).
import sys, os, time, json
import numpy as np

D = "work/fresh_1113/data"
O = f"{D}/i2v"
os.makedirs(O, exist_ok=True)
t0 = time.time()
SP = ["train", "val", "test"]
MINC = int(sys.argv[1]) if len(sys.argv) > 1 else 3
uid = {s: np.load(f"{D}/{s}/user_id.npy").astype(np.int64) for s in SP}
allu = np.concatenate([uid[s] for s in SP])
u, c = np.unique(allu[allu > 0], return_counts=True)
multi = u[c >= 2]
print("multi-feed users", len(multi), flush=True)
ck = []
for s in SP:
    M = np.load(f"{D}/{s}/M.npy").astype(np.int64)
    off = np.r_[0, np.cumsum(M)]
    ci = np.load(f"{D}/{s}/c_item_id.npy", mmap_mode="r")
    sel = np.flatnonzero(np.isin(uid[s], multi))
    CH = 20000
    for a in range(0, len(sel), CH):
        ids = sel[a : a + CH]
        rows = np.concatenate([np.arange(off[i], off[i + 1]) for i in ids])
        ck.append(
            (np.repeat(uid[s][ids], M[ids]) << 32)
            | np.asarray(ci[rows[0] : rows[-1] + 1])[rows - rows[0]].astype(np.int64)
        )
ck = np.unique(np.concatenate(ck))
print("cand keys of multi users", len(ck), round(time.time() - t0), flush=True)
hu = np.load(f"{D}/hist_items_u.npy")
hc = np.load(f"{D}/hist_items_cnt.npy")
voc = hu[hc >= MINC]
print(
    "vocab",
    len(voc),
    "of",
    len(hu),
    "events covered",
    hc[hc >= MINC].sum() / hc.sum(),
    flush=True,
)
np.save(f"{O}/vocab.npy", voc)
ismulti_sorted = multi
for s in SP:
    H = np.load(f"{D}/{s}/H.npy").astype(np.int64)
    hoff = np.r_[0, np.cumsum(H)]
    hi = np.load(f"{D}/{s}/h_item_id.npy", mmap_mode="r")
    tok = np.lib.format.open_memmap(
        f"{O}/{s}_tok.npy", mode="w+", dtype=np.int32, shape=(int(hoff[-1]),)
    )
    CH = 300000
    rem = 0
    for a in range(0, len(H), CH):
        b = min(len(H), a + CH)
        x = np.asarray(hi[hoff[a] : hoff[b]])
        j = np.searchsorted(voc, x)
        j[j >= len(voc)] = 0
        t = np.where(voc[j] == x, j, -1).astype(np.int32)
        ur = np.repeat(uid[s][a:b], H[a:b])
        mm = np.isin(ur, ismulti_sorted)
        if mm.any():
            k = (ur[mm] << 32) | x[mm].astype(np.int64)
            p = np.searchsorted(ck, k)
            p[p >= len(ck)] = 0
            leak = ck[p] == k
            idx = np.flatnonzero(mm)[leak]
            t[idx] = -1
            rem += len(idx)
        tok[hoff[a] : hoff[b]] = t
    tok.flush()
    print(
        s,
        "tokens",
        len(tok),
        "removed (de-leak)",
        rem,
        round(time.time() - t0),
        flush=True,
    )
    # candidate tokens too
    ci = np.load(f"{D}/{s}/c_item_id.npy", mmap_mode="r")
    ct = np.lib.format.open_memmap(
        f"{O}/{s}_ctok.npy", mode="w+", dtype=np.int32, shape=(len(ci),)
    )
    CH = 20_000_000
    for a in range(0, len(ci), CH):
        x = np.asarray(ci[a : a + CH])
        j = np.searchsorted(voc, x)
        j[j >= len(voc)] = 0
        ct[a : a + CH] = np.where(voc[j] == x, j, -1)
    ct.flush()
    print(
        s,
        "cand tokens coverage",
        float((np.asarray(ct[:5_000_000]) >= 0).mean()),
        flush=True,
    )
print("done", round(time.time() - t0), flush=True)
