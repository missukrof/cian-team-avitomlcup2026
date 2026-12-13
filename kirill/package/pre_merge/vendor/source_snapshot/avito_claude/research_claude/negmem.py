"""07.11: negative memory (Fable hypothesis 4, fable_umem_probe.py): for val and test candidates of users with train feeds - max cosine
to the 300 most recent train candidates of the same user that were shown without contact. Writes research_claude/adj/negmem_{val,test}.npy
(float32 per candidate row in Split order, NaN where the user has no such train rows) and negmem_hist_{val,test}.npy (max cosine to the
visible history, for reference). CPU, read-only."""

import json, os, sys, time
import numpy as np

os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
PACK = "work/tmp/avito_claude/packed"
DATA = os.path.expanduser("~/avito_jupyter_bundle/work/data/competition")
t0 = time.time()


def say(*a):
    print(time.strftime("%H:%M:%S"), round(time.time() - t0), *a, flush=True)


def load(s):
    d = f"{PACK}/{s}"
    a = {
        k: np.load(f"{d}/{k}.npy", mmap_mode="r")
        for k in json.load(open(f"{d}/meta.json"))
        if k != "feeds"
    }
    em = json.load(open(f"{DATA}/{s}/item_embeddings/data.meta"))
    a["emb"] = np.memmap(
        f"{DATA}/{s}/item_embeddings/data.memmap",
        mode="r",
        dtype=em["dtype"],
        shape=tuple(em["shape"]),
        order=em["order"],
    )
    return a


def unit(v):
    v = v.astype(np.float32)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)


tr = load("train")
nc = np.asarray(tr["n_cand"]).astype(np.int64)
u = np.asarray(tr["user_id"]).astype(np.int64)
ts = np.asarray(tr["timestamp"]).astype(np.int64)
cu = np.repeat(u, nc)
cts = np.repeat(ts, nc)
y = np.asarray(tr["c_y"])
emb = np.asarray(tr["c_emb"])
say("train loaded")
for split in ["val", "test"]:
    va = load(split)
    vu = np.asarray(va["user_id"]).astype(np.int64)
    vnc = np.asarray(va["n_cand"]).astype(np.int64)
    vnh = np.asarray(va["n_hist"]).astype(np.int64)
    vco = np.concatenate([[0], np.cumsum(vnc)])
    vho = np.concatenate([[0], np.cumsum(vnh)])
    vemb = np.asarray(va["c_emb"]).astype(np.int64)
    users = np.unique(vu[vu > 0])
    sel = np.flatnonzero(np.isin(cu, users) & (y == 0) & (emb >= 0))
    cu_, em_, ts_ = cu[sel], emb[sel].astype(np.int64), cts[sel]
    o = np.lexsort((-ts_, cu_))
    cu_, em_ = cu_[o], em_[o]
    st = np.flatnonzero(np.r_[True, cu_[1:] != cu_[:-1]])
    en = np.r_[st[1:], len(cu_)]
    us = dict(zip(cu_[st].tolist(), zip(st.tolist(), en.tolist())))
    say(split, "users", len(users), "with train negatives", len(us))
    feat = np.full(len(vemb), np.nan, np.float32)
    fh = np.full(len(vemb), np.nan, np.float32)
    for f in range(len(vu)):
        if vu[f] <= 0 or vu[f] not in us:
            continue
        a, b = us[vu[f]]
        ce = vemb[vco[f] : vco[f + 1]]
        cv = unit(va["emb"][np.maximum(ce, 0)])
        cv[ce < 0] = 0
        nv = unit(tr["emb"][np.sort(em_[a : min(b, a + 300)])])
        feat[vco[f] : vco[f + 1]] = (cv @ nv.T).max(1)
        he = np.asarray(va["h_emb"][vho[f] : vho[f + 1]]).astype(np.int64)
        he = he[he >= 0]
        if len(he):
            fh[vco[f] : vco[f + 1]] = (cv @ unit(va["emb"][he]).T).max(1)
    cov = np.isfinite(feat)
    say(
        split,
        "rows covered",
        round(float(cov.mean()), 4),
        "feeds covered",
        round(float(np.isfinite(feat[vco[:-1]]).mean()), 4),
    )
    if split == "val":
        vy = np.asarray(va["c_y"]).astype(np.float64)
        for lo, hi in [(-1, 0.5), (0.5, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.01)]:
            m = cov & (feat >= lo) & (feat < hi)
            say(
                "cos",
                lo,
                hi,
                "rows",
                int(m.sum()),
                "label rate",
                round(float(vy[m].mean()), 5) if m.any() else None,
            )
    np.save(f"research_claude/adj/negmem_{split}.npy", feat)
    np.save(f"research_claude/adj/negmem_hist_{split}.npy", fh)
say("DONE")
