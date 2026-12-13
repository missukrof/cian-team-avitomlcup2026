# Similarity of current candidates to candidates the same user was SHOWN in earlier feeds (skipped vs clicked). Skips are not visible in history.
import sys, os, time, json
import numpy as np

D = "work/fresh_1113/data"
RAW = "work/avito_jupyter_bundle/work/data/competition"
t0 = time.time()


def emb(split):
    meta = json.load(open(f"{RAW}/{split}/item_embeddings/data.meta"))
    return np.memmap(
        f"{RAW}/{split}/item_embeddings/data.memmap",
        dtype=np.int8,
        mode="r",
        shape=tuple(meta["shape"]),
    )


S = {}
for s in ["train", "val", "test"]:
    S[s] = {k: np.load(f"{D}/{s}/{k}.npy", mmap_mode="r") for k in ["c_emb", "c_cat"]}
    S[s]["M"] = np.load(f"{D}/{s}/M.npy").astype(np.int64)
    S[s]["off"] = np.r_[0, np.cumsum(S[s]["M"])]
    S[s]["uid"] = np.load(f"{D}/{s}/user_id.npy")
    S[s]["ts"] = np.load(f"{D}/{s}/ts.npy")
    S[s]["E"] = emb(s)
    S[s]["y"] = np.load(f"{D}/{s}/c_target.npy", mmap_mode="r") if s != "test" else None
    S[s]["pos"] = np.load(f"{D}/{s}/c_pos.npy", mmap_mode="r") if s == "train" else None


def vecs(s, rows):
    e = np.asarray(S[s]["c_emb"][rows])
    ok = e >= 0
    v = np.zeros((len(rows), 128), np.float32)
    if ok.any():
        o = np.argsort(e[ok])
        x = np.asarray(S[s]["E"][e[ok][o]]).astype(np.float32)
        inv = np.empty_like(o)
        inv[o] = np.arange(len(o))
        v[ok] = x[inv]
    n = np.linalg.norm(v, axis=1, keepdims=True)
    return v / np.maximum(n, 1e-6)


# index of feeds by user for sources with labels (train, val)
src = []
for s in ["train", "val"]:
    u = S[s]["uid"]
    idx = np.flatnonzero(u != 0)
    src.append(
        np.stack(
            [u[idx], S[s]["ts"][idx], np.full(len(idx), 0 if s == "train" else 1), idx],
            1,
        )
    )
src = np.concatenate(src)
src = src[np.lexsort((src[:, 1], src[:, 0]))]
ustart = np.searchsorted(src[:, 0], np.unique(src[:, 0]))
uu = np.unique(src[:, 0])
NAMES = [
    "p2_has",
    "p2_nskip",
    "p2_nclick",
    "p2_skip_max",
    "p2_skip_top3",
    "p2_skip_cnt80",
    "p2_click_max",
    "p2_click_top3",
    "p2_click_cnt80",
    "p2_diff_max",
    "p2_days",
    "p2_nfeeds",
    "p2_skip_max_recent",
    "p2_catskiprate",
]
for s in ["val", "test"]:
    M = S[s]["M"]
    off = S[s]["off"]
    X = np.zeros((int(off[-1]), len(NAMES)), np.float32)
    nf = 0
    for i in range(len(M)):
        u = S[s]["uid"][i]
        if u == 0:
            continue
        k = np.searchsorted(uu, u)
        if k >= len(uu) or uu[k] != u:
            continue
        a = ustart[k]
        b = ustart[k + 1] if k + 1 < len(uu) else len(src)
        past = src[a:b]
        past = past[past[:, 1] < S[s]["ts"][i]]
        if len(past) == 0:
            continue
        past = past[-6:]
        sk = []
        ck = []
        skr = []
        cats_sk = []
        cats_all = []
        for _, pts, sp_, fi in past:
            ps = "train" if sp_ == 0 else "val"
            r = np.arange(S[ps]["off"][fi], S[ps]["off"][fi + 1])
            y = np.asarray(S[ps]["y"][r]) > 0
            if ps == "train":
                p = np.asarray(S[ps]["pos"][r])
                ex = p <= p[y].max()
            else:
                ex = np.ones(len(r), bool)
            v = vecs(ps, r)
            sk.append(v[ex & ~y])
            ck.append(v[y])
            cats_sk.append(np.asarray(S[ps]["c_cat"][r])[ex & ~y])
            cats_all.append(np.asarray(S[ps]["c_cat"][r])[ex])
        SK = np.concatenate(sk)
        CK = np.concatenate(ck)
        cur = vecs(s, np.arange(off[i], off[i + 1]))
        o = X[off[i] : off[i + 1]]
        nf += 1
        o[:, 0] = 1
        o[:, 1] = len(SK)
        o[:, 2] = len(CK)
        o[:, 10] = (S[s]["ts"][i] - past[-1, 1]) / 86400.0
        o[:, 11] = len(past)
        if len(SK):
            Sm = cur @ SK.T
            o[:, 3] = Sm.max(1)
            k3 = min(3, Sm.shape[1])
            o[:, 4] = np.sort(Sm, 1)[:, -k3:].mean(1)
            o[:, 5] = (Sm > 0.8).sum(1)
            o[:, 12] = (cur @ sk[-1].T).max(1) if len(sk[-1]) else 0
        if len(CK):
            Cm = cur @ CK.T
            o[:, 6] = Cm.max(1)
            k3 = min(3, Cm.shape[1])
            o[:, 7] = np.sort(Cm, 1)[:, -k3:].mean(1)
            o[:, 8] = (Cm > 0.8).sum(1)
        o[:, 9] = o[:, 6] - o[:, 3]
        cs = np.bincount(np.concatenate(cats_sk).astype(np.int64), minlength=64)
        ca = np.bincount(np.concatenate(cats_all).astype(np.int64), minlength=64)
        cc = np.asarray(S[s]["c_cat"][off[i] : off[i + 1]]).astype(np.int64)
        o[:, 13] = np.where(ca[cc] > 0, cs[cc] / np.maximum(ca[cc], 1), -1)
    np.save(f"{D}/feat/{s}_prev2.npy", X)
    print(
        s,
        "feeds with past feeds",
        nf,
        "of",
        len(M),
        round(time.time() - t0),
        flush=True,
    )
json.dump(NAMES, open(f"{D}/feat/prev2_names.json", "w"))
print("done", flush=True)
