# pool.py : are val/test candidate pools "wider" than train feeds? Per split: share of candidates whose category / microcategory-affinity is absent
# from the user's history, and the CTR of such candidates (train, val). Also smax quantiles and CTR by smax bins on common bins.
import numpy as np, json

D = "work/fresh_1113/data"
nm = json.load(open(f"{D}/feat/test_v1_names.json"))
rng = np.random.default_rng(0)
for s in ["train", "val", "test"]:
    M = np.load(f"{D}/{s}/M.npy").astype(np.int64)
    H = np.load(f"{D}/{s}/H.npy").astype(np.int64)
    nf = len(M)
    sel = np.sort(rng.choice(nf, min(nf, 15000), replace=False))
    cs = np.r_[0, np.cumsum(M)[:-1]]
    hs = np.r_[0, np.cumsum(H)[:-1]]
    cc = np.load(f"{D}/{s}/c_cat.npy", mmap_mode="r")
    hc = np.load(f"{D}/{s}/h_cat.npy", mmap_mode="r")
    y = np.load(f"{D}/{s}/c_target.npy", mmap_mode="r") if s != "test" else None
    f1 = np.load(f"{D}/{s}/c_f1.npy", mmap_mode="r")
    X = (
        np.load(f"{D}/feat/{'tr400' if s == 'train' else s}_v1_X.npy", mmap_mode="r")
        if s != "train"
        else None
    )
    nocat = []
    yy = []
    f1z = []
    for i in sel:
        c = np.asarray(cc[cs[i] : cs[i] + M[i]])
        h = set(np.asarray(hc[hs[i] : hs[i] + H[i]]).tolist())
        nocat.append(~np.isin(c, list(h)))
        f1z.append(np.asarray(f1[cs[i] : cs[i] + M[i]]) <= 0)
        if y is not None:
            yy.append(np.asarray(y[cs[i] : cs[i] + M[i]]))
    nc = np.concatenate(nocat)
    fz = np.concatenate(f1z)
    out = f"{s:5s} feeds {len(sel)} rows {len(nc)} | cat absent from history {nc.mean():.3f} | f1<=0 {fz.mean():.3f}"
    if yy:
        Y = np.concatenate(yy)
        out += f" | CTR all {Y.mean():.4f} cat-absent {Y[nc].mean():.4f} cat-present {Y[~nc].mean():.4f} f1<=0 {Y[fz].mean():.4f} f1>0 {Y[~fz].mean():.4f}"
    print(out, flush=True)
