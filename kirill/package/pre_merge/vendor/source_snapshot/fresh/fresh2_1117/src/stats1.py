import numpy as np

D = "work/fresh_1113/data"
for s in ["train", "val", "test"]:
    M = np.load(f"{D}/{s}/M.npy").astype(np.int64)
    H = np.load(f"{D}/{s}/H.npy")
    print(
        s,
        "N",
        len(M),
        "M mean",
        M.mean().round(1),
        "q",
        np.percentile(M, [5, 25, 50, 75, 95, 99]).tolist(),
        "H mean",
        H.mean().round(1),
        "frac H=256",
        (H >= 256).mean().round(3),
    )
    if s != "test":
        t = np.load(f"{D}/{s}/c_target.npy", mmap_mode="r")
        off = np.r_[0, np.cumsum(M)]
        npos = np.add.reduceat(np.asarray(t).astype(np.int64), off[:-1])
        print(
            "  clicks/feed mean",
            npos.mean().round(2),
            "q",
            np.percentile(npos, [25, 50, 75, 95]).tolist(),
            "frac 1 click",
            (npos == 1).mean().round(3),
            "ctr",
            (npos.sum() / M.sum()).round(4),
        )
        # where is last click relative to feed end (train has pos)
        if s == "train":
            p = np.load(f"{D}/{s}/c_pos.npy", mmap_mode="r")
            idx = np.arange(0, len(M), 50)
            mx = []
            lc = []
            mn = []
            for i in idx:
                pp = np.asarray(p[off[i] : off[i + 1]])
                tt = np.asarray(t[off[i] : off[i + 1]])
                mx.append(pp.max())
                mn.append(pp.min())
                lc.append(pp[tt > 0].max() if tt.any() else -1)
            mx = np.array(mx)
            lc = np.array(lc)
            mn = np.array(mn)
            print(
                "  pos min mean",
                mn.mean(),
                "pos max - M",
                (mx + 1 - M[idx]).mean(),
                "lastclick==max",
                (lc == mx).mean().round(3),
                "M",
                M[idx].mean(),
            )
