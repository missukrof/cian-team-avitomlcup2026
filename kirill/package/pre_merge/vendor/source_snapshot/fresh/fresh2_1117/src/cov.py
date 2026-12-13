# cov.py : coverage of train-derived candidate features by split (share of rows with nonzero), and mean of count-like columns. Leak check like ist2.
import numpy as np, json

D = "work/fresh_1113/data/feat"
rng = np.random.default_rng(0)
cn = json.load(open(f"{D}/cf_names.json"))
for s in ["train", "val", "test"]:
    out = []
    for n in ["covis2", "cf", "ist2"]:
        a = np.load(f"{D}/{s}_{n}.npy", mmap_mode="r")
        idx = np.sort(rng.choice(a.shape[0], min(a.shape[0], 2_000_000), replace=False))
        x = np.asarray(a[idx], dtype=np.float32)
        if n == "cf":
            for c in ["cf_nnz", "cf_lognX", "cf_maxcos", "cf_sumP"]:
                j = cn.index(c)
                out.append(
                    f"{c}>0 {np.mean(x[:, j] > 0):.3f} mean {np.nanmean(x[:, j]):.3f}"
                )
        elif n == "covis2":
            out.append(
                f"covis2 any>0 {np.mean((x > 0).any(1)):.3f} col0 mean {np.nanmean(x[:, 0]):.3f} ncol {x.shape[1]}"
            )
        else:
            out.append(f"ist2 n>0 {np.mean(x[:, 0] > 0):.3f}")
    print(s, " | ".join(out), flush=True)
