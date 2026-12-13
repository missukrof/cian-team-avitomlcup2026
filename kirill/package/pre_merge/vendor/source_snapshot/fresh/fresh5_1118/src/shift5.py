# remaining train -> val/test shift of the 98 tabular candidate features (standardised mean difference, share of exact zeros)
import numpy as np, json

D = "work/fresh_1113/data/feat"
names = json.load(open(f"{D}/val_v1_names.json"))
X = {k: np.load(f"{D}/{k}_v1_X.npy", mmap_mode="r") for k in ["tr400", "val", "test"]}
n = 3_000_000
S = {k: np.asarray(v[:n]).astype(np.float64) for k, v in X.items()}
res = []
for j, nm in enumerate(names):
    a, b, c = S["tr400"][:, j], S["val"][:, j], S["test"][:, j]
    sd = a.std() + 1e-9
    res.append(
        (
            abs(b.mean() - a.mean()) / sd,
            nm,
            a.mean(),
            b.mean(),
            c.mean(),
            sd,
            (a == 0).mean(),
            (b == 0).mean(),
        )
    )
for r in sorted(res, reverse=True)[:28]:
    print(
        f"{r[1]:16s} smd {r[0]:.2f} | mean train {r[2]:.3f} val {r[3]:.3f} test {r[4]:.3f} | sd {r[5]:.3f} | zeros train {r[6]:.3f} val {r[7]:.3f}"
    )
