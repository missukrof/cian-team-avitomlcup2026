# fresh4 H13h: past from an extra world only for rows WITHOUT a previous f5 observation in their own world (col 20 = has_prev flag).
import numpy as np

O = "work/fresh4_1118/data/feat"
D = "work/fresh_1113/data/feat"
for out, base, ext in [
    ("val_f5wxh", f"{O}/val_f5wx.npy", f"{O}/val_f5wxp.npy"),
    ("test_f5wvh", f"{D}/test_f5w.npy", f"{O}/test_f5wv.npy"),
]:
    B = np.load(base)
    E = np.load(ext)
    m = B[:, 20] == 0
    X = np.where(m[:, None], E, B)
    np.save(f"{O}/{out}.npy", X.astype(np.float16))
    print(
        out,
        "rows without past",
        round(float(m.mean()), 3),
        "of them get past",
        round(float(E[m, 20].astype(np.float32).mean()), 3),
        "changed rows",
        round(float((X != B).any(1).mean()), 3),
        flush=True,
    )
