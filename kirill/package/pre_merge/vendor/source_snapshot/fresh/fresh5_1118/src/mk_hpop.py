# H9: popularity bucket of history items = floor(log2(1+count in the corpus of all histories)); prints train/val/test distribution (shift check)
import numpy as np

D = "work/fresh_1113/data"
O = f"{D}/i2v"
D5 = "work/fresh5_1118/data/feat"
ptr = np.load(f"{O}/post_ptr.npy")
cnt = np.diff(ptr)
for s in ["val", "test", "train"]:
    tok = np.load(f"{O}/{s}_tok.npy", mmap_mode="r")
    out = np.lib.format.open_memmap(
        f"{D5}/{s}_hpop.npy", mode="w+", dtype=np.uint8, shape=(len(tok),)
    )
    hist = np.zeros(20)
    for i in range(0, len(tok), 50_000_000):
        t = np.asarray(tok[i : i + 50_000_000]).astype(np.int64)
        c = np.where(t >= 0, cnt[np.clip(t, 0, len(cnt) - 1)], 0)
        b = np.minimum(np.floor(np.log2(1 + c)), 18).astype(np.uint8) + 1
        b[t < 0] = 0
        out[i : i + len(t)] = b
        hist += np.bincount(b, minlength=20)
    out.flush()
    print(
        s,
        len(tok),
        "bucket share",
        (hist / hist.sum()).round(3).tolist(),
        "mean",
        round(float((hist * np.arange(20)).sum() / hist.sum()), 3),
        flush=True,
    )
print("hpop done")
