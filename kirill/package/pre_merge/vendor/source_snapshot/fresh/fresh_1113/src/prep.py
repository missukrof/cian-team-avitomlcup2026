# Convert parquet feeds -> flat numpy arrays (own clean pipeline)
import sys, os, glob, json, time

sys.path.insert(0, "work/fresh_1113/pylib")
import numpy as np, polars as pl

DATA = "work/avito_jupyter_bundle/work/data/competition"
OUT = "work/fresh_1113/data"


def run(split):
    files = sorted(glob.glob(f"{DATA}/{split}/impressions/part-*.parquet"))
    d = f"{OUT}/{split}"
    os.makedirs(d, exist_ok=True)
    has_t = split != "test"
    has_p = split == "train"
    # pass 1: sizes
    meta = (
        pl.scan_parquet(files)
        .select(
            pl.col("item_id").list.len().alias("M"),
            pl.col("history__item_id").list.len().alias("H"),
        )
        .collect()
    )
    N = len(meta)
    NC = int(meta["M"].sum())
    NH = int(meta["H"].sum())
    print(split, N, NC, NH, flush=True)
    mm = lambda name, dt, shape: np.lib.format.open_memmap(
        f"{d}/{name}.npy", mode="w+", dtype=dt, shape=shape
    )
    F = {
        k: mm(k, dt, (N,))
        for k, dt in [
            ("feed_id", "i4"),
            ("ts", "i4"),
            ("user_id", "i4"),
            ("M", "i4"),
            ("H", "i4"),
        ]
    }
    UE = mm("user_emb", "i1", (N, 128))
    C = {
        k: mm("c_" + k, dt, (NC,))
        for k, dt in [
            ("item_id", "i4"),
            ("emb", "i4"),
            ("cat", "i1"),
            ("f1", "f4"),
            ("f2", "f4"),
            ("f3", "f4"),
            ("f4", "f4"),
            ("f5", "f4"),
        ]
    }
    if has_t:
        C["target"] = mm("c_target", "i1", (NC,))
    if has_p:
        C["pos"] = mm("c_pos", "i2", (NC,))
    Hh = {
        k: mm("h_" + k, dt, (NH,))
        for k, dt in [
            ("item_id", "i4"),
            ("emb", "i4"),
            ("cat", "i1"),
            ("etype", "i1"),
            ("esrc", "i1"),
        ]
    }
    cmap = {
        "item_id": "item_id",
        "emb": "item_id__embedding_idx",
        "cat": "category_id",
        "f1": "f1",
        "f2": "f2",
        "f3": "f3",
        "f4": "f4",
        "f5": "f5",
        "target": "target",
        "pos": "pos",
    }
    hmap = {
        "item_id": "history__item_id",
        "emb": "history__item_id__embedding_idx",
        "cat": "history__category_id",
        "etype": "history__event_type",
        "esrc": "history__event_source",
    }
    i = 0
    ic = 0
    ih = 0
    t0 = time.time()
    for fi, f in enumerate(files):
        df = pl.read_parquet(f)
        n = len(df)
        M = df["item_id"].list.len().to_numpy()
        H = df["history__item_id"].list.len().to_numpy()
        F["feed_id"][i : i + n] = df["feed_id"].to_numpy()
        F["ts"][i : i + n] = df["timestamp"].to_numpy()
        F["user_id"][i : i + n] = df["user_id"].to_numpy()
        F["M"][i : i + n] = M
        F["H"][i : i + n] = H
        UE[i : i + n] = df["user_embedding"].explode().to_numpy().reshape(n, 128)
        nc = int(M.sum())
        nh = int(H.sum())
        for k, arr in C.items():
            arr[ic : ic + nc] = df[cmap[k]].explode().to_numpy()
        if nh:
            for k, arr in Hh.items():
                arr[ih : ih + nh] = df[hmap[k]].explode().drop_nulls().to_numpy()
        i += n
        ic += nc
        ih += nh
        if fi % 32 == 0:
            print(split, fi, len(files), round(time.time() - t0), flush=True)
    assert i == N and ic == NC and ih == NH, (i, N, ic, NC, ih, NH)
    for a in list(F.values()) + [UE] + list(C.values()) + list(Hh.values()):
        a.flush()
    print("done", split, round(time.time() - t0), flush=True)


for s in sys.argv[1:]:
    run(s)
