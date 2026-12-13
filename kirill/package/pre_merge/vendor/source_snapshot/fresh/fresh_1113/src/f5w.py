# f5 "world" features for ALL splits as model inputs: train feeds are randomly partitioned into worlds of ~100k feeds (test-like density over consecutive days);
# inside each world, per (item, time) we look at previous/next observations of f5. val world = val only, test world = test only. Stored signed-log transformed + 3 presence flags.
import sys, os, time, json

os.environ.setdefault("POLARS_MAX_THREADS", "2")
sys.path.insert(0, "work/fresh_1113/pylib")
import numpy as np, polars as pl
from multiprocessing import Pool

D = "work/fresh_1113/data"
t0 = time.time()
NW = int(sys.argv[1]) if len(sys.argv) > 1 else 8
NWORLD = 31


def world_feats(item, ts, f5):
    o = pl.DataFrame(
        {"item": item, "ts": ts, "f5": f5, "row": np.arange(len(item))}
    ).sort(["item", "ts"])
    g = o.group_by(["item", "ts"], maintain_order=True).agg(
        pl.col("f5").first(), pl.len().alias("k")
    )
    g = g.with_columns(
        [pl.col(c).shift(-1).over("item").alias("n_" + c) for c in ["ts", "f5"]]
        + [pl.col(c).shift(1).over("item").alias("p_" + c) for c in ["ts", "f5"]]
        + [pl.col(c).shift(-2).over("item").alias("n2_" + c) for c in ["ts", "f5"]]
        + [
            pl.col("k").cum_sum().over("item").alias("cum_k"),
            pl.col("k").sum().over("item").alias("tot_k"),
            pl.col("f5").reverse().cum_max().reverse().over("item").alias("fmax_from"),
            pl.col("f5").reverse().cum_min().reverse().over("item").alias("fmin_from"),
            pl.col("ts").max().over("item").alias("ts_last"),
        ]
    )
    g = g.with_columns(
        (pl.col("f5") != pl.col("p_f5"))
        .fill_null(True)
        .cum_sum()
        .over("item")
        .alias("run")
    )
    runs = g.group_by(["item", "run"], maintain_order=True).agg(
        pl.col("ts").min().alias("r_ts0"),
        pl.col("ts").max().alias("r_ts1"),
        pl.col("f5").first().alias("r_f5"),
    )
    runs = runs.with_columns(
        pl.col("r_f5").shift(-1).over("item").alias("nr_f5"),
        pl.col("r_ts0").shift(-1).over("item").alias("nr_ts0"),
        pl.col("r_f5").shift(-2).over("item").alias("nr2_f5"),
        pl.col("r_ts0").shift(-2).over("item").alias("nr2_ts0"),
        pl.col("r_f5").shift(1).over("item").alias("pr_f5"),
    )
    g = g.join(runs, on=["item", "run"], how="left")
    feat = g.select(
        [
            "item",
            "ts",
            (pl.col("n_f5") - pl.col("f5")).alias("d_next"),
            (pl.col("n_ts") - pl.col("ts")).alias("dt_next"),
            (pl.col("f5") - pl.col("p_f5")).alias("d_prev"),
            (pl.col("ts") - pl.col("p_ts")).alias("dt_prev"),
            (pl.col("n2_f5") - pl.col("f5")).alias("d_next2"),
            (pl.col("fmax_from") - pl.col("f5")).alias("d_fmax"),
            (pl.col("fmin_from") - pl.col("f5")).alias("d_fmin"),
            (pl.col("tot_k") - pl.col("cum_k")).alias("n_after"),
            (pl.col("cum_k") - pl.col("k")).alias("n_before"),
            pl.col("k").alias("n_same_ts"),
            (pl.col("ts_last") - pl.col("ts")).alias("span_after"),
            (pl.col("nr_f5") - pl.col("f5")).alias("d_nextrun"),
            (pl.col("nr_ts0") - pl.col("ts")).alias("dt_nextrun"),
            (pl.col("nr2_f5") - pl.col("f5")).alias("d_nextrun2"),
            (pl.col("nr2_ts0") - pl.col("ts")).alias("dt_nextrun2"),
            (pl.col("f5") - pl.col("pr_f5")).alias("d_prevrun"),
            (pl.col("ts") - pl.col("r_ts0")).alias("run_age"),
            (pl.col("r_ts1") - pl.col("ts")).alias("run_left"),
            ((pl.col("nr_f5") - pl.col("f5")) / (pl.col("f5") + 0.02)).alias(
                "rel_nextrun"
            ),
        ]
    )
    nm = [c for c in feat.columns if c not in ("item", "ts")]
    F = (
        o.select(["item", "ts", "row"])
        .join(feat, on=["item", "ts"], how="left")
        .sort("row")
        .select(nm)
        .to_numpy()
        .astype(np.float64)
    )
    flags = np.stack(
        [~np.isnan(F[:, 0]), ~np.isnan(F[:, 2]), ~np.isnan(F[:, 11])], 1
    ).astype(np.float64)
    F = np.nan_to_num(F, nan=0.0)
    # deltas of f5 are small -> scale x20 before signed log; times in hours
    for j in (0, 2, 4, 5, 6, 11, 13, 15, 18):
        F[:, j] *= 20.0
    for j in (1, 3, 10, 12, 14, 16, 17):
        F[:, j] /= 3600.0
    return np.concatenate([np.sign(F) * np.log1p(np.abs(F)), flags], 1).astype(
        np.float16
    )


NC = 22


def job(args):
    s, w, feeds = args
    M = np.load(f"{D}/{s}/M.npy").astype(np.int64)
    off = np.r_[0, np.cumsum(M)]
    ts = np.load(f"{D}/{s}/ts.npy")
    rows = np.concatenate([np.arange(off[i], off[i + 1]) for i in feeds])
    ci = np.load(f"{D}/{s}/c_item_id.npy", mmap_mode="r")
    f5 = np.load(f"{D}/{s}/c_f5.npy", mmap_mode="r")
    F = world_feats(
        np.asarray(ci[rows]), np.repeat(ts[feeds], M[feeds]), np.asarray(f5[rows])
    )
    X = np.load(f"{D}/feat/{s}_f5w.npy", mmap_mode="r+")
    X[rows] = F
    X.flush()
    return s, w, len(rows)


tasks = []
for s in ["val", "test", "train"]:
    M = np.load(f"{D}/{s}/M.npy").astype(np.int64)
    N = len(M)
    np.lib.format.open_memmap(
        f"{D}/feat/{s}_f5w.npy", mode="w+", dtype=np.float16, shape=(int(M.sum()), NC)
    ).flush()
    if s == "train":
        wid = np.random.default_rng(123).permutation(N) % NWORLD
        np.save(f"{D}/feat/train_f5w_world.npy", wid.astype(np.int8))
        tasks += [(s, w, np.flatnonzero(wid == w)) for w in range(NWORLD)]
    else:
        tasks.append((s, 0, np.arange(N)))
with Pool(NW) as pool:
    for s, w, n in pool.imap_unordered(job, tasks):
        print(s, "world", w, "rows", n, round(time.time() - t0), flush=True)
print("done", round(time.time() - t0), flush=True)
