# Item time-series features of f5 (slowly updated item stat) and observation counts around each val/test candidate row.
import sys, os, time, json

sys.path.insert(0, "work/fresh_1113/pylib")
import numpy as np, polars as pl

D = "work/fresh_1113/data"
t0 = time.time()
vt = np.unique(
    np.concatenate([np.load(f"{D}/{s}/c_item_id.npy") for s in ["val", "test"]])
)
fr = []
for si, s in enumerate(["train", "val", "test"]):
    M = np.load(f"{D}/{s}/M.npy").astype(np.int64)
    ts = np.load(f"{D}/{s}/ts.npy")
    ci = np.load(f"{D}/{s}/c_item_id.npy", mmap_mode="r")
    f5 = np.load(f"{D}/{s}/c_f5.npy", mmap_mode="r")
    f4 = np.load(f"{D}/{s}/c_f4.npy", mmap_mode="r")
    off = np.r_[0, np.cumsum(M)]
    CH = 2_000_00
    for a in range(0, len(M), CH):
        b = min(len(M), a + CH)
        r0, r1 = off[a], off[b]
        it = np.asarray(ci[r0:r1])
        j = np.searchsorted(vt, it)
        j[j >= len(vt)] = 0
        ok = vt[j] == it
        rows = np.arange(r0, r1)[ok]
        fr.append(
            pl.DataFrame(
                {
                    "item": it[ok],
                    "ts": np.repeat(ts[a:b], M[a:b])[ok],
                    "f5": np.asarray(f5[r0:r1])[ok],
                    "f4": np.asarray(f4[r0:r1])[ok],
                    "split": np.full(ok.sum(), si, np.int8),
                    "row": rows,
                }
            )
        )
    print(s, "collected", round(time.time() - t0), flush=True)
o = pl.concat(fr).sort(["item", "ts"])
del fr
print("obs", len(o), round(time.time() - t0), flush=True)
# collapse to distinct (item, ts) points
g = o.group_by(["item", "ts"], maintain_order=True).agg(
    pl.col("f5").first(),
    pl.col("f4").first(),
    pl.len().alias("k"),
    pl.col("split").min().alias("smin"),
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
        pl.col("ts").min().over("item").alias("ts_first"),
    ]
)
# next CHANGE of f5 (first later point with different f5): approximate using run boundaries
g = g.with_columns(
    (pl.col("f5") != pl.col("p_f5")).fill_null(True).cum_sum().over("item").alias("run")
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
    pl.col("r_f5").shift(1).over("item").alias("pr_f5"),
    pl.col("r_ts1").shift(1).over("item").alias("pr_ts1"),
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
        (pl.col("ts") - pl.col("ts_first")).alias("span_before"),
        (pl.col("nr_f5") - pl.col("f5")).alias("d_nextrun"),
        (pl.col("nr_ts0") - pl.col("ts")).alias("dt_nextrun"),
        (pl.col("nr2_f5") - pl.col("f5")).alias("d_nextrun2"),
        (pl.col("f5") - pl.col("pr_f5")).alias("d_prevrun"),
        (pl.col("ts") - pl.col("r_ts0")).alias("run_age"),
        (pl.col("r_ts1") - pl.col("ts")).alias("run_left"),
    ]
)
names = [c for c in feat.columns if c not in ("item", "ts")]
for si, s in [(1, "val"), (2, "test")]:
    rows = (
        o.filter(pl.col("split") == si)
        .select(["item", "ts", "row"])
        .join(feat, on=["item", "ts"], how="left")
        .sort("row")
    )
    X = rows.select(names).to_numpy().astype(np.float32)
    np.save(f"{D}/feat/{s}_f5dyn.npy", X)
    print(s, X.shape, np.isnan(X).mean(0).round(2), flush=True)
json.dump(names, open(f"{D}/feat/f5dyn_names.json", "w"))
print("done", round(time.time() - t0), flush=True)
