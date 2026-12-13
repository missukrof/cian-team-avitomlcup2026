import numpy as np, json, datetime as dt

PACK = "work/tmp/avito_claude/packed"


def load(s):
    d = f"{PACK}/{s}"
    meta = json.load(open(f"{d}/meta.json"))
    return {k: np.load(f"{d}/{k}.npy", mmap_mode="r") for k in meta if k != "feeds"}


out = {}
MSK = 3 * 3600


def day(ts):
    return (ts.astype(np.int64) + MSK) // 86400


def wd(ts):
    return (
        (ts.astype(np.int64) + MSK) // 86400 + 3
    ) % 7  # 0=Mon (1970-01-01 Thu => +3)


for s in ("train", "val", "test"):
    a = load(s)
    ts = np.asarray(a["timestamp"])
    d = day(ts)
    u, c = np.unique(d, return_counts=True)
    out[f"{s}_feeds_by_day"] = {
        dt.datetime.utcfromtimestamp(int(x) * 86400).strftime("%Y-%m-%d %a"): int(n)
        for x, n in zip(u, c)
    }
    if s == "test":
        srt = np.sort(ts)
        b = srt[int(0.3 * len(srt))]
        out["test_public_boundary_msk"] = dt.datetime.utcfromtimestamp(
            int(b) + MSK
        ).strftime("%Y-%m-%d %a %H:%M")
        out["test_public_wd_share"] = {
            "sat_sun": float(np.isin(wd(ts[ts < b]), [5, 6]).mean())
        }
        out["test_private_wd_share"] = {
            "sat_sun": float(np.isin(wd(ts[ts >= b]), [5, 6]).mean())
        }
        h = ((ts.astype(np.int64) + MSK) % 86400) // 3600
        out["test_public_hour_mean"] = float(h[ts < b].mean())
        out["test_private_hour_mean"] = float(h[ts >= b].mean())
    if s == "val":
        h = ((ts.astype(np.int64) + MSK) % 86400) // 3600
        out["val_hour_mean"] = float(h.mean())
    if s == "train":
        nc = np.asarray(a["n_cand"])
        nh = np.asarray(a["n_hist"])
        co = np.concatenate([[0], np.cumsum(nc, dtype=np.int64)])
        y = np.asarray(a["c_y"])
        npos = np.add.reduceat(y.astype(np.int32), co[:-1])
        pos = np.asarray(a["c_pos"])
        w = wd(ts)
        wk = np.isin(w, [5, 6])
        st = np.load(f"{PACK}/train/c_stats_lag.npy", mmap_mode="r")
        res = {}
        for name, m in (("weekend", wk), ("weekday", ~wk)):
            rows = np.repeat(m, nc)
            top = rows & (pos < 5)
            res[name] = {
                "feeds": int(m.sum()),
                "npos_mean": float(npos[m].mean()),
                "ncand_median": float(np.median(nc[m])),
                "nhist_median": float(np.median(nh[m])),
                "hist256": float((nh[m] >= 256).mean()),
                "ctr_all": float(y[rows].mean()),
                "ctr_top5": float(y[top].mean()),
                "ctr_pos0": float(y[rows & (pos == 0)].mean()),
                "ctr_pos20_49": float(y[rows & (pos >= 20) & (pos < 50)].mean()),
                "cold_lag_share": float((np.asarray(st[rows, 0]) == 0).mean()),
            }
        out["train_weekend_vs_weekday"] = res
        # по дням: ctr_all и npos
        byday = {}
        for x in np.unique(d):
            m = d == x
            rows = np.repeat(m, nc)
            byday[dt.datetime.utcfromtimestamp(int(x) * 86400).strftime("%m-%d %a")] = [
                int(m.sum()),
                round(float(y[rows].mean()), 5),
                round(float(np.median(nc[m])), 1),
            ]
        out["train_by_day"] = byday
json.dump(out, open("logs/fable_time_probe.json", "w"), indent=1)
print(json.dumps(out, indent=1, ensure_ascii=False))
