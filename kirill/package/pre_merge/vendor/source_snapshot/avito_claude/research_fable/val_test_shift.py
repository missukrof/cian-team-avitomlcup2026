"""07.11: val vs test (public / private) distributions that matter for the best recipe: n_cand, n_hist, cold share, future flags, f5 bucket coverage, model coverage, horizon.
research_fable/val_test_shift.{log,json}. Read-only."""

import json, os, sys, time, numpy as np

os.environ["OMP_NUM_THREADS"] = "4"
os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
from blend import future_flags
from train_nn import Split

t0 = time.time()
OUT = {}


def log(*a):
    print(*a, f"[{time.time() - t0:.0f}s]", flush=True)


def stats(sp, name, sel=None):
    nf = len(sp)
    nc = sp.n_cand
    nh = np.asarray(sp.n_hist)
    ts = np.asarray(sp.a["timestamp"]).astype(np.int64)
    sel = np.ones(nf, bool) if sel is None else sel
    fidr = np.repeat(np.arange(nf), nc)
    rows = sel[fidr]
    fh, fc, _ = future_flags(sp)
    r = {
        "feeds": int(sel.sum()),
        "ncand_mean": round(float(nc[sel].mean()), 1),
        "ncand_p50": float(np.median(nc[sel])),
        "ncand>200": round(float((nc[sel] > 200).mean()), 3),
        "ncand<=20": round(float((nc[sel] <= 20).mean()), 3),
        "nhist_p50": float(np.median(nh[sel])),
        "nhist<=20": round(float((nh[sel] <= 20).mean()), 3),
        "nhist>100": round(float((nh[sel] > 100).mean()), 3),
        "future_hist_flag_rows": round(float(fh[rows].mean()), 4),
        "future_cand_repeat_rows": round(float(fc[rows].mean()), 4),
        "feeds_per_user_mean": round(
            float(nf / len(np.unique(np.asarray(sp.a["user_id"])[sel]))), 3
        )
        if "user_id" in sp.a
        else None,
    }
    for cf, bf, hv in (
        [("runs/_cold_val.npy", "research_fable/f5_bucket_ext_val.npy", None)]
        if name.startswith("val")
        else [
            (
                "runs/_cold_test.npy",
                "research_fable/f5_bucket_ext_test.npy",
                "research_fable/leak4_hasfut_test.npy",
            )
        ]
    ):
        if os.path.exists(cf):
            cold = np.load(cf).astype(bool)
            r["cold_rows"] = round(float(cold[rows].mean()), 3)
        if os.path.exists(bf):
            b = np.load(bf)
            r["f5_bucket_not_none"] = round(float((b[rows] < 15).mean()), 3)
            r["f5_2-4d"] = round(float(((b[rows] >= 12) & (b[rows] <= 14)).mean()), 3)
            r["f5_<30m"] = round(float((b[rows] <= 2).mean()), 3)
        if hv and os.path.exists(hv):
            h = np.load(hv).astype(bool)
            r["model_cover_rows"] = round(float(h[rows].mean()), 3)
    if name.startswith("val"):
        Xv = np.load("research_fable/leak4_X_val.npy", mmap_mode="r")
        hvv = np.isfinite(Xv[:, 5]) | (Xv[:, 21] > 0) | (Xv[:, 22] > 0)
        r["model_cover_rows"] = round(float(hvv[rows].mean()), 3)
    horizon_h = (ts.max() - ts) / 3600.0
    r["horizon_h_p50"] = round(float(np.median(horizon_h[sel])), 1)
    r["horizon<24h"] = round(float((horizon_h[sel] < 24).mean()), 3)
    OUT[name] = r
    log(name, json.dumps(r))


va = Split("val")
stats(va, "val")
ts = np.asarray(va.a["timestamp"]).astype(np.int64)
stats(va, "val early", ts < np.median(ts))
stats(va, "val late", ts >= np.median(ts))
te = Split("test")
tst = np.asarray(te.a["timestamp"]).astype(np.int64)
order = np.argsort(tst, kind="stable")
pub = np.zeros(len(te), bool)
pub[order[: int(round(0.3 * len(te)))]] = True
stats(te, "test public", pub)
stats(te, "test private", ~pub)
json.dump(OUT, open("research_fable/val_test_shift.json", "w"), indent=1)
log("done")
