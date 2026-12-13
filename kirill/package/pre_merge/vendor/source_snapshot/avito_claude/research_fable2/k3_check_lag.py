"""10.11 (Fable, section 18): checks of a time-respecting K3 array for train rows. Usage: k3_check_lag.py FILE LAG_MIN LAG_MAX TAG
(FILE in research_fable2/k3, e.g. train_c_k3_lag.npy 2 10 lag). CPU, read-only, writes research_fable2/k3_check_<TAG>.json.
(1) brute force on sampled train rows: feeds with the item in history, timestamp < t - lag (lag of stats_lag.py when LAG_MAX > LAG_MIN, else the
    constant LAG_MIN days), anonymous and own-user feeds dropped;
(2) AUC of the feature inside a feed on the 60 000 train feeds of k3_check.py (same sample), by user group and by day of train;
(3) share of rows with the feature and quantiles of the count by day of train, next to val and test of k3/<split>_c_k3.npy."""

import json, os, sys, time

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
from scipy.stats import rankdata

FILE, LMIN, LMAX, TAG = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
HOME = os.path.expanduser("~/avito_claude")
os.chdir(HOME)
PACK = "work/tmp/avito_claude/packed"
K3 = "research_fable2/k3"
OUT = f"research_fable2/k3_check_{TAG}.json"
assert not os.path.exists(OUT)
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)


def A(k, s="train"):
    return np.load(f"{PACK}/{s}/{k}.npy", mmap_mode="r")


nc = np.asarray(A("n_cand")).astype(np.int64)
NF = len(nc)
coff = np.r_[0, np.cumsum(nc)]
hoff = np.r_[0, np.cumsum(np.asarray(A("n_hist")).astype(np.int64))]
uid = np.asarray(A("user_id")).astype(np.int64)
fts = np.asarray(A("timestamp")).astype(np.int64)
trel = fts - fts.min()
lag = (
    (np.random.default_rng(2026).uniform(LMIN, LMAX, NF) * 86400).astype(np.int64)
    if LMAX > LMIN
    else np.full(NF, int(LMIN * 86400), np.int64)
)
cutf = trel - lag
u = np.asarray(A("user_emb")).astype(np.float32)
Un = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-6)
del u
x = np.load(f"{K3}/{FILE}", mmap_mode="r")
assert x.shape == (int(coff[-1]), 4)
res = {"file": FILE, "lag_days": [LMIN, LMAX]}
# ---------- (1) brute force
hitem = np.asarray(A("h_item"))
het = np.asarray(A("h_et"))
rng = np.random.default_rng(19)
head = np.asarray(x[:40_000_000])
feed_of = np.repeat(np.arange(NF), nc)[:40_000_000]
late = cutf[feed_of] > 3 * 86400
picks = list(
    rng.choice(np.flatnonzero((head[:, 0] > 0) & late), 14, replace=False)
) + list(rng.choice(np.flatnonzero(head[:, 0] == 0), 4, replace=False))
dg = np.asarray(np.load(f"{K3}/train_c_k3_diag.npy", mmap_mode="r")[:40_000_000, 1])
picks += list(rng.choice(np.flatnonzero((dg > 0) & late), 14, replace=False))
del head, dg, late
err = {"n_all": 0.0, "cos_all": 0.0, "n_s": 0.0, "cos_s": 0.0}
own_seen = 0
for row in picks:
    row = int(row)
    feed = int(feed_of[row])
    item = int(A("c_item")[row])
    usr = int(uid[feed])
    cut = int(cutf[feed])
    e = np.flatnonzero(hitem == item)
    f = np.searchsorted(hoff, e, "right") - 1
    got = np.asarray(x[row]).astype(np.float64)
    for tag, sel, a in (("all", np.ones(len(e), bool), 0), ("s", het[e] != 1, 2)):
        fu = np.unique(f[sel])
        fu = fu[(uid[fu] > 0) & (trel[fu] < cut)]
        if tag == "all":
            own_seen += int((uid[fu] == usr).sum()) if usr > 0 else 0
        if usr > 0:
            fu = fu[uid[fu] != usr]
        v = Un[fu].astype(np.float64).sum(0)
        n = np.linalg.norm(v)
        cs = float(v @ Un[feed] / n) if (len(fu) and n > 1e-3) else 0.0
        err[f"n_{tag}"] = max(err[f"n_{tag}"], abs(got[a] - len(fu)))
        err[f"cos_{tag}"] = max(err[f"cos_{tag}"], abs(got[a + 1] - cs))
res["brute_force"] = {
    "rows_checked": len(picks),
    "own_earlier_feeds_met": own_seen,
    "max_abs_error": {k: round(v, 7) for k, v in err.items()},
}
log("brute force", json.dumps(res["brute_force"]))
del hitem, het, feed_of


# ---------- (2) within-feed AUC on the sample of k3_check.py
def feed_auc(v, y, off):
    out = np.full(len(off) - 1, np.nan)
    for i in range(len(off) - 1):
        yy = y[off[i] : off[i + 1]]
        p = int(yy.sum())
        n = len(yy) - p
        if p == 0 or n == 0:
            continue
        r = rankdata(v[off[i] : off[i + 1]])
        out[i] = (r[yy > 0].sum() - p * (p + 1) / 2) / (p * n)
    return out


def ms(a):
    a = a[np.isfinite(a)]
    return (
        [
            round(float(a.mean()), 4),
            round(float(a.std(ddof=1) / np.sqrt(len(a))), 4),
            int(len(a)),
        ]
        if len(a) > 1
        else None
    )


feeds = np.sort(np.random.default_rng(18).choice(NF, 60000, replace=False))
rows = np.concatenate([np.arange(coff[i], coff[i + 1]) for i in feeds])
L = nc[feeds]
off = np.r_[0, np.cumsum(L)]
xs = np.asarray(x[rows])
x0 = np.asarray(np.load(f"{K3}/train_c_k3.npy", mmap_mode="r")[rows])
y = np.asarray(A("c_y")[rows]).astype(np.int8)
alluid = np.concatenate(
    [np.asarray(A("user_id", s)).astype(np.int64) for s in ("train", "val", "test")]
)
uu, uc = np.unique(alluid[alluid > 0], return_counts=True)
j = np.minimum(np.searchsorted(uu, uid[feeds]), len(uu) - 1)
nfe = np.where((uu[j] == uid[feeds]) & (uid[feeds] > 0), uc[j], 0)
day = trel[feeds] // 86400
grp = {
    "all_feeds": np.ones(len(feeds), bool),
    "user_one_feed": nfe == 1,
    "user_several_feeds": nfe >= 2,
    "days_0_6": day < 7,
    "days_7_10": (day >= 7) & (day < 11),
    "days_11_13": day >= 11,
}
has = np.add.reduceat((xs[:, 0] > 0).astype(np.int64), off[:-1]) > 0
grp["feeds_with_the_feature"] = has
auc = {}
for name, v in (
    ("cos_all", xs[:, 1]),
    ("cos_s", xs[:, 3]),
    ("n_all", xs[:, 0]),
    ("cos_all_no_time", x0[:, 1]),
    ("cos_s_no_time", x0[:, 3]),
    ("n_all_no_time", x0[:, 0]),
):
    a = feed_auc(v, y, off)
    auc[name] = {g: ms(a[m]) for g, m in grp.items()}
    log(name, json.dumps(auc[name]))
res["within_feed_auc_train"] = auc
# ---------- (3) coverage by day
fday = np.repeat(day, L)
cov = {}
for lo_, hi_ in ((0, 4), (4, 7), (7, 9), (9, 11), (11, 12), (12, 13), (13, 14)):
    m = (fday >= lo_) & (fday < hi_)
    if m.any():
        cov[f"days_{lo_}_{hi_ - 1}"] = {
            "rows": int(m.sum()),
            "with_all": round(float((xs[m, 0] > 0).mean()), 4),
            "with_s": round(float((xs[m, 2] > 0).mean()), 4),
            "n_all_q50_q90_q99": [
                float(q) for q in np.quantile(xs[m, 0], [0.5, 0.9, 0.99])
            ],
            "no_time_with_all": round(float((x0[m, 0] > 0).mean()), 4),
        }
cov["train_sample"] = {
    "with_all": round(float((xs[:, 0] > 0).mean()), 4),
    "with_s": round(float((xs[:, 2] > 0).mean()), 4),
    "n_all_q50_q90_q99": [float(q) for q in np.quantile(xs[:, 0], [0.5, 0.9, 0.99])],
    "cos_all_mean": round(float(xs[xs[:, 0] > 0, 1].mean()), 4),
}
for s in ("val", "test"):
    z = np.load(f"{K3}/{s}_c_k3.npy")
    cov[s] = {
        "with_all": round(float((z[:, 0] > 0).mean()), 4),
        "with_s": round(float((z[:, 2] > 0).mean()), 4),
        "n_all_q50_q90_q99": [float(q) for q in np.quantile(z[:, 0], [0.5, 0.9, 0.99])],
        "cos_all_mean": round(float(z[z[:, 0] > 0, 1].mean()), 4),
    }
res["coverage"] = cov
log(json.dumps(cov))
json.dump(res, open(OUT, "x"), indent=1)
log("DONE")
