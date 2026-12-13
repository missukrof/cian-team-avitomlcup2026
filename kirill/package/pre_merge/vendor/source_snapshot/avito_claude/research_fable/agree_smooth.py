"""07.11: three checks on the z05 base (eps 0.05, k 0.05, ext), honest by val halves.
(1) single rules from the history table: zero the model adjustment / ext in feeds with cold share >= 0.5, with history <= 20, both.
(2) k by agreement of the lines in the feed: agreement = mean of per-feed std of the z blend (high = lines agree) or mean pairwise rank correlation of the 16 lines;
    k_feed = k x (1 + g x (agreement z-scored)), g in [-0.5, -0.25, 0.25, 0.5].
(3) item-level smoothing of the z blend: mean z of the same item in other val/test feeds within +-1 day (weight 1/(1+hours)), s += lam x (mean_other - own) on covered rows.
research_fable/agree_smooth.{log,json}."""

import glob, json, os, sys, numpy as np

os.environ["OMP_NUM_THREADS"] = "4"
os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
import pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
from blend import RUNS, future_flags
from train_nn import Split

va, te = Split("val"), Split("test")
nf = len(va)
y = np.asarray(va.a["c_y"]).astype(np.float64)
ts = np.asarray(va.a["timestamp"]).astype(np.int64)
fh, fc, _ = future_flags(va)
corr = 10.0 * fh - 0.5 * fc
fidr = np.repeat(np.arange(nf), va.n_cand)
pos_in = np.arange(len(y)) - va.c_off[fidr]
disc = 1.0 / np.log2(pos_in + 2.0)
npos = np.bincount(fidr, weights=y, minlength=nf)
cd = np.cumsum(1.0 / np.log2(np.arange(2, va.n_cand.max() + 2)))
idcg = np.where(npos > 0, cd[np.maximum(npos.astype(int) - 1, 0)], 1.0)


def ndcg(s):
    o = np.lexsort((y, -s, fidr))
    return np.where(
        npos > 0, np.bincount(fidr, weights=y[o] * disc, minlength=nf) / idcg, 1.0
    )


early_f = ts < np.median(ts)


def rz(sp, s):
    n = len(sp)
    fr = np.repeat(np.arange(n), sp.n_cand)
    pi = np.arange(len(s)) - sp.c_off[fr]
    dn = np.maximum(sp.n_cand - 1, 1)[fr].astype(np.float64)
    o = np.lexsort((pi, s, fr))
    r = np.empty(len(s))
    r[o] = np.arange(len(s)) - sp.c_off[fr[o]]
    r = r / dn
    mu = np.bincount(fr, weights=s, minlength=n) / sp.n_cand
    sd = (
        np.sqrt(
            np.maximum(
                np.bincount(fr, weights=s * s, minlength=n) / sp.n_cand - mu * mu, 0
            )
        )
        + 1e-9
    )
    return r, (s - mu[fr]) / sd[fr]


W = {
    "lagc2": 2,
    "t4c4": 2,
    "n3ac2_lo": 2,
    "sslc3_lo": 2,
    "s103c4_lo": 2,
    "m17c3_lo": 4,
    "m24c2_lo": 4,
    "m28c3_lo": 2,
}
RS = {}
ZS = {}
for sp, nm in [(va, "val"), (te, "test")]:
    R, Z, rl = 0.0, 0.0, []
    for k, w_ in W.items():
        for i in (0, 1):
            r, z = rz(
                sp, np.load(f"{RUNS}/ftval_{k}_s{i}/{nm}_scores.npy").astype(np.float64)
            )
            R = R + w_ * r
            Z = Z + w_ * z
            rl.append(r)
    RS[nm], ZS[nm] = R / (2 * sum(W.values())), Z / (2 * sum(W.values()))
    if nm == "val":
        RL = np.stack(rl, 1)
R, Z = RS["val"], ZS["val"]


def load_adj(V):
    av = np.load(f"research_fable/{V}_adj_val.npy").astype(np.float64)
    Xv = np.load(f"research_fable/{V}_X_val.npy")
    hv = np.isfinite(Xv[:, 5]) | (Xv[:, 21] > 0) | (Xv[:, 22] > 0)
    return np.where(hv, av - av[hv].mean(), 0.0), hv


a3, _ = load_adj("leak3")
a4, hv = load_adj("leak4")
a34 = 0.5 * (a3 + a4)
bE = np.load("research_fable/f5_bucket_ext_val.npy")
base_ctr = y.mean()
ext = np.zeros(len(y))
G = {
    "<30m": [0, 1, 2],
    "30m-24h": [3, 4, 5, 6, 7, 8],
    "1-2d": [9, 10, 11],
    "2-4d": [12, 13, 14],
}
KG = {"<30m": 0.1, "30m-24h": 0.07, "1-2d": 0.1, "2-4d": 0.1}
for g, ks in G.items():
    for b in ks:
        m = bE == b
        if m.sum() > 50:
            ext[m] = KG[g] * (y[m].mean() / base_ctr - 1)
base = R + 0.05 * Z + corr
n0 = ndcg(base + ext + 0.05 * a34)
out = {"ref": round(float(n0.mean()), 6)}
TAB = {}


def rep(name, s):
    n = ndcg(s)
    TAB[name] = n
    d = n - n0
    r = {
        "d": round(float(d.mean()), 6),
        "se": round(float(d.std() / np.sqrt(nf)), 6),
        "early": round(float(d[early_f].mean()), 6),
        "late": round(float(d[~early_f].mean()), 6),
    }
    out[name] = r
    print(name, json.dumps(r), flush=True)


def honest(names):
    for pick, ev, nm in [
        (early_f, ~early_f, "early->late"),
        (~early_f, early_f, "late->early"),
    ]:
        best = max(names, key=lambda n: TAB[n][pick].mean())
        d = TAB[best][ev] - n0[ev]
        print(
            f"  honest {nm}: pick {best}, gain on other half {d.mean():+.6f} (se {d.std() / np.sqrt(ev.sum()):.6f})",
            flush=True,
        )


# (1) segment rules
cold = np.load("runs/_cold_val.npy").astype(bool)
cs = (np.bincount(fidr, weights=cold.astype(float), minlength=nf) / va.n_cand)[fidr]
nh = np.asarray(va.n_hist)[fidr]
names = []
for rule, m in [
    ("cold>=0.5", cs >= 0.5),
    ("hist<=20", nh <= 20),
    ("cold>=0.5 or hist<=20", (cs >= 0.5) | (nh <= 20)),
]:
    for what in ["model", "ext", "both"]:
        fm = np.where(m, 0.0, 1.0) if what in ("model", "both") else 1.0
        fe = np.where(m, 0.0, 1.0) if what in ("ext", "both") else 1.0
        nm = f"zero {what} in {rule}"
        names.append(nm)
        rep(nm, base + fe * ext + fm * 0.05 * a34)
honest(names)
# (2) agreement
sdz = np.sqrt(
    np.maximum(
        np.bincount(fidr, weights=Z * Z, minlength=nf) / va.n_cand
        - (np.bincount(fidr, weights=Z, minlength=nf) / va.n_cand) ** 2,
        0,
    )
)  # per-feed std of the z blend: high = lines agree
# mean pairwise correlation of line ranks within feed (16 lines): corr of columns
num = np.zeros(nf)
cnt = 0
for i in range(RL.shape[1]):
    for j in range(i + 1, RL.shape[1]):
        xi, xj = RL[:, i], RL[:, j]
        mi = np.bincount(fidr, weights=xi, minlength=nf) / va.n_cand
        mj = np.bincount(fidr, weights=xj, minlength=nf) / va.n_cand
        cov = np.bincount(fidr, weights=xi * xj, minlength=nf) / va.n_cand - mi * mj
        vi = np.bincount(fidr, weights=xi * xi, minlength=nf) / va.n_cand - mi**2
        vj = np.bincount(fidr, weights=xj * xj, minlength=nf) / va.n_cand - mj**2
        num += cov / np.sqrt(np.maximum(vi * vj, 1e-12))
        cnt += 1
agree = num / cnt
print(
    "agreement: mean pairwise rank corr per feed: median",
    round(float(np.median(agree)), 3),
    "p10",
    round(float(np.percentile(agree, 10)), 3),
    "p90",
    round(float(np.percentile(agree, 90)), 3),
    "| std of z blend median",
    round(float(np.median(sdz)), 3),
    flush=True,
)
n_tmp = ndcg(base + ext + 0.05 * a34)
print(
    "ndcg by agreement quartile:",
    [
        round(float(n_tmp[(agree >= lo) & (agree < hi)].mean()), 4)
        for lo, hi in zip(
            np.percentile(agree, [0, 25, 50, 75]),
            np.r_[np.percentile(agree, [25, 50, 75]), agree.max() + 1e-9],
        )
    ],
    "| gain of adj by quartile:",
    [
        round(float((n_tmp - ndcg(base + ext))[(agree >= lo) & (agree < hi)].mean()), 5)
        for lo, hi in zip(
            np.percentile(agree, [0, 25, 50, 75]),
            np.r_[np.percentile(agree, [25, 50, 75]), agree.max() + 1e-9],
        )
    ],
    flush=True,
)
names = []
for src, arr in [("agree", agree), ("sdz", sdz)]:
    zs = ((arr - arr.mean()) / arr.std())[fidr]
    for g in [-0.5, -0.25, 0.25, 0.5]:
        f = np.clip(1 + g * zs, 0, 3)
        nm = f"k x (1 + {g} x z[{src}]) on both"
        names.append(nm)
        rep(nm, base + f * (ext + 0.05 * a34))
honest(names)
# (3) item-level smoothing of z across other val/test feeds within +-1 day
DATA = "work/avito_jupyter_bundle/work/data/competition"


def flat(t, cols):
    lens = pc.list_value_length(t["item_id"]).to_numpy(zero_copy_only=False)
    d = {}
    for c in cols:
        col = t[c].combine_chunks()
        d[c] = (
            col.flatten().to_numpy(zero_copy_only=False)
            if (pa.types.is_list(col.type) or pa.types.is_large_list(col.type))
            else np.repeat(col.to_numpy(zero_copy_only=False), lens)
        )
    return d


def load(split):
    cols = ["feed_id", "timestamp", "item_id"]
    parts = []
    for f in sorted(glob.glob(f"{DATA}/{split}/impressions/*.parquet")):
        d = flat(pq.read_table(f, columns=cols), cols)
        parts.append({k: v.astype(np.int64) for k, v in d.items()})
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


v, t_ = load("val"), load("test")


def key2(f, i):
    return (np.asarray(f, np.int64) << 32) | np.asarray(i, np.int64)


def to_raw(sp, raw):  # split row -> raw row index
    k_sp = key2(
        np.repeat(np.asarray(sp.a["feed_id"]), sp.n_cand), np.asarray(sp.a["c_item"])
    )
    k_raw = key2(raw["feed_id"], raw["item_id"])
    oo = np.argsort(k_raw)
    idx = np.searchsorted(k_raw[oo], k_sp)
    assert np.array_equal(k_raw[oo][idx], k_sp)
    return oo[idx]


iv, it = to_raw(va, v), to_raw(te, t_)
n_v = len(v["item_id"])
item = np.concatenate([v["item_id"], t_["item_id"]])
tsr = np.concatenate([v["timestamp"], t_["timestamp"]])
zall = np.zeros(len(item))
zall[iv] = Z
zall[n_v + it] = ZS["test"]  # z blend of every raw row (val and test)
o = np.lexsort((tsr, item))
it_s, ts_s, z_s = item[o], tsr[o], zall[o]
key = (it_s << 32) | ts_s
csum = np.r_[0, np.cumsum(z_s)]
cnt_ = np.r_[0, np.cumsum(np.ones(len(z_s)))]


def mean_other(win):
    lo = np.searchsorted(key, (it_s << 32) | (ts_s - win), side="left")
    hi = np.searchsorted(key, (it_s << 32) | (ts_s + win), side="right")
    s_ = csum[hi] - csum[lo] - z_s
    c_ = hi - lo - 1
    m = np.where(c_ > 0, s_ / np.maximum(c_, 1), np.nan)
    outm = np.empty(len(m))
    outm[o] = m
    outc = np.empty(len(m))
    outc[o] = c_
    return outm, outc


names = []
for win_h in [6, 24, 96]:
    mo, co = mean_other(win_h * 3600)
    mo_v, co_v = mo[iv], co[iv]
    has = np.isfinite(mo_v)
    print(
        f"win {win_h}h: share of val rows with other shows {has.mean():.4f}, corr(own z, mean other z) {np.corrcoef(Z[has], mo_v[has])[0, 1]:.3f}",
        flush=True,
    )
    for lam in [0.01, 0.02, 0.05, 0.1]:
        delta = np.where(has, mo_v - Z, 0.0)
        nm = f"smooth win {win_h}h lam {lam}"
        names.append(nm)
        rep(nm, base + ext + 0.05 * a34 + lam * delta)
honest(names)
json.dump(out, open("research_fable/agree_smooth.json", "w"), indent=1)
print("done", flush=True)
