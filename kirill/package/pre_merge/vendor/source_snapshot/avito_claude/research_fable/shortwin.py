"""07.11 (night): ideas from the RecSys Challenge 2024 winners (DeNA): item appearances across all users in short windows around the impression
(-5..+5 min, -11..-1 min), normalized within the impression's candidate set. Here: for each val/test row - number of OTHER shows of the same item
in val + test within windows after (0-5 m, 5-30 m, 30 m - 2 h) and before (-5-0 m, -30-(-5) m, -2 h-(-30 m)) the feed time; normalized within feed
(share of the feed's total, and rank within feed). CTR lifts on val by bucket, coverage; honest-by-halves correction on the z05 base.
Also: global z-score (over all rows) instead of per-feed z in the rank + eps z blend. research_fable/shortwin.{log,json}."""

import glob, json, os, sys, numpy as np

os.environ["OMP_NUM_THREADS"] = "4"
os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
import pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
from blend import RUNS, future_flags
from train_nn import Split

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


v, te_ = load("val"), load("test")
n_v = len(v["item_id"])
item = np.concatenate([v["item_id"], te_["item_id"]])
tsr = np.concatenate([v["timestamp"], te_["timestamp"]])
o = np.lexsort((tsr, item))
it_s, ts_s = item[o], tsr[o]
key = (it_s << 32) | ts_s


def cnt(lo, hi):  # other shows of the same item with time in [ts+lo, ts+hi)
    c = np.searchsorted(key, (it_s << 32) | (ts_s + hi), side="left") - np.searchsorted(
        key, (it_s << 32) | (ts_s + lo), side="left"
    )
    if lo <= 0 < hi:
        c = c - 1  # exclude the row itself (same item, same ts)
    out = np.empty(len(c))
    out[o] = c
    return out


WIN = {
    "after_0_5m": (0, 300),
    "after_5_30m": (300, 1800),
    "after_30m_2h": (1800, 7200),
    "before_5m_0": (-300, 0),
    "before_30m_5m": (-1800, -300),
    "before_2h_30m": (-7200, -1800),
    "around_5m": (-300, 300),
}
C = {k: cnt(*w) for k, w in WIN.items()}
va = Split("val")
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
    o_ = np.lexsort((y, -s, fidr))
    return np.where(
        npos > 0, np.bincount(fidr, weights=y[o_] * disc, minlength=nf) / idcg, 1.0
    )


early_f = ts < np.median(ts)
early = early_f[fidr]


def key2(f, i):
    return (np.asarray(f, np.int64) << 32) | np.asarray(i, np.int64)


k_sp = key2(
    np.repeat(np.asarray(va.a["feed_id"]), va.n_cand), np.asarray(va.a["c_item"])
)
k_raw = key2(v["feed_id"], v["item_id"])
oo = np.argsort(k_raw)
idx = np.searchsorted(k_raw[oo], k_sp)
assert np.array_equal(k_raw[oo][idx], k_sp)
iv_ = oo[idx]
Cv = {k: c[:n_v][iv_] for k, c in C.items()}
base_ctr = y.mean()
out = {"lifts": {}}
print(
    "window: coverage(count>0) | CTR lift by count 0 / 1 / 2-3 / 4+ | lift of within-feed share top (share>0.2) ",
    flush=True,
)
for k, c in Cv.items():
    tot = np.bincount(fidr, weights=c, minlength=nf)[fidr]
    share = np.where(tot > 0, c / np.maximum(tot, 1), 0.0)
    b = np.where(c == 0, 0, np.where(c == 1, 1, np.where(c <= 3, 2, 3)))
    lifts = [
        round(float(y[b == j].mean() / base_ctr - 1), 3)
        if (b == j).sum() > 50
        else None
        for j in range(4)
    ]
    m = (share > 0.2) & (c > 0)
    l_share = round(float(y[m].mean() / base_ctr - 1), 3) if m.sum() > 50 else None
    out["lifts"][k] = {
        "coverage": round(float((c > 0).mean()), 4),
        "lift_by_count": lifts,
        "lift_share_gt_0.2": l_share,
        "n_share": int(m.sum()),
    }
    print(
        f"  {k:14s} cov {(c > 0).mean():.4f} | {lifts} | {l_share} (n {int(m.sum())})",
        flush=True,
    )
# honest correction: per window, buckets (count 0/1/2-3/4+) x lifts from the other half, k grid; on the z05 base
denom = np.maximum(va.n_cand - 1, 1)[fidr].astype(np.float64)


def rank_z(s, global_z=False):
    o_ = np.lexsort((pos_in, s, fidr))
    r = np.empty(len(s))
    r[o_] = np.arange(len(s)) - va.c_off[fidr[o_]]
    r = r / denom
    if global_z:
        return r, (s - s.mean()) / (s.std() + 1e-9)
    mu = np.bincount(fidr, weights=s, minlength=nf) / va.n_cand
    sd = (
        np.sqrt(
            np.maximum(
                np.bincount(fidr, weights=s * s, minlength=nf) / va.n_cand - mu * mu, 0
            )
        )
        + 1e-9
    )
    return r, (s - mu[fidr]) / sd[fidr]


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
R, Z, Zg = 0.0, 0.0, 0.0
for kk, w_ in W.items():
    for i in (0, 1):
        s = np.load(f"{RUNS}/ftval_{kk}_s{i}/val_scores.npy").astype(np.float64)
        r, z = rank_z(s)
        _, zg = rank_z(s, True)
        R = R + w_ * r
        Z = Z + w_ * z
        Zg = Zg + w_ * zg
R, Z, Zg = (
    R / (2 * sum(W.values())),
    Z / (2 * sum(W.values())),
    Zg / (2 * sum(W.values())),
)


def load_adj(V):
    av = np.load(f"research_fable/{V}_adj_val.npy").astype(np.float64)
    Xv = np.load(f"research_fable/{V}_X_val.npy")
    hv = np.isfinite(Xv[:, 5]) | (Xv[:, 21] > 0) | (Xv[:, 22] > 0)
    return np.where(hv, av - av[hv].mean(), 0.0)


a34 = 0.5 * (load_adj("leak3") + load_adj("leak4"))
bE = np.load("research_fable/f5_bucket_ext_val.npy")
ext = np.zeros(len(y))
G = {
    "<30m": [0, 1, 2],
    "30m-24h": [3, 4, 5, 6, 7, 8],
    "1-2d": [9, 10, 11],
    "2-4d": [12, 13, 14],
}
KG = {"<30m": 0.1, "30m-24h": 0.07, "1-2d": 0.1, "2-4d": 0.1}
for g, ks in G.items():
    for b_ in ks:
        m = bE == b_
        if m.sum() > 50:
            ext[m] = KG[g] * (y[m].mean() / base_ctr - 1)
base = R + 0.05 * Z + corr + ext + 0.05 * a34
n0 = ndcg(base)
out["ref"] = round(float(n0.mean()), 6)
print("ref z05", round(float(n0.mean()), 6), flush=True)
for k, c in Cv.items():
    b = np.where(c == 0, 0, np.where(c == 1, 1, np.where(c <= 3, 2, 3)))
    res = {}
    for kk in [0.02, 0.05, 0.1]:
        e = np.zeros(len(y))
        for fit, ev in [(early, ~early), (~early, early)]:
            bs = y[fit].mean()
            L = np.array(
                [
                    y[fit & (b == j)].mean() / bs - 1
                    if (fit & (b == j)).sum() > 50
                    else 0.0
                    for j in range(4)
                ]
            )
            L[0] = 0.0
            e[ev] = kk * L[b[ev]]
        n = ndcg(base + e)
        d = n - n0
        res[str(kk)] = {
            "d": round(float(d.mean()), 6),
            "se": round(float(d.std() / np.sqrt(nf)), 6),
            "early": round(float(d[early_f].mean()), 6),
            "late": round(float(d[~early_f].mean()), 6),
        }
    out[f"corr_{k}"] = res
    print(k, json.dumps(res), flush=True)
# global z vs per-feed z
for eps in [0.02, 0.05, 0.1]:
    for nm, zz in [("feed_z", Z), ("global_z", Zg)]:
        n = ndcg(R + eps * zz + corr + ext + 0.05 * a34)
        out[f"{nm}_eps{eps}"] = {
            "all": round(float(n.mean()), 6),
            "early": round(float(n[early_f].mean()), 6),
            "late": round(float(n[~early_f].mean()), 6),
        }
        print(nm, eps, json.dumps(out[f"{nm}_eps{eps}"]), flush=True)
json.dump(out, open("research_fable/shortwin.json", "w"), indent=1)
print("done", flush=True)
