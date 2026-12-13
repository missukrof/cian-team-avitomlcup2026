"""07.11: anatomy of the submitted files. For each sent file: within-feed percentile rank of test candidates (0 = top) and how the file
ranks groups of rows that the leak layers and the model treat differently: chain-leak rows (future history contains the candidate -
clicked; candidate re-shown later - not clicked), rows with the future-dynamics model adjustment (top / bottom quintile), f5 buckets with
positive / negative val lift, cold candidates (item not in the feed's history and not in other histories), short / long feeds.
Then correlations of these numbers with public and with the public - val gap. CPU, read-only. Writes research_claude/sub_anatomy.json."""

import json, os, sys

os.environ["OMP_NUM_THREADS"] = "8"
os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
import numpy as np
import pyarrow.parquet as pq
import blend as B
from blend import future_flags
from train_nn import Split

SUBS = [  # file, val, public
    ("submissions/ens3_c2_lag_s102c1_nn05_v11_05.parquet", 0.3852, 0.37945),
    ("submissions/t4_ftc4x2_s102c3_nn075_v11_025.parquet", 0.38866, 0.3837647269),
    ("submissions/l4_lagc2x2_c4x2_s102c3_nn075_v11_025_r.parquet", 0.38880, 0.38393),
    (
        "submissions/l4_lagc2x2_c4x2_s102c3_ao2_nn075_v11_025.parquet",
        0.389336,
        0.383892,
    ),
    ("submissions/h100_sslc2lo_rep_v11p10.parquet", 0.39012, 0.3858577700503141),
    ("submissions/h100_sslc2c3lo_rep_v11p10.parquet", 0.39051, 0.3861164808),
    ("submissions/h100_n3ac2_c3lo_v11p10.parquet", 0.39133, 0.3866200578),
    ("submissions/l4_m17c3x2_best_v11p10.parquet", 0.392632, 0.3880279662),
    ("submissions/l4_m17nmx2_best_v11p10.parquet", 0.39286, 0.3879753346),
    (
        "submissions/h100_m24c2x2_m28c3_best_v11p10_f5k07.parquet",
        0.393505,
        0.3890980465,
    ),
    (
        "research_fable/subs/sub_m24c2x2_m28c3_v11p10_f5ext_leak34avg04.parquet",
        0.394307,
        0.3905333185,
    ),
    ("research_claude/subs/z05_m30c3x1.parquet", 0.395133, 0.3909398509),
    ("research_claude/subs/rh_hm12_e60.parquet", 0.397069, 0.3940891055),
    (
        "research_fable/subs/sub_m33x1_hm12_v11s_f5ext_leak345avg25_z60.parquet",
        0.397188,
        0.3935551181,
    ),
    ("research_claude/subs/rh_hm12_e60_f5nonight.parquet", 0.397101, 0.3940010430),
]
te = Split("test")
n = int(te.c_off[-1])
nf = len(te)
fid = np.repeat(np.arange(nf), te.n_cand)
feed_id = np.repeat(np.asarray(te.a["feed_id"]).astype(np.int64), te.n_cand)
item = np.asarray(te.a["c_item"]).astype(np.int64)
key = (feed_id << 32) | item
ko = np.argsort(key)


def pct(s):  # within-feed percentile rank, 0 = top
    o = np.lexsort((-s, fid))
    r = np.empty(n, np.float64)
    r[o] = np.arange(n) - te.c_off[fid[o]]
    return r / np.maximum(te.n_cand[fid] - 1, 1)


def load(path):
    t = pq.read_table(path)
    k = (t["feed_id"].to_numpy().astype(np.int64) << 32) | t[
        "item_id"
    ].to_numpy().astype(np.int64)
    oo = np.argsort(k)
    assert len(k) == n and np.array_equal(k[oo], key[ko])
    s = np.empty(n)
    s[ko] = t["score"].to_numpy().astype(np.float64)[oo]
    return s


fh, fc, _ = future_flags(te)
fh, fc = np.asarray(fh) > 0, np.asarray(fc) > 0
adj = np.mean(
    [
        np.load(f"research_fable/{v}_adj_test.npy").astype(np.float64)
        for v in ("leak3", "leak4", "leak5")
    ],
    0,
)
hf = np.load("research_fable/leak4_hasfut_test.npy").astype(bool)
q = np.quantile(adj[hf], [0.2, 0.8])
adj_hi, adj_lo = hf & (adj >= q[1]), hf & (adj <= q[0])
va = Split("val")
yv = np.asarray(va.a["c_y"]).astype(np.float64)
bv, bt = (
    np.load("research_fable/f5_bucket_ext_val.npy"),
    np.load("research_fable/f5_bucket_ext_test.npy"),
)
lift = np.array(
    [
        yv[bv == k].mean() / yv.mean() - 1 if (bv == k).sum() > 50 else 0
        for k in range(18)
    ]
    + [0.0]
)
f5p, f5n = (bt >= 0) & (lift[bt] > 0.1), (bt >= 0) & (lift[bt] < -0.1)
hk = (
    np.repeat(np.asarray(te.a["feed_id"]).astype(np.int64), te.n_hist) << 32
) | np.asarray(te.a["h_item"]).astype(np.int64)
in_own = np.isin(key, hk)
in_any = np.isin(item, np.asarray(te.a["h_item"]).astype(np.int64))
cold = ~in_own & ~in_any
L = te.n_cand[fid]
short, long_ = L <= 30, L >= 100
groups = {
    "fh": fh,
    "fc": fc,
    "adj_hi": adj_hi,
    "adj_lo": adj_lo,
    "f5_pos": f5p,
    "f5_neg": f5n,
    "cold": cold,
    "own_hist": in_own,
}
shares = {g: round(float(m.mean()), 4) for g, m in groups.items()}
print("group shares", shares, flush=True)
best = pct(load("research_claude/subs/rh_hm12_e60.parquet"))
rows = []
for path, v, p in SUBS:
    r = pct(load(path))
    d = {
        "file": os.path.basename(path).replace(".parquet", ""),
        "val": v,
        "public": p,
        "gap": round(p - v, 5),
    }
    for g, m in groups.items():
        d["r_" + g] = round(float(r[m].mean()), 4)
    d["r_all_short"] = round(float(r[short].mean()), 4)
    d["corr_best"] = round(float(np.corrcoef(r, best)[0, 1]), 4)
    d["moved_vs_best"] = round(float(np.abs(r - best).mean()), 4)
    rows.append(d)
    print(json.dumps(d, ensure_ascii=False), flush=True)
keys = [k for k in rows[0] if k.startswith("r_") or k in ("corr_best", "moved_vs_best")]
P = np.array([d["public"] for d in rows])
V = np.array([d["val"] for d in rows])
G = P - V
cor = {
    k: {
        "public": round(float(np.corrcoef([d[k] for d in rows], P)[0, 1]), 3),
        "gap": round(float(np.corrcoef([d[k] for d in rows], G)[0, 1]), 3),
    }
    for k in keys
}
cor["val"] = {"public": round(float(np.corrcoef(V, P)[0, 1]), 3)}
a, b = np.polyfit(V, P, 1)
cor["fit_public_on_val"] = {
    "slope": round(float(a), 3),
    "intercept": round(float(b), 4),
    "resid": [round(float(x), 5) for x in P - (a * V + b)],
}
print("correlations", json.dumps(cor), flush=True)
json.dump(
    {"shares": shares, "rows": rows, "corr": cor},
    open("research_claude/sub_anatomy.json", "w"),
    indent=1,
)
print("DONE", flush=True)
