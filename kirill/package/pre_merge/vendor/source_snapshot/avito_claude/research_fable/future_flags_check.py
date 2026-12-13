"""07.11: composition of the later-feed flags in val and test (public / private): for each flagged candidate (in the history of a later feed of the same user)
the event type of the first later history event with that item and whether the item is also a candidate again later (fc). Train (future_flags_train.py) says
precision depends strongly on both: event types 2/5/6/8/9 0.77-0.92, type 1 0.44, type 7 0.11, type 10 0.043, and flagged rows that are also later candidates 0.037.
Val NDCG under refined rules. research_fable/future_flags_check.{log,json}. Read-only."""

import json, os, sys, time, numpy as np

os.environ["OMP_NUM_THREADS"] = "4"
os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
from blend import RUNS, future_flags
from train_nn import Split

t0 = time.time()
OUT = {}


def log(*a):
    print(*a, f"[{time.time() - t0:.0f}s]", flush=True)


def flagged_detail(sp, name, pub=None):
    users = np.asarray(sp.a["user_id"])
    ts = np.asarray(sp.a["timestamp"]).astype(np.int64)
    c_item = np.asarray(sp.a["c_item"])
    h_item = np.asarray(sp.a["h_item"])
    h_et = np.asarray(sp.a["h_et"])
    nf = len(sp)
    fidr = np.repeat(np.arange(nf), sp.n_cand)
    y = np.asarray(sp.a["c_y"]).astype(np.float64) if sp.has_y else None
    fh, fc, nfe = future_flags(sp)
    rows = np.flatnonzero(fh)
    det = []
    order = np.argsort(users, kind="stable")
    u_sorted = users[order]
    starts = np.flatnonzero(np.r_[True, u_sorted[1:] != u_sorted[:-1]])
    ends = np.r_[starts[1:], len(order)]
    ufeeds = {u_sorted[a]: order[a:b] for a, b in zip(starts, ends) if b - a >= 2}
    for r in rows:
        f = fidr[r]
        u = users[f]
        item = c_item[r]
        later = sorted([g for g in ufeeds[u] if ts[g] > ts[f]], key=lambda g: ts[g])
        ets = []
        for g in later:
            hs = h_item[sp.h_off[g] : sp.h_off[g + 1]]
            m = np.flatnonzero(hs == item)
            if len(m):
                ets = h_et[sp.h_off[g] : sp.h_off[g + 1]][m].tolist()
                break
        det.append(
            {
                "row": int(r),
                "feed": int(f),
                "et_first": int(ets[0]) if ets else -1,
                "ets": sorted(set(int(e) for e in ets)),
                "fc": bool(fc[r]),
                "y": float(y[r]) if y is not None else None,
                "public": bool(pub[f]) if pub is not None else None,
                "gap_h": round(float((ts[later[0]] - ts[f]) / 3600), 1)
                if later
                else None,
            }
        )
    return det, fh, fc


va = Split("val")
det, fh_v, fc_v = flagged_detail(va, "val")
tab = {}
for d in det:
    k = f"et{d['et_first']}|fc{int(d['fc'])}"
    tab.setdefault(k, {"n": 0, "pos": 0})
    tab[k]["n"] += 1
    tab[k]["pos"] += int(d["y"] > 0)
OUT["val_flagged"] = tab
log("val flagged rows by (first later event type, repeated later):", json.dumps(tab))
log("val flagged detail:", json.dumps(det[:60]))
te = Split("test")
tst = np.asarray(te.a["timestamp"]).astype(np.int64)
order = np.argsort(tst, kind="stable")
pub = np.zeros(len(te), bool)
pub[order[: int(round(0.3 * len(te)))]] = True
dett, fh_t, fc_t = flagged_detail(te, "test", pub)
tabt = {}
for d in dett:
    k = f"{'public' if d['public'] else 'private'}|et{d['et_first']}|fc{int(d['fc'])}"
    tabt[k] = tabt.get(k, 0) + 1
OUT["test_flagged"] = tabt
log(
    "test flagged rows by (split, first later event type, repeated later):",
    json.dumps(tabt),
)
OUT["test_counts"] = {
    "fh_rows": int(fh_t.sum()),
    "fc_rows": int(fc_t.sum()),
    "fh_feeds_public": int(len(set(d["feed"] for d in dett if d["public"]))),
    "fh_feeds_private": int(len(set(d["feed"] for d in dett if not d["public"]))),
}
log("test counts:", OUT["test_counts"])
# val NDCG of the best recipe under rule variants
y = np.asarray(va.a["c_y"]).astype(np.float64)
ts = np.asarray(va.a["timestamp"]).astype(np.int64)
nf = len(va)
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


denom = np.maximum(va.n_cand - 1, 1)[fidr].astype(np.float64)


def rank_z(s):
    o = np.lexsort((pos_in, s, fidr))
    r = np.empty(len(s))
    r[o] = np.arange(len(s)) - va.c_off[fidr[o]]
    r = r / denom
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


L = [
    (f"ftval_{k}_s{i}", w)
    for k, w in {
        "lagc2": 1,
        "t4c4": 1,
        "n3ac2_lo": 1,
        "sslc3_lo": 1,
        "s103c4_lo": 1,
        "m17c3_lo": 2,
        "m24c2_lo": 2,
        "m28c3_lo": 1,
    }.items()
    for i in (0, 1)
]
L += [(f"hm_fut2full_m30c3_s{i}", 1) for i in range(6)] + [
    (f"hm_fut2full_m33c3_s{i}", 1) for i in range(6)
]
R, Z, WS = 0.0, 0.0, 0.0
for n, w in L:
    r, z = rank_z(np.load(f"{RUNS}/{n}/val_scores.npy").astype(np.float64))
    R = R + w * r
    Z = Z + w * z
    WS += w
R, Z = R / WS, Z / WS


def load_adj(V):
    av = np.load(f"research_fable/{V}_adj_val.npy").astype(np.float64)
    Xv = np.load(f"research_fable/{V}_X_val.npy")
    hv = np.isfinite(Xv[:, 5]) | (Xv[:, 21] > 0) | (Xv[:, 22] > 0)
    return np.where(hv, av - av[hv].mean(), 0.0)


A = (load_adj("leak3") + load_adj("leak4") + load_adj("leak5")) / 3
bE = np.load("research_fable/f5_bucket_ext_val.npy")
base_ctr = y.mean()
lift = np.zeros(19)
GB = {
    "<30m": [0, 1, 2],
    "30m-24h": [3, 4, 5, 6, 7, 8],
    "1-2d": [9, 10, 11],
    "2-4d": [12, 13, 14],
}
KG = {"<30m": 0.1, "30m-24h": 0.07, "1-2d": 0.1, "2-4d": 0.1}
for g, ks in GB.items():
    for b in ks:
        m = bE == b
        if m.sum() > 50:
            lift[b] = KG[g] * (y[m].mean() / base_ctr - 1)
ext = lift[bE]
base = R + 0.6 * Z + ext + 0.3 * A
et_first = np.full(len(y), -1)
for d in det:
    et_first[d["row"]] = d["et_first"]
HIGH = {1, 2, 3, 4, 5, 6, 8, 9}
rules = {
    "as is: +10 fh, -0.5 fc": 10.0 * fh_v - 0.5 * fc_v,
    "no rule": np.zeros(len(y)),
    "+10 only fh & not fc": 10.0 * (fh_v & ~fc_v) - 0.5 * fc_v,
    "+10 only high types (not 7, 10)": 10.0 * (fh_v & np.isin(et_first, list(HIGH)))
    - 0.5 * fc_v,
    "+10 high types & not fc; type 10 +0.3": 10.0
    * (fh_v & ~fc_v & np.isin(et_first, list(HIGH)))
    + 0.3 * (fh_v & (et_first == 10))
    - 0.5 * fc_v,
}
for nm, c in rules.items():
    n = ndcg(base + c)
    OUT[f"val|{nm}"] = round(float(n.mean()), 6)
    log(f"val {nm:40s} {n.mean():.6f}")
json.dump(OUT, open("research_fable/future_flags_check.json", "w"), indent=1)
log("done")
