"""07.11: where the best blend (rh_hm12_e60 recipe, val scores saved by sub_leak_r4.py) loses on val.
(1) NDCG and loss share by feed segments (candidates, history length, anonymous, hour, leak coverage).
(2) Positives: mean within-feed percentile by candidate type (cold / in own history / in other histories; category in own history).
(3) Mis-ordered pairs (positive below a negative) by (positive type, negative type).
(4) Additive shift per candidate type on top of the blend, weight chosen on one time half and applied to the other.
CPU, read-only. Writes research_claude/deep_val.json."""

import json, os, sys

os.environ["OMP_NUM_THREADS"] = "8"
os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
import numpy as np
import blend as B
from blend import future_flags
from train_nn import Split

va = Split("val")
n = int(va.c_off[-1])
nf = len(va)
s_rank = np.load("research_claude/adj/rh_hm12_e60_rank_val.npy").astype(np.float64)
s_z = np.load("research_claude/adj/rh_hm12_e60_z_val.npy").astype(np.float64)
corr = np.load("research_claude/adj/rh_hm12_e60_corr_val.npy").astype(np.float64)
s = s_z + corr
y = np.asarray(va.a["c_y"]).astype(np.float64)
fid = np.repeat(np.arange(nf), va.n_cand)
ts = np.asarray(va.a["timestamp"]).astype(np.int64)
early = ts < np.median(ts)


def nd(sc):
    _, v = B.evaluate(va, sc)
    return np.asarray(v, np.float64)


base = nd(s)
out = {"base": round(float(base.mean()), 6)}
print("base", out["base"], flush=True)
# (1) feed segments
L = va.n_cand
H = va.n_hist
anon = np.asarray(va.a["user_id"]) == 0
hour = ((ts % 86400) // 3600 + 3) % 24
npos = np.bincount(fid, weights=y, minlength=nf)
fh, fc, _ = future_flags(va)
fhf = np.bincount(fid, weights=(np.asarray(fh) > 0).astype(float), minlength=nf) > 0


def seg(name, lab):
    r = {}
    for k in np.unique(lab):
        m = lab == k
        r[str(k)] = {
            "feeds": int(m.sum()),
            "share": round(float(m.mean()), 4),
            "ndcg": round(float(base[m].mean()), 4),
            "loss_share": round(float((1 - base[m]).sum() / (1 - base).sum()), 4),
            "npos": round(float(npos[m].mean()), 2),
        }
    out[name] = r
    print(name, json.dumps(r), flush=True)


seg("by_cands", np.digitize(L, [11, 31, 61, 101, 201]))
seg("by_hist", np.digitize(H, [16, 64, 128, 256]))
seg("by_anon", anon.astype(int))
seg("by_hour", np.digitize(hour, [6, 12, 18]))
seg("by_npos", np.minimum(npos, 3).astype(int))
seg("by_future_hist", fhf.astype(int))
# (2) candidate types
key = (
    np.repeat(np.asarray(va.a["feed_id"]).astype(np.int64), va.n_cand) << 32
) | np.asarray(va.a["c_item"]).astype(np.int64)
hfeed = np.repeat(np.asarray(va.a["feed_id"]).astype(np.int64), va.n_hist)
hitem = np.asarray(va.a["h_item"]).astype(np.int64)
own = np.isin(key, (hfeed << 32) | hitem)
item = np.asarray(va.a["c_item"]).astype(np.int64)
te = Split("test")
other = (
    np.isin(item, np.concatenate([hitem, np.asarray(te.a["h_item"]).astype(np.int64)]))
    & ~own
)
cold = ~own & ~other
ckey = (
    np.repeat(np.asarray(va.a["feed_id"]).astype(np.int64), va.n_cand) << 8
) | np.asarray(va.a["c_cat"]).astype(np.int64)
cat_in = np.isin(ckey, (hfeed << 8) | np.asarray(va.a["h_cat"]).astype(np.int64))
types = {"own": own, "other": other, "cold": cold}
o = np.lexsort((-s, fid))
pos = np.empty(n)
pos[o] = np.arange(n) - va.c_off[fid[o]]
pct = pos / np.maximum(L[fid] - 1, 1)
P = y > 0
out["types"] = {}
for nm, m in list(types.items()) + [
    ("cat_in_hist", cat_in),
    ("cat_not_in_hist", ~cat_in),
]:
    out["types"][nm] = {
        "share_rows": round(float(m.mean()), 4),
        "ctr": round(float(y[m].mean()), 5),
        "share_of_positives": round(float((m & P).sum() / P.sum()), 4),
        "pos_pct": round(float(pct[m & P].mean()), 4),
        "neg_pct": round(float(pct[m & ~P].mean()), 4),
    }
print("types", json.dumps(out["types"]), flush=True)
# (3) mis-ordered pairs: for each positive, share of negatives of each type ranked above it
tlab = np.where(own, 0, np.where(other, 1, 2))
tn = ["own", "other", "cold"]
pairs = {}
for g in range(3):
    negg = (~P) & (tlab == g)
    c = np.zeros(n)
    c[o] = np.cumsum(negg[o])
    start = np.r_[0, c[o]][
        va.c_off[:-1]
    ]  # cumulative count before each feed in sorted order
    cs = np.zeros(n)
    cs[o] = c[o] - np.repeat(
        start, va.n_cand
    )  # within-feed count of type-g negatives at or above the row
    tot = np.bincount(fid, weights=negg.astype(float), minlength=nf)[fid]
    for pg in range(3):
        m = P & (tlab == pg) & (tot > 0)
        pairs[f"pos_{tn[pg]}__neg_{tn[g]}"] = {
            "pairs": int(tot[m].sum()),
            "misordered": round(float(cs[m].sum() / tot[m].sum()), 4),
        }
out["pairs"] = pairs
print("pairs", json.dumps(pairs), flush=True)
# (5) gain by stage (models rank -> +z -> +leak corrections) per segment, feeds with cold positive / with positives only in history etc.
st = {"rank": nd(s_rank), "z": nd(s_z), "full": base}
fcold = np.bincount(fid, weights=(cold & P).astype(float), minlength=nf) > 0
fown = np.bincount(fid, weights=(own & P).astype(float), minlength=nf) > 0
coldshare = np.bincount(fid, weights=cold.astype(float), minlength=nf) / L
out["stages"] = {}
for nm, lab in [
    ("pos_cold", fcold.astype(int)),
    ("pos_own", fown.astype(int)),
    ("cold_share_feed", np.digitize(coldshare, [0.2, 0.4, 0.6])),
    ("future_hist", fhf.astype(int)),
    ("anon", anon.astype(int)),
    ("half_late", (~early).astype(int)),
]:
    r = {}
    for k in np.unique(lab):
        m = lab == k
        r[str(k)] = {
            "share": round(float(m.mean()), 4),
            "rank": round(float(st["rank"][m].mean()), 5),
            "z_gain": round(float((st["z"] - st["rank"])[m].mean()), 5),
            "leak_gain": round(float((st["full"] - st["z"])[m].mean()), 5),
        }
    out["stages"][nm] = r
    print("stage", nm, json.dumps(r), flush=True)
# (4) shifts
sd = s.std()
out["shifts"] = {}
for nm, m in [("cold", cold), ("own", own), ("other", other), ("cat_in_hist", cat_in)]:
    tab = {}
    for w in [-0.3, -0.15, -0.05, 0.0, 0.05, 0.15, 0.3]:
        v = nd(s + w * sd * m)
        tab[w] = (float(v[early].mean()), float(v[~early].mean()), float(v.mean()))
    we = max(tab, key=lambda w: tab[w][0])
    wl = max(tab, key=lambda w: tab[w][1])
    out["shifts"][nm] = {
        "grid": {str(w): [round(x, 6) for x in tab[w]] for w in tab},
        "w_early": we,
        "gain_on_late": round(tab[we][1] - tab[0.0][1], 6),
        "w_late": wl,
        "gain_on_early": round(tab[wl][0] - tab[0.0][0], 6),
    }
    print("shift", nm, json.dumps(out["shifts"][nm]), flush=True)
json.dump(out, open("research_claude/deep_val.json", "w"), indent=1)
print("DONE", flush=True)
