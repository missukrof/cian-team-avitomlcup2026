"""08.11 noleak: how much future sits in c_stats.npy for val and test rows (the base lines use c_stats.npy for val/test rows; stats.py).
Columns 0-2: feeds where the item is a candidate in train / val / test - counted over ALL feeds of the split, so a val row sees later val feeds and all
test feeds, a test row sees later test feeds. Columns 6-16: distinct other users with the item in history, over histories of ALL splits - a later feed's
history may hold events after the row's time. Here: as-of recount (feeds with ts <= own ts) vs stored, share of rows affected, mean share of the count that
is future; for 6-16 the val+test part of the count split by first-appearance time (train histories are all past for val/test rows).
research_claude/noleak/audit_stats.{log,json}. Read-only on packed/."""

import json, os, sys, time, numpy as np

os.environ["OMP_NUM_THREADS"] = "4"
os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
from train_nn import Split

t0 = time.time()
OUT = {}


def log(*a):
    print(*a, f"[{time.time() - t0:.0f}s]", flush=True)


S = {s: Split(s, stats=True) for s in ("val", "test")}


def rows_of(sp):
    return np.repeat(np.arange(len(sp)), sp.n_cand)


def asof_cand_count(sp_rows, sp_feeds):
    """for each candidate row of sp_rows: number of feeds in sp_feeds with the same item and feed ts <= row ts (stored stat counts all feeds)"""
    it_r = np.asarray(sp_rows.a["c_item"]).astype(np.int64)
    ts_r = np.repeat(
        np.asarray(sp_rows.a["timestamp"]).astype(np.int64), sp_rows.n_cand
    )
    it_f = np.asarray(sp_feeds.a["c_item"]).astype(np.int64)
    ts_f = np.repeat(
        np.asarray(sp_feeds.a["timestamp"]).astype(np.int64), sp_feeds.n_cand
    )
    T0 = min(ts_r.min(), ts_f.min()) - 1
    key_f = np.sort((it_f << 32) | (ts_f - T0))
    base = np.searchsorted(key_f, it_r << 32)
    upto = np.searchsorted(key_f, (it_r << 32) | (ts_r - T0), side="right")
    tot = np.searchsorted(key_f, (it_r + 1) << 32) - base
    return (upto - base).astype(np.float64), tot.astype(np.float64)


for s in ("val", "test"):
    sp = S[s]
    st = np.asarray(sp.st)
    n = len(st)
    res = {"rows": int(n)}
    for j, src in ((1, "val"), (2, "test")):
        asof, tot = asof_cand_count(sp, S[src])
        stored = st[:, j].astype(np.float64)
        res[f"col{j} ({src} candidate feeds)"] = {
            "stored_eq_recount": round(float(np.mean(np.abs(stored - tot) < 0.5)), 4),
            "rows_with_future_part": round(float(np.mean(tot - asof > 0)), 4),
            "mean_future_share_of_count (rows with count>0)": round(
                float(np.mean(((tot - asof) / np.maximum(tot, 1))[tot > 0])), 4
            ),
            "rows_count>0": round(float(np.mean(tot > 0)), 4),
            "rows_asof>0": round(float(np.mean(asof > 0)), 4),
            "mean_log1p_stored": round(float(np.log1p(stored).mean()), 4),
            "mean_log1p_asof": round(float(np.log1p(asof).mean()), 4),
        }
        log(s, f"col{j} ({src})", json.dumps(res[f"col{j} ({src} candidate feeds)"]))
    OUT[s] = res
# columns 6-16: pairs (user, item, etype) in val+test histories with first-appearance feed ts; train histories are all past for val/test rows
keys, tss = [], []
for s in ("val", "test"):
    sp = S[s]
    nh = sp.n_hist
    hu = np.repeat(np.asarray(sp.a["user_id"]).astype(np.int64), nh)
    ht = np.repeat(np.asarray(sp.a["timestamp"]).astype(np.int64), nh)
    hi = np.asarray(sp.a["h_item"]).astype(np.int64)
    he = np.asarray(sp.a["h_et"]).astype(np.int64)
    m = (hu > 0) & (hi > 0)
    keys.append((hu[m] << 36) | (hi[m] << 4) | he[m])
    tss.append(ht[m])
keys = np.concatenate(keys)
tss = np.concatenate(tss)
o = np.argsort(keys, kind="stable")
keys = keys[o]
tss = tss[o]
first = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
ukeys = keys[first]
kts = np.minimum.reduceat(
    tss, first
)  # first appearance time of (user,item,et) in val+test histories
ui_key = ukeys >> 4
ui_first = np.flatnonzero(np.r_[True, ui_key[1:] != ui_key[:-1]])
ui_u = ui_key[ui_first]
ui_ts = np.minimum.reduceat(kts, ui_first)  # (user,item) first time
item_of_ui = ui_u & ((1 << 32) - 1)
log("val+test history pairs (user,item,et)", len(ukeys), "(user,item)", len(ui_u))
oi = np.argsort(item_of_ui, kind="stable")
it_s = item_of_ui[oi]
ts_s = ui_ts[oi]
for s in ("val", "test"):
    sp = S[s]
    st = np.asarray(sp.st)
    ci = np.asarray(sp.a["c_item"]).astype(np.int64)
    cu = np.repeat(np.asarray(sp.a["user_id"]).astype(np.int64), sp.n_cand)
    cts = np.repeat(np.asarray(sp.a["timestamp"]).astype(np.int64), sp.n_cand)
    a = np.searchsorted(it_s, ci)
    b = np.searchsorted(it_s, ci, side="right")
    tot_vt = (b - a).astype(
        np.float64
    )  # (user,item) pairs in val+test histories, any user incl. own
    # pairs with first appearance <= row ts: count via per-item sorted ts
    # build per-item sorted times: sort by (item, ts)
    o2 = np.lexsort((ts_s, it_s))
    it2 = it_s[o2]
    ts2 = ts_s[o2]
    T0 = min(ts2.min(), cts.min()) - 1
    k2 = (it2 << 32) | (ts2 - T0)
    a2 = np.searchsorted(k2, ci << 32)
    u2 = np.searchsorted(k2, (ci << 32) | (cts - T0), side="right")
    asof_vt = (u2 - a2).astype(np.float64)
    own = np.isin((cu << 32) | ci, ui_u) & (cu > 0)
    tot_vt -= own
    asof_vt -= (
        own  # own user excluded as in stats.py (own pair is at own time or earlier)
    )
    stored16 = st[:, 16].astype(np.float64)
    fut = tot_vt - asof_vt
    r = {
        "rows_col16>0": round(float(np.mean(stored16 > 0)), 4),
        "rows_with_valtest_part": round(float(np.mean(tot_vt > 0)), 4),
        "rows_with_future_part": round(float(np.mean(fut > 0)), 4),
        "mean_valtest_share_of_col16 (col16>0)": round(
            float(
                np.mean(
                    (np.minimum(tot_vt, stored16) / np.maximum(stored16, 1))[
                        stored16 > 0
                    ]
                )
            ),
            4,
        ),
        "mean_future_share_of_col16 (col16>0)": round(
            float(
                np.mean(
                    (np.minimum(fut, stored16) / np.maximum(stored16, 1))[stored16 > 0]
                )
            ),
            4,
        ),
        "rows_where_col16_is_only_future": round(
            float(np.mean((stored16 > 0) & (fut >= stored16 - 0.5))), 4
        ),
        "mean_log1p_col16": round(float(np.log1p(stored16).mean()), 4),
        "mean_log1p_col16_minus_future": round(
            float(np.log1p(np.maximum(stored16 - fut, 0)).mean()), 4
        ),
    }
    OUT[s]["col16 (other users with item in history, any type)"] = r
    log(s, "col16", json.dumps(r))
    # cold candidates: is their only history signal future?
    cold = np.load("runs/_cold_val.npy").astype(bool) if s == "val" else None
    if cold is not None:
        OUT[s]["col16_cold_rows"] = {
            "cold_rows": round(float(cold.mean()), 4),
            "cold_rows_col16>0": round(float(np.mean(stored16[cold] > 0)), 4),
            "cold_rows_col16_only_future": round(
                float(np.mean(((stored16 > 0) & (fut >= stored16 - 0.5))[cold])), 4
            ),
        }
        log(s, "col16 cold rows", json.dumps(OUT[s]["col16_cold_rows"]))
os.makedirs("research_claude/noleak", exist_ok=True)
json.dump(OUT, open("research_claude/noleak/audit_stats.json", "w"), indent=1)
log("done")
