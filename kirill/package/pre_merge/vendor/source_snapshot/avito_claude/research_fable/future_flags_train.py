"""07.11: validate the later-feed correction of blend.py (candidate in the history of a later feed of the same user -> +10; candidate shown again as a
candidate in a later feed -> -0.5) on train, where users have many feeds (val: 1.05 feeds per user, 37 positives with the flag; public: 3.5 feeds per user).
Window: feeds of the last 3 days of train. Measures CTR of candidates by flag, by event type and gap of the first later history event, and for repeats
by whether the later occurrence was clicked. research_fable/future_flags_train.{log,json}. Read-only; memory ~10 GB."""

import json, os, sys, time, numpy as np

os.environ["OMP_NUM_THREADS"] = "4"
os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
from train_nn import Split

t0 = time.time()
OUT = {}


def log(*a):
    print(*a, f"[{time.time() - t0:.0f}s]", flush=True)


tr = Split("train")
ts = np.asarray(tr.a["timestamp"]).astype(np.int64)
users = np.asarray(tr.a["user_id"]).astype(np.int64)
log(
    "train feeds",
    len(tr),
    "ts min/max",
    int(ts.min()),
    int(ts.max()),
    "span days",
    round((ts.max() - ts.min()) / 86400, 2),
)
T1 = ts.max() + 1
T0 = T1 - 3 * 86400
sel = (ts >= T0) & (ts < T1)
fidx = np.flatnonzero(sel)
log(
    "window feeds",
    len(fidx),
    "users",
    len(np.unique(users[fidx])),
    "feeds per user",
    round(len(fidx) / len(np.unique(users[fidx])), 3),
)
nc = tr.n_cand[fidx]
nh = tr.n_hist[fidx]
c_off = tr.c_off
h_off = tr.h_off
# candidate rows of window feeds
c_rows = np.concatenate([np.arange(c_off[i], c_off[i + 1]) for i in fidx])
h_rows = np.concatenate([np.arange(h_off[i], h_off[i + 1]) for i in fidx])
c_item = np.asarray(tr.a["c_item"])[c_rows].astype(np.int64)
c_y = np.asarray(tr.a["c_y"])[c_rows].astype(np.float64)
c_user = np.repeat(users[fidx], nc)
c_ts = np.repeat(ts[fidx], nc)
c_key = (c_user << 32) | c_item
h_item = np.asarray(tr.a["h_item"])[h_rows].astype(np.int64)
h_et = np.asarray(tr.a["h_et"])[h_rows].astype(np.int64)
h_user = np.repeat(users[fidx], nh)
h_ts = np.repeat(ts[fidx], nh)
h_key = (h_user << 32) | h_item
log(
    "cand rows",
    len(c_rows),
    "hist rows",
    len(h_rows),
    "base CTR",
    round(float(c_y.mean()), 5),
)
# own-history check
o = np.argsort(h_key, kind="stable")
hk = h_key[o]
hts = h_ts[o]
het = h_et[o]
# per hist row also the feed index to exclude the same feed: compare feed ts (same feed => same ts; strictly later => ts_h > ts_c)
uk, first = np.unique(hk, return_index=True)
last = np.r_[first[1:], len(hk)]
pos = np.searchsorted(uk, c_key)
found = (pos < len(uk)) & (uk[np.minimum(pos, len(uk) - 1)] == c_key)
# max feed ts among hist rows with that key (hist rows sorted by key only; take group max)
max_ts = np.maximum.reduceat(hts, first)
min_ts = np.minimum.reduceat(hts, first)
in_own = found & (
    min_ts[np.minimum(pos, len(uk) - 1)] <= c_ts
)  # history row of the same or an earlier feed holds this item
in_later = found & (max_ts[np.minimum(pos, len(uk) - 1)] > c_ts)
OUT["own_or_earlier_hist_share"] = round(float(in_own.mean()), 5)
OUT["in_later_hist_share"] = round(float(in_later.mean()), 5)
log(
    "candidate in own/earlier history share",
    OUT["own_or_earlier_hist_share"],
    "in later history share",
    OUT["in_later_hist_share"],
)
OUT["ctr"] = {
    "base": round(float(c_y.mean()), 5),
    "in_later_hist": round(float(c_y[in_later].mean()), 4),
    "not_in_later_hist": round(float(c_y[~in_later].mean()), 5),
    "n_in_later": int(in_later.sum()),
}
log("CTR:", OUT["ctr"])
# first later history event: its event type and gap. Sort hist by (key, ts): composite via dense key index
dense = np.searchsorted(uk, hk)
comp = dense * (1 << 31) + (hts - T0 + 1)
o2 = np.argsort(comp, kind="stable")
comp_s = comp[o2]
et_s = het[o2]
ts_s = hts[o2]
cq = np.where(found, pos, 0) * (1 << 31) + (c_ts - T0 + 1)
j = np.searchsorted(comp_s, cq, side="right")
jj = np.minimum(j, len(comp_s) - 1)
ok = in_later & ((comp_s[jj] >> 31) == np.where(found, pos, -1))
first_et = np.where(ok, et_s[jj], -1)
gap_h = np.where(ok, (ts_s[jj] - c_ts) / 3600.0, np.nan)
by_et = {}
for e in np.unique(first_et[ok]):
    m = first_et == e
    by_et[str(int(e))] = {"n": int(m.sum()), "ctr": round(float(c_y[m].mean()), 4)}
OUT["ctr_by_first_later_event_type"] = by_et
log("CTR by event type of the first later history event:", json.dumps(by_et))
by_gap = {}
for lo, hi, nm in [
    (0, 1, "<1h"),
    (1, 6, "1-6h"),
    (6, 24, "6-24h"),
    (24, 72, "1-3d"),
    (72, 1e9, ">3d"),
]:
    m = ok & (gap_h >= lo) & (gap_h < hi)
    by_gap[nm] = {"n": int(m.sum()), "ctr": round(float(c_y[m].mean()), 4)}
OUT["ctr_by_gap_to_first_later_event"] = by_gap
log("CTR by gap to first later history event:", json.dumps(by_gap))
# repeats as candidate in a later feed of the same user
oc = np.argsort(c_key, kind="stable")
ck = c_key[oc]
cts = c_ts[oc]
cy = c_y[oc]
ukc, firstc = np.unique(ck, return_index=True)
maxc = np.maximum.reduceat(cts, firstc)
minc = np.minimum.reduceat(cts, firstc)
cnt = np.diff(np.r_[firstc, len(ck)])
posc = np.searchsorted(ukc, c_key)
rep_later = maxc[posc] > c_ts
rep_earlier = minc[posc] < c_ts
times = cnt[posc]
OUT["repeat"] = {
    "share_rep_later": round(float(rep_later.mean()), 5),
    "share_rep_earlier": round(float(rep_earlier.mean()), 5),
    "ctr_rep_later": round(float(c_y[rep_later].mean()), 4),
    "ctr_rep_later_not_in_hist": round(float(c_y[rep_later & ~in_later].mean()), 4),
    "ctr_rep_later_in_hist": round(float(c_y[rep_later & in_later].mean()), 4)
    if (rep_later & in_later).sum()
    else None,
    "ctr_rep_earlier": round(float(c_y[rep_earlier].mean()), 4),
    "ctr_no_repeat": round(float(c_y[~rep_later & ~rep_earlier].mean()), 5),
    "n_rep_later": int(rep_later.sum()),
}
log("repeats:", json.dumps(OUT["repeat"]))
# the later occurrence: was it clicked? (per key, y of the latest occurrence)
ylast = np.zeros(len(ukc))
np.maximum.at(
    ylast,
    np.searchsorted(ukc, ck),
    np.where(cts == maxc[np.searchsorted(ukc, ck)], cy, 0),
)
yl = ylast[posc]
OUT["repeat_by_later_click"] = {
    "ctr_first_given_later_clicked": round(float(c_y[rep_later & (yl > 0)].mean()), 4),
    "n": int((rep_later & (yl > 0)).sum()),
    "ctr_first_given_later_not_clicked": round(
        float(c_y[rep_later & (yl == 0)].mean()), 4
    ),
}
log("repeat by later click:", OUT["repeat_by_later_click"])
# what the current rule does to a repeated candidate relative to its feed: -0.5 in rank units; CTR ratio tells the right sign
json.dump(OUT, open("research_fable/future_flags_train.json", "w"), indent=1)
log("done")
