"""Probe: a candidate that the same user has already been shown in an earlier feed (train) without contacting it - "impression without
interaction". Candidates never repeat the user's own history (journal 05.11), so such earlier impressions are not visible to the
model. Measures: (1) in train, label rate of a candidate by (shown to this user before, contacted by this user before, contacted by this
user later); (2) in val (users present in train, 30%), label rate of candidates by earlier-impression status and the share of feeds
touched; (3) in test, the share of candidates / feeds touched; (4) NDCG effect on val of a penalty for "shown before without contact"
added to a snapshot's val scores, weight chosen on one time half and applied to the other. Writes logs/fable_seen_probe.json."""

import json
import os
import sys
import time

import numpy as np

os.chdir("work/avito_claude")
sys.path.insert(0, "work/avito_claude")
PACK = "work/tmp/avito_claude/packed"
SNAP = (
    sys.argv[1] if len(sys.argv) > 1 else "runs/seed103_ssl/snapshots/c2/val_scores.npy"
)
log = open("logs/fable_seen_probe2.log", "a")


def say(s):
    log.write(time.strftime("%H:%M:%S ") + s + "\n")
    log.flush()


def load(s):
    d = f"{PACK}/{s}"
    return {
        k: np.load(f"{d}/{k}.npy", mmap_mode="r")
        for k in json.load(open(f"{d}/meta.json"))
        if k != "feeds"
    }


t0 = time.time()
tr, va, te = load("train"), load("val"), load("test")
out = {"snapshot": SNAP}
nc = np.asarray(tr["n_cand"]).astype(np.int64)
u = np.asarray(tr["user_id"]).astype(np.int64)
ts = np.asarray(tr["timestamp"]).astype(np.int64)
y = np.asarray(tr["c_y"]).astype(np.int8)
item = np.asarray(tr["c_item"]).astype(np.int64)
cu = np.repeat(u, nc)
cts = np.repeat(ts, nc)
m = cu > 0
say(f"train rows {len(item)}, with user {int(m.sum())}")
key = (cu[m] << 32) | item[m]
yk, tk = y[m], cts[m]
tmin = int(ts.min())
assert (
    int(cu.max()) < (1 << 22)
    and int(item.max()) < (1 << 27)
    and (int(ts.max()) - tmin) // 120 < (1 << 14)
), (int(cu.max()), int(item.max()))
packed = (
    (cu[m] << 41) | (item[m] << 14) | ((tk - tmin) // 120)
)  # user | item | 2-minute slot: one argsort instead of lexsort
order = np.argsort(packed)
del packed
key, yk, tk = key[order], yk[order], tk[order]
del order
say(f"sorted sec {time.time() - t0:.0f}")
start = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
gid = np.repeat(np.arange(len(start)), np.diff(np.r_[start, len(key)]))
cum = np.cumsum(yk.astype(np.int64))
cum_before = (
    cum - yk - np.r_[0, cum[start[1:] - 1]][gid]
)  # contacts of this (user, item) in earlier feeds
tot = (np.r_[cum[start[1:] - 1], cum[-1]] - np.r_[0, cum[start[1:] - 1]])[
    gid
]  # all contacts of this (user, item)
n_before = np.arange(len(key)) - start[gid]
after = tot - cum_before - yk
say(f"train (user,item) groups {len(start)} sec {time.time() - t0:.0f}")
res = {}
for name, sel in (
    ("first_show", n_before == 0),
    ("shown_before_no_contact", (n_before > 0) & (cum_before == 0)),
    ("shown_before_contacted", cum_before > 0),
):
    res[name] = {"rows": int(sel.sum()), "label_rate": round(float(yk[sel].mean()), 5)}
neg_now = yk == 0
res["neg_now_contacted_later_share"] = round(float((after[neg_now] > 0).mean()), 5)
res["neg_now_shown_later_share"] = None
res["rows_shown_before_share"] = round(float((n_before > 0).mean()), 4)
res["pos_shown_before_share"] = round(float((n_before[yk > 0] > 0).mean()), 4)
# by number of earlier shows
for k in (1, 2, 3):
    sel = (n_before == k) & (cum_before == 0)
    res[f"shown_before_{k}_no_contact"] = {
        "rows": int(sel.sum()),
        "label_rate": round(float(yk[sel].mean()), 5),
    }
sel = (n_before >= 4) & (cum_before == 0)
res["shown_before_4plus_no_contact"] = {
    "rows": int(sel.sum()),
    "label_rate": round(float(yk[sel].mean()), 5),
}
out["train"] = res
say("train done")
# per (user, item) aggregate for val / test lookups: shows, contacts, last timestamp
g_key = key[start]
g_n = np.diff(np.r_[start, len(key)])
g_c = np.r_[cum[start[1:] - 1], cum[-1]] - np.r_[0, cum[start[1:] - 1]]
g_last = tk[np.r_[start[1:] - 1, len(key) - 1]]
del key, yk, tk, gid, cum, cum_before, tot, n_before, after
np.savez(
    "work/tmp/avito_claude/fable_seen_groups.npz",
    key=g_key,
    n=g_n.astype(np.uint16),
    c=g_c.astype(np.uint8),
    last=g_last.astype(np.int32),
)
say(f"group table saved sec {time.time() - t0:.0f}")
train_users = np.unique(u[u > 0])


def lookup(sp):
    ncs = np.asarray(sp["n_cand"]).astype(np.int64)
    us = np.asarray(sp["user_id"]).astype(np.int64)
    tss = np.asarray(sp["timestamp"]).astype(np.int64)
    it = np.asarray(sp["c_item"]).astype(np.int64)
    cu_ = np.repeat(us, ncs)
    q = (cu_ << 32) | it
    idx = np.minimum(np.searchsorted(g_key, q), len(g_key) - 1)
    hit = (g_key[idx] == q) & (cu_ > 0)
    n = np.where(hit, g_n[idx], 0)
    c = np.where(hit, g_c[idx], 0)
    days = np.where(hit, (np.repeat(tss, ncs) - g_last[idx]) / 86400.0, -1.0)
    user_in_train = np.isin(us, train_users)
    return n, c, days, user_in_train, ncs


for nm, sp in (("val", va), ("test", te)):
    n, c, days, uit, ncs = lookup(sp)
    say(f"{nm} lookup done sec {time.time() - t0:.0f}")
    co = np.concatenate([[0], np.cumsum(ncs)])
    feed_has = np.add.reduceat((n > 0).astype(np.int64), co[:-1]) > 0
    r = {
        "feeds": int(len(ncs)),
        "feeds_user_in_train_share": round(float(uit.mean()), 4),
        "cand_shown_before_share": round(float((n > 0).mean()), 4),
        "cand_shown_before_share_among_train_users": round(
            float((n > 0)[np.repeat(uit, ncs)].mean()), 4
        ),
        "feeds_with_any_shown_before_share": round(float(feed_has.mean()), 4),
        "days_since_last_show_q": np.quantile(days[n > 0], [0.1, 0.5, 0.9])
        .round(2)
        .tolist()
        if (n > 0).any()
        else None,
    }
    if "c_y" in sp:
        yv = np.asarray(sp["c_y"]).astype(np.float64)
        for name, sel in (
            ("not_shown_before", n == 0),
            ("shown_before_no_contact", (n > 0) & (c == 0)),
            ("shown_before_contacted", c > 0),
        ):
            r[name] = {
                "rows": int(sel.sum()),
                "label_rate": round(float(yv[sel].mean()), 5) if sel.any() else None,
            }
        sel = np.repeat(uit, ncs)
        r["train_users_only"] = {
            name: {
                "rows": int(s.sum()),
                "label_rate": round(float(yv[s].mean()), 5) if s.any() else None,
            }
            for name, s in (
                ("not_shown_before", sel & (n == 0)),
                ("shown_before_no_contact", sel & (n > 0) & (c == 0)),
            )
        }
        # NDCG effect of a penalty on the snapshot scores, weight chosen on one time half, applied to the other
        import train_nn_v10 as T

        vs = np.load(SNAP).astype(np.float64)
        spl = T.Split("val", False)
        base, nd0 = T.evaluate(spl, vs)
        say(f"{nm} base ndcg sec {time.time() - t0:.0f}")
        tsv = np.asarray(spl.a["timestamp"])
        half = tsv < np.median(tsv)
        flag = ((n > 0) & (c == 0)).astype(np.float64)
        sd = vs.std()
        grid = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0]
        tab = {}
        for w in grid:
            _, nd = T.evaluate(spl, vs - w * sd * flag)
            tab[w] = (float(nd[half].mean()), float(nd[~half].mean()), float(nd.mean()))
        best_e = max(grid, key=lambda w: tab[w][0])
        best_l = max(grid, key=lambda w: tab[w][1])
        r["ndcg"] = {
            "base_all": base["val_all"],
            "grid_early_late_all": {
                str(w): [round(v, 5) for v in tab[w]] for w in grid
            },
            "w_chosen_on_early": best_e,
            "late_gain_at_w_early": round(tab[best_e][1] - tab[0.0][1], 5),
            "w_chosen_on_late": best_l,
            "early_gain_at_w_late": round(tab[best_l][0] - tab[0.0][0], 5),
            "feeds_with_flag_ndcg_base": round(float(nd0[feed_has].mean()), 5),
            "feeds_with_flag": int(feed_has.sum()),
        }
    out[nm] = r
    say(f"{nm} done sec {time.time() - t0:.0f}")
out["sec"] = round(time.time() - t0)
json.dump(out, open("logs/fable_seen_probe2.json", "w"), indent=1)
say("done")
print(json.dumps(out, indent=1))
