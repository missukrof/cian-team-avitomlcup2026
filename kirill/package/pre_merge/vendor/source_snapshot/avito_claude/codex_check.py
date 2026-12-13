import sys, os, json, numpy as np

os.chdir("work/avito_claude")
sys.path.insert(0, ".")
from blend import combine
from train_nn import Split, ndcg_feed

va = Split("val")
NETS = [
    ("ftval_lagc2_s0", 1),
    ("ftval_lagc2_s1", 1),
    ("ftval_t4c4_s0", 1),
    ("ftval_t4c4_s1", 1),
    ("seed102_lag/snapshots/c3", 2),
]
s, _ = combine(va, "val", NETS, True)
y = np.asarray(va.a["c_y"]).astype(np.float64)
cat = np.asarray(va.a["c_cat"]).astype(int)
hi, hc = np.asarray(va.a["h_item"]), np.asarray(va.a["h_cat"])
ts = np.asarray(va.a["timestamp"])
early = ts < np.median(ts)
out = {}
# 1) share of history events whose item appears elsewhere in the same history; and also among candidates of the feed
rep_h, rep_c, nh = 0, 0, 0
for i in range(len(va)):
    h = hi[va.h_off[i] : va.h_off[i + 1]]
    h = h[h > 0]
    if not len(h):
        continue
    u, inv, cnt = np.unique(h, return_inverse=True, return_counts=True)
    rep_h += (cnt[inv] > 1).sum()
    nh += len(h)
    rep_c += np.isin(h, va.a["c_item"][va.c_off[i] : va.c_off[i + 1]]).sum()
out["hist_event_item_repeated_in_hist"] = rep_h / nh
out["hist_event_item_among_candidates"] = rep_c / nh
# 2) pairwise AUC same vs different category, per feed averaged, by halves
res = {"same": [[], []], "diff": [[], []]}
npos = np.zeros(len(va), int)
onecat = np.zeros(len(va), bool)
poscat_in_hist = np.zeros(len(va), bool)
for i in range(len(va)):
    a, b = va.c_off[i], va.c_off[i + 1]
    yy, ss, cc = y[a:b], s[a:b], cat[a:b]
    p, n = yy > 0, yy == 0
    npos[i] = p.sum()
    if not p.any():
        continue
    onecat[i] = len(np.unique(cc[p])) == 1
    poscat_in_hist[i] = np.isin(cc[p], hc[va.h_off[i] : va.h_off[i + 1]]).all()
    if not n.any():
        continue
    gt = (ss[p][:, None] > ss[n][None, :]) + 0.5 * (ss[p][:, None] == ss[n][None, :])
    same = cc[p][:, None] == cc[n][None, :]
    for k, m in (("same", same), ("diff", ~same)):
        if m.any():
            res[k][0 if early[i] else 1].append(gt[m].mean())
out["auc_same_cat_early_late"] = [float(np.mean(x)) for x in res["same"]]
out["auc_diff_cat_early_late"] = [float(np.mean(x)) for x in res["diff"]]
has = npos > 0
out["feeds_with_pos"] = int(has.sum())
out["feeds_total"] = len(va)
out["npos_dist"] = {
    int(k): int(v) for k, v in zip(*np.unique(npos, return_counts=True)) if k <= 5
}
out["all_pos_one_cat_share_of_all_feeds"] = float(onecat.sum() / len(va))
out["all_pos_one_cat_share_among_ge2pos"] = float(onecat[npos >= 2].mean())
# chance baseline for >=2 positives: if positives were random candidates of the feed
rng = np.random.default_rng(0)
ch = []
for i in np.flatnonzero(npos >= 2):
    cc = cat[va.c_off[i] : va.c_off[i + 1]]
    pick = rng.choice(len(cc), npos[i], replace=False)
    ch.append(len(np.unique(cc[pick])) == 1)
out["random_pos_one_cat_among_ge2pos"] = float(np.mean(ch))


# 3) cheap category-interest probe: add w * (max score within same category in feed) - cross-fit
def nd(sc):
    return np.array(
        [
            ndcg_feed(
                sc[va.c_off[i] : va.c_off[i + 1]], y[va.c_off[i] : va.c_off[i + 1]]
            )
            for i in range(len(va))
        ]
    )


catmax = np.empty_like(s)
catmean = np.empty_like(s)
for i in range(len(va)):
    a, b = va.c_off[i], va.c_off[i + 1]
    cc, ss = cat[a:b], s[a:b]
    for c in np.unique(cc):
        m = cc == c
        srt = np.sort(ss[m])[::-1]
        catmax[a:b][m] = srt[:3].mean()
        catmean[a:b][m] = ss[m].mean()
base = nd(s)
out["base"] = float(base.mean())
for nm, f in (("top3mean", catmax), ("mean", catmean)):
    by = {w: nd(s + w * f) for w in (0.05, 0.1, 0.2, 0.4)}
    by[0.0] = base
    we = max(by, key=lambda w: by[w][early].mean())
    wl = max(by, key=lambda w: by[w][~early].mean())
    d = np.where(early, by[wl], by[we]) - base
    out[f"catpool_{nm}"] = {
        "by_w": {w: round(float(v.mean()), 6) for w, v in sorted(by.items())},
        "cross_gain": round(float(d.mean()), 6),
        "se": round(float(d.std() / np.sqrt(len(d))), 6),
    }
print(json.dumps(out, indent=0))
