"""Probe: did the nets inherit the prod ranker's preference? A LightGBM regressor learns the prod order (within-feed pos percentile)
from gbdt_feats.py features of recent train feeds; its within-feed rank on val is added to the best blend with weight w.
w is chosen on one time half of val and scored on the other (cross-fitted). Negative best w = nets lean towards prod.
python prod_probe.py --nets ftval_lagc2_s0:1,ftval_lagc2_s1:1,ftval_t4c4_s0:1,ftval_t4c4_s1:1,seed102_lag/snapshots/c3:2
"""

import argparse
import json

import lightgbm as lgb
import numpy as np

from blend import combine, feed_rank
from train_nn import Split, ndcg_feed

G = "work/tmp/avito_claude/gbdt"
ap = argparse.ArgumentParser()
ap.add_argument("--nets", required=True)
ap.add_argument("--rounds", type=int, default=400)
args = ap.parse_args()
names = json.load(open(f"{G}/train3/names.json"))
X, pos, grp = (
    np.load(f"{G}/train3/X.npy"),
    np.load(f"{G}/train3/pos.npy").astype(np.float64),
    np.load(f"{G}/train3/group.npy"),
)
off = np.r_[0, np.cumsum(grp)]
pct = np.empty(len(pos))
for i in range(len(grp)):
    a, b = off[i], off[i + 1]
    pct[a:b] = pos[a:b].argsort(kind="stable").argsort() / max(b - a - 1, 1)
cut = off[int(len(grp) * 0.9)]
params = dict(
    objective="l2",
    learning_rate=0.05,
    num_leaves=63,
    min_data_in_leaf=200,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    num_threads=10,
    verbose=-1,
    max_cat_to_onehot=8,
    cat_smooth=50,
)
cat = [names.index("cat")]
bst = lgb.train(
    params,
    lgb.Dataset(X[:cut], -pct[:cut], feature_name=names, categorical_feature=cat),
    args.rounds,
)
p_hold = bst.predict(X[cut:])
sp_hold = np.mean(
    [
        np.corrcoef(p_hold[a - cut : b - cut], -pct[a:b])[0, 1]
        for a, b in zip(off[int(len(grp) * 0.9) : -1], off[int(len(grp) * 0.9) + 1 :])
        if b - a > 3
    ]
)
va = Split("val")
Xv = np.load(f"{G}/val/X.npy")
assert np.array_equal(np.load(f"{G}/val/group.npy"), va.n_cand)
prod = feed_rank(va, bst.predict(Xv))
nets = [
    (x.split(":")[0], float(x.split(":")[1]) if ":" in x else 1.0)
    for x in args.nets.split(",")
]
base, _ = combine(va, "val", nets, True)
y = np.asarray(va.a["c_y"]).astype(np.float64)
ts = np.asarray(va.a["timestamp"])
early = ts < np.median(ts)


def nd(s):
    return np.array(
        [
            ndcg_feed(
                s[va.c_off[i] : va.c_off[i + 1]], y[va.c_off[i] : va.c_off[i + 1]]
            )
            for i in range(len(va))
        ]
    )


prod_alone = nd(prod)
grid = [-0.3, -0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2]
by_w = {w: nd(base + w * prod) for w in grid}
we = max(grid, key=lambda w: by_w[w][early].mean())
wl = max(grid, key=lambda w: by_w[w][~early].mean())
cross = np.where(early, by_w[wl], by_w[we])
d = cross - by_w[0.0]
print(
    json.dumps(
        {
            "holdout_corr_with_prod_order": round(float(sp_hold), 4),
            "prod_imitator_ndcg_val": round(float(prod_alone.mean()), 6),
            "base": round(float(by_w[0.0].mean()), 6),
            "by_w": {w: round(float(v.mean()), 6) for w, v in by_w.items()},
            "w_fit_early": we,
            "w_fit_late": wl,
            "cross_gain": round(float(d.mean()), 6),
            "se": round(float(d.std() / np.sqrt(len(d))), 6),
        }
    )
)
