"""Why does fine-tuning on val help: where the gain sits and what the fine-tuned net relies on differently.
For pairs (base snapshot -> its val fine-tune, OOF over val time halves):
  1. per-feed NDCG gain by feed segments;
  2. shift of within-feed rank percentile of positives and negatives by candidate buckets;
  3. within-feed Spearman of the score with each input statistic, base vs fine-tuned;
  4. contact-rate lift by the same buckets in train (sample) vs val: how P(y | feature) shifts between the splits.
python ft_diff.py > logs/ft_diff.json
"""

import json

import numpy as np

from train_nn import PACK, RUNS, Split, ndcg_feed

PAIRS = [
    ("night_dcn_mlm/snapshots/c3", "ftval_mainc3_lr3_e1"),
    ("main_t4c4/snapshots/c1", "ftval_t4c4_s0"),
    ("night_lag/snapshots/c2", "ftval_lagc2_s0"),
]
rng = np.random.default_rng(0)
va = Split("val", stats=True)
y = np.asarray(va.a["c_y"]).astype(np.float64)
st = np.asarray(va.st).astype(np.float64)
nf = len(va)
fid = np.repeat(np.arange(nf), va.n_cand)
ts = np.asarray(va.a["timestamp"])
users = np.asarray(va.a["user_id"])
out = {"val_rows": int(len(y)), "val_feeds": nf, "val_rate": round(float(y.mean()), 5)}

tr_users = np.unique(np.asarray(np.load(f"{PACK}/train/user_id.npy", mmap_mode="r")))
known = np.isin(users, tr_users) & (users != 0)


def rank_pct(s):
    r = np.empty(len(s))
    for i in range(nf):
        a, b = va.c_off[i], va.c_off[i + 1]
        r[a:b] = s[a:b].argsort(kind="stable").argsort() / max(b - a - 1, 1)
    return r


def feed_ndcg(s):
    return np.array(
        [
            ndcg_feed(
                s[va.c_off[i] : va.c_off[i + 1]], y[va.c_off[i] : va.c_off[i + 1]]
            )
            for i in range(nf)
        ]
    )


def mean_se(d):
    return [
        round(float(d.mean()), 5),
        round(float(d.std() / np.sqrt(max(len(d), 1))), 5),
        int(len(d)),
    ]


# candidate buckets
c0, c1, c2, c3, c16 = st[:, 0], st[:, 1], st[:, 2], st[:, 3], st[:, 16]
rate5 = st[:, 5]
cand_b = {
    "train_cand=0": c0 == 0,
    "train_cand 1-5": (c0 >= 1) & (c0 <= 5),
    "train_cand 6-50": (c0 > 5) & (c0 <= 50),
    "train_cand>50": c0 > 50,
    "train_pos=0 & cand>0": (c3 == 0) & (c0 > 0),
    "train_pos>=1": c3 >= 1,
    "val_cand=1": c1 <= 1,
    "val_cand 2-5": (c1 >= 2) & (c1 <= 5),
    "val_cand>5": c1 > 5,
    "test_cand=0": c2 == 0,
    "test_cand>0": c2 > 0,
    "hist_users=0": c16 == 0,
    "hist_users 1-10": (c16 >= 1) & (c16 <= 10),
    "hist_users>10": c16 > 10,
}
seen_share = np.bincount(fid, weights=(c0 > 0).astype(float)) / va.n_cand
q = lambda x, k: np.digitize(x, np.quantile(x, np.linspace(0, 1, k + 1)[1:-1]))
feed_b = {
    "time_q": q(ts.astype(np.float64), 4),
    "hist_q": q(va.n_hist.astype(np.float64), 4),
    "cand_q": q(va.n_cand.astype(np.float64), 4),
    "seen_share_q": q(seen_share, 4),
    "user": np.where(users == 0, 0, np.where(known, 1, 2)),
    "n_pos": np.minimum(np.bincount(fid, weights=y).astype(int), 3),
}
out["feed_bucket_edges"] = {
    "seen_share": [
        round(float(x), 3) for x in np.quantile(seen_share, [0.25, 0.5, 0.75])
    ],
    "user": "0 = uid0, 1 = user in train, 2 = new user",
}

for base, ft in PAIRS:
    sb = np.load(f"{RUNS}/{base}/val_scores.npy").astype(np.float64)
    sf = np.load(f"{RUNS}/{ft}/val_scores.npy").astype(np.float64)
    nb, nfin = feed_ndcg(sb), feed_ndcg(sf)
    d = nfin - nb
    res = {
        "ndcg_base": round(float(nb.mean()), 5),
        "ndcg_ft": round(float(nfin.mean()), 5),
        "gain": mean_se(d),
    }
    for k, seg in feed_b.items():
        res[f"gain_by_{k}"] = {int(g): mean_se(d[seg == g]) for g in np.unique(seg)}
    rb, rf = rank_pct(sb), rank_pct(sf)
    dr = rf - rb
    pos = y > 0
    res["rank_shift"] = {
        k: {
            "pos": mean_se(dr[m & pos]),
            "neg": mean_se(dr[m & ~pos]),
            "share_rows": round(float(m.mean()), 4),
            "rate": round(float(y[m].mean()), 5),
        }
        for k, m in cand_b.items()
    }
    # within-feed Spearman of score with statistics
    feats = {
        "log_cand_all": np.log1p(c0 + c1 + c2),
        "train_cand": np.log1p(c0),
        "val_cand": np.log1p(c1),
        "test_cand": np.log1p(c2),
        "train_pos": np.log1p(c3),
        "rate_debiased": np.log(np.clip(rate5, 1e-2, 1e2)),
        "hist_users": np.log1p(c16),
    }
    sp = {}
    for name, x in feats.items():
        rx = rank_pct(x + 1e-9 * rng.standard_normal(len(x)))
        cb, cf = [], []
        for i in range(nf):
            a, b = va.c_off[i], va.c_off[i + 1]
            if b - a < 5 or rx[a:b].std() == 0:
                continue
            cb.append(np.corrcoef(rx[a:b], rb[a:b])[0, 1])
            cf.append(np.corrcoef(rx[a:b], rf[a:b])[0, 1])
        sp[name] = [round(float(np.nanmean(cb)), 4), round(float(np.nanmean(cf)), 4)]
    res["spearman_base_ft"] = sp
    out[f"{base} -> {ft}"] = res

# contact-rate lift by bucket, train sample vs val
tr = Split("train", stats=True)
idx = np.sort(rng.choice(len(tr), 150000, replace=False))
rows = np.concatenate([np.arange(tr.c_off[i], tr.c_off[i + 1]) for i in idx])
ty = np.asarray(tr.a["c_y"][rows]).astype(np.float64)
tst = np.asarray(tr.st[rows]).astype(np.float64)
t0, t1, t2, t3, t16 = tst[:, 0], tst[:, 1], tst[:, 2], tst[:, 3], tst[:, 16]
tb = {
    "train_cand=0": t0 == 0,
    "train_cand 1-5": (t0 >= 1) & (t0 <= 5),
    "train_cand 6-50": (t0 > 5) & (t0 <= 50),
    "train_cand>50": t0 > 50,
    "train_pos=0 & cand>0": (t3 == 0) & (t0 > 0),
    "train_pos>=1": t3 >= 1,
    "val_cand=0": t1 == 0,
    "val_cand>0": t1 > 0,
    "test_cand=0": t2 == 0,
    "test_cand>0": t2 > 0,
    "hist_users=0": t16 == 0,
    "hist_users 1-10": (t16 >= 1) & (t16 <= 10),
    "hist_users>10": t16 > 10,
}
out["lift_train_sample"] = {
    "rate": round(float(ty.mean()), 5),
    "rows": int(len(ty)),
    **{
        k: [
            round(float(m.mean()), 4),
            round(float(ty[m].mean() / ty.mean()), 3) if m.any() else None,
        ]
        for k, m in tb.items()
    },
}
out["lift_val"] = {
    k: [
        round(float(m.mean()), 4),
        round(float(y[m].mean() / y.mean()), 3) if m.any() else None,
    ]
    for k, m in cand_b.items()
}
print(json.dumps(out, ensure_ascii=False, indent=1))
