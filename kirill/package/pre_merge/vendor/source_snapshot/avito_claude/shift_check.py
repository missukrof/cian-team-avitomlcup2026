"""Train vs val vs test: distribution of every model input, to find features the net never sees in train the way it sees them at test.
Row features: log1p of each item-stat column (train with c_stats.npy and with c_stats_lag.npy), c_f[0..4], c_cat;
feed features: n_cand, n_hist, share of candidates seen in train, share with other users' history, history event types and sources, uid0.
Per feature: mean and quantiles per split and the KS distance train -> test; zero share for counts.
python shift_check.py > logs/shift_check.json
"""

import json

import numpy as np

from train_nn import PACK, Split

rng = np.random.default_rng(0)


def ks(a, b):
    a, b = np.sort(a), np.sort(b)
    g = np.unique(
        np.concatenate(
            [
                np.quantile(a, np.linspace(0, 1, 201)),
                np.quantile(b, np.linspace(0, 1, 201)),
            ]
        )
    )
    return float(
        np.max(
            np.abs(
                np.searchsorted(a, g, side="right") / len(a)
                - np.searchsorted(b, g, side="right") / len(b)
            )
        )
    )


def summ(x):
    x = x[np.isfinite(x)]
    return {
        "mean": round(float(x.mean()), 4),
        "zero": round(float((x == 0).mean()), 4),
        "q10_50_90": [round(float(v), 3) for v in np.quantile(x, [0.1, 0.5, 0.9])],
    }


def sample(sp, n_feeds):
    idx = np.sort(rng.choice(len(sp), min(n_feeds, len(sp)), replace=False))
    rows = np.concatenate([np.arange(sp.c_off[i], sp.c_off[i + 1]) for i in idx])
    hrows = np.concatenate([np.arange(sp.h_off[i], sp.h_off[i + 1]) for i in idx])
    return idx, rows, hrows


S = {}
for name, nfe in (("train", 60000), ("val", 14423), ("test", 28600)):
    sp = Split(name, stats=True)
    idx, rows, hrows = sample(sp, nfe)
    st = np.asarray(sp.st[rows]).astype(np.float64)
    F = {
        f"st{k}": np.log1p(np.maximum(st[:, k], 0))
        if k != 5
        else np.log(np.clip(st[:, 5], 1e-2, 1e2))
        for k in range(17)
    }
    if name == "train":
        stl = np.asarray(
            np.load(f"{PACK}/train/c_stats_lag.npy", mmap_mode="r")[rows]
        ).astype(np.float64)
        F.update(
            {
                f"lag_st{k}": np.log1p(np.maximum(stl[:, k], 0))
                if k != 5
                else np.log(np.clip(stl[:, 5], 1e-2, 1e2))
                for k in range(17)
            }
        )
    cf = np.asarray(sp.a["c_f"][rows]).astype(np.float64)
    F.update({f"c_f{k}": cf[:, k] for k in range(cf.shape[1])})
    F["c_cat"] = np.asarray(sp.a["c_cat"][rows]).astype(np.float64)
    fid = np.repeat(np.arange(len(idx)), sp.n_cand[idx])
    G = {
        "n_cand": sp.n_cand[idx].astype(float),
        "n_hist": sp.n_hist[idx].astype(float),
        "seen_share": np.bincount(fid, weights=(st[:, 0] > 0)) / sp.n_cand[idx],
        "hist_users_share": np.bincount(fid, weights=(st[:, 16] > 0)) / sp.n_cand[idx],
        "uid0": (np.asarray(sp.a["user_id"])[idx] == 0).astype(float),
    }
    if name == "train":
        G["lag_seen_share"] = np.bincount(fid, weights=(stl[:, 0] > 0)) / sp.n_cand[idx]
    het, hsrc = np.asarray(sp.a["h_et"][hrows]), np.asarray(sp.a["h_src"][hrows])
    S[name] = {
        "rows": F,
        "feeds": G,
        "h_et": np.bincount(het, minlength=12)[:12] / len(het),
        "h_src": np.bincount(hsrc, minlength=8)[:8] / len(hsrc),
        "c_cat_top": np.bincount(F["c_cat"].astype(int)),
    }
    print(
        json.dumps({"split": name, "feeds": int(len(idx)), "rows": int(len(rows))}),
        flush=True,
    )

out = {}
for kind in ("rows", "feeds"):
    for k in S["test"][kind]:
        res = {s: summ(S[s][kind][k]) for s in ("train", "val", "test")}
        res["ks_train_test"] = round(ks(S["train"][kind][k], S["test"][kind][k]), 3)
        res["ks_val_test"] = round(ks(S["val"][kind][k], S["test"][kind][k]), 3)
        lk = "lag_" + k
        if lk in S["train"][kind]:
            res["train_lag"] = summ(S["train"][kind][lk])
            res["ks_trainlag_test"] = round(
                ks(S["train"][kind][lk], S["test"][kind][k]), 3
            )
        out[k] = res
for k in ("h_et", "h_src"):
    out[k] = {
        s: [round(float(v), 4) for v in S[s][k]] for s in ("train", "val", "test")
    }
ct = {s: S[s]["c_cat_top"] for s in S}
m = max(len(v) for v in ct.values())
ct = {s: np.pad(v, (0, m - len(v))) / v.sum() for s, v in ct.items()}
out["c_cat_tv_distance"] = {
    "train_test": round(float(0.5 * np.abs(ct["train"] - ct["test"]).sum()), 4),
    "val_test": round(float(0.5 * np.abs(ct["val"] - ct["test"]).sum()), 4),
}
order = sorted(
    [k for k in out if isinstance(out[k], dict) and "ks_train_test" in out[k]],
    key=lambda k: -out[k]["ks_train_test"],
)
out["rank_by_ks_train_test"] = [
    [k, out[k]["ks_train_test"], out[k].get("ks_trainlag_test"), out[k]["ks_val_test"]]
    for k in order
]
print(json.dumps(out, ensure_ascii=False))
