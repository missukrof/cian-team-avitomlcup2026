"""Val evaluation reweighted to the cold share of public test: per feed, cold = share of candidates never shown in train
(c_stats column 0 == 0); val feeds get weight p_public(bin) / p_val(bin) over 10 bins of cold share.
Prints plain and reweighted NDCG for single runs and blends, plus the paired difference to the base blend.
python cold_weight.py
"""

import numpy as np

from blend import combine
from train_nn import PACK, Split, ndcg_feed

BASE = "ftval_lagc2_s0:1,ftval_lagc2_s1:1,ftval_t4c4_s0:1,ftval_t4c4_s1:1,seed102_lag/snapshots/c3:2"
BLENDS = {
    "base": BASE,
    "base 4 seeds": "ftval_lagc2_s0:1,ftval_lagc2_s1:1,ftval_lagc2_s2:1,ftval_lagc2_s3:1,ftval_t4c4_s0:1,ftval_t4c4_s1:1,"
    "ftval_t4c4_s2:1,ftval_t4c4_s3:1,seed102_lag/snapshots/c3:4",
    "base +s103c3": BASE + ",seed103_lag/snapshots/c3:1",
    "base +s103ft": BASE + ",ftval_s103c3_s0:1,ftval_s103c3_s1:1",
    "base raw x1": "ftval_lagc2_s0:1,ftval_lagc2_s1:1,ftval_t4c4_s0:1,ftval_t4c4_s1:1,seed102_lag/snapshots/c3:1",
    "base raw x3": "ftval_lagc2_s0:1,ftval_lagc2_s1:1,ftval_t4c4_s0:1,ftval_t4c4_s1:1,seed102_lag/snapshots/c3:3",
    "base +raw s103 c3 x2": BASE + ",seed103_lag/snapshots/c3:2",
    "base +raw s102_4 c4": BASE + ",seed102_lag4/snapshots/c4:1",
    "ft only": "ftval_lagc2_s0:1,ftval_lagc2_s1:1,ftval_t4c4_s0:1,ftval_t4c4_s1:1",
    "all ft + raw": "ftval_lagc2_s0:1,ftval_lagc2_s1:1,ftval_t4c4_s0:1,ftval_t4c4_s1:1,ftval_s103c3_s0:1,ftval_s103c3_s1:1,"
    "ftval_s102c4_s0:1,ftval_s102c4_s1:1,seed102_lag/snapshots/c3:2,seed103_lag/snapshots/c3:2,seed102_lag4/snapshots/c4:2",
}
SINGLE = [
    "ftval_lagc2_s0",
    "ftval_t4c4_s1",
    "ftval_s103c3_s1",
    "ftval_s102c4_s1",
    "seed102_lag/snapshots/c3",
    "seed103_lag/snapshots/c3",
    "seed102_lag4/snapshots/c4",
]


def cold_share(split):
    sp = Split(split, False)
    c0 = np.load(f"{PACK}/{split}/c_stats.npy", mmap_mode="r")[:, 0]
    cold = np.add.reduceat(
        (np.asarray(c0) == 0).astype(np.float64), sp.c_off[:-1]
    ) / np.diff(sp.c_off)
    return sp, cold


def main():
    va, cv = cold_share("val")
    te, ct = cold_share("test")
    ts = np.asarray(te.a["timestamp"])
    pub = ts <= np.quantile(ts, 0.3)
    bins = np.linspace(0, 1, 11)
    bv = np.clip(np.digitize(cv, bins) - 1, 0, 9)
    bt = np.clip(np.digitize(ct[pub], bins) - 1, 0, 9)
    pv = np.bincount(bv, minlength=10) / len(bv)
    pt = np.bincount(bt, minlength=10) / len(bt)
    w = (pt / np.maximum(pv, 1e-9))[bv]
    w = w / w.mean()
    print(
        "cold share mean: val %.3f public %.3f private %.3f; weight ESS %.0f of %d"
        % (
            cv.mean(),
            ct[pub].mean(),
            ct[~pub].mean(),
            w.sum() ** 2 / (w**2).sum(),
            len(w),
        )
    )
    print("bins val   ", np.round(pv, 3))
    print("bins public", np.round(pt, 3))
    y = np.asarray(va.a["c_y"]).astype(np.float64)

    def nd(s):
        return np.array(
            [
                ndcg_feed(
                    s[va.c_off[i] : va.c_off[i + 1]], y[va.c_off[i] : va.c_off[i + 1]]
                )
                for i in range(len(va))
            ]
        )

    res = {}
    for k, v in BLENDS.items():
        runs = [(r.rsplit(":", 1)[0], float(r.rsplit(":", 1)[1])) for r in v.split(",")]
        s, _ = combine(va, "val", runs, True)
        res[k] = nd(s)
    for r in SINGLE:
        s, _ = combine(va, "val", [(r, 1.0)], True)
        res[r] = nd(s)
    b = res["base"]
    print(
        "%-28s %9s %9s %9s %9s %9s"
        % ("", "plain", "cold-w", "d plain", "d cold-w", "se cold-w")
    )
    for k, x in res.items():
        d = x - b
        se = np.sqrt(
            np.average((d - np.average(d, weights=w)) ** 2, weights=w)
            / (w.sum() ** 2 / (w**2).sum())
        )
        print(
            "%-28s %.5f %.5f %+.5f %+.5f %.5f"
            % (
                k,
                x.mean(),
                np.average(x, weights=w),
                d.mean(),
                np.average(d, weights=w),
                se,
            )
        )
    hi = cv >= np.quantile(cv, 0.75)
    print(
        "NDCG on coldest quarter of val feeds (cold share >= %.2f):"
        % np.quantile(cv, 0.75)
    )
    for k, x in res.items():
        print("  %-28s %.5f  d %+.5f" % (k, x[hi].mean(), (x - b)[hi].mean()))


if __name__ == "__main__":
    main()
