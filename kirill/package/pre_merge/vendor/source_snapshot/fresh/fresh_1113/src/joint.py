# Joint blend on val: Kirill's base (u4749_s42_h47w3_h49w3, OOF val_corr) vs my stack. Read-only on ~/avito_claude (allowed by Kirill 16.11).
import numpy as np, pandas as pd, json, sys

F = "work/fresh_1113"
D = F + "/data"
KA = "work/avito_claude/research_claude"
MINE = sys.argv[1] if len(sys.argv) > 1 else "sub_v18b"
M = np.load(f"{D}/val/M.npy").astype(np.int64)
nf = len(M)
fidx = np.repeat(np.arange(nf), M)
y = np.load(f"{D}/val/c_target.npy").astype(np.float64)
ts = np.load(f"{D}/val/ts.npy").astype(np.int64)
clean = np.load(f"{D}/feat/val_clean_feed_mask.npy").astype(bool)
day = (ts + 3 * 3600) // 86400
days = np.unique(day)


def ndcg(score):
    o = np.lexsort((y, -score, fidx))
    ys = y[o]
    f = fidx[o]
    rank = np.arange(len(f)) - np.repeat(np.r_[0, np.cumsum(M)[:-1]], M)
    disc = 1 / np.log2(rank + 2)
    dcg = np.bincount(f, ys * disc, nf)
    npos = np.bincount(f, ys, nf).astype(int)
    cd = np.r_[0, np.cumsum(1 / np.log2(np.arange(1, 600) + 1))]
    return np.where(npos > 0, dcg / np.maximum(cd[npos], 1e-12), 1.0)


def fz(x):
    s = pd.Series(np.asarray(x, np.float64))
    g = s.groupby(fidx)
    return ((s - g.transform("mean")) / (g.transform("std") + 1e-9)).to_numpy()


H = np.load(f"{KA}/lastfeed/u4749_s42_h47w3_h49w3_val_corr.npy").astype(np.float64)
Me = np.load(f"{F}/subs/{MINE}_val.npy").astype(np.float64)
G = np.load(
    f"{D}/feat/oof_as2_v1_X_covis2_ist2_prev_cf_svd64_f5dyn_pte_cfrec_prev2.npy"
).astype(np.float64)
zH, zM, zG = fz(H), fz(Me), fz(G)
zA = fz(zH + 0.2 * zG)


def rep(nm, s):
    d = ndcg(s)
    r = {"clean": round(d[clean].mean(), 5)}
    for dd in days:
        mk = clean & (day == dd)
        if mk.sum() > 500:
            r[str(pd.Timestamp(dd * 86400, unit="s").date())] = round(d[mk].mean(), 5)
    print(nm, json.dumps(r), flush=True)
    return d


print(
    "feeds",
    nf,
    "clean",
    clean.sum(),
    "days",
    [
        (
            str(pd.Timestamp(dd * 86400, unit="s").date()),
            int((clean & (day == dd)).sum()),
        )
        for dd in days
    ],
)
print(
    "corr zH-zM",
    np.corrcoef(zH, zM)[0, 1].round(4),
    "zA-zM",
    np.corrcoef(zA, zM)[0, 1].round(4),
)
dH = rep("his_base", zH)
dA = rep("his_A", zA)
dM = rep(MINE, zM)
for base, zb, db in [("H", zH, dH), ("A", zA, dA)]:
    for w in [0.2, 0.3, 0.35, 0.4, 0.5, 0.6]:
        d = rep(f"{base}+mine w{w}", (1 - w) * zb + w * zM)
        x = (d - db)[clean]
        print(
            "   gain",
            round(x.mean(), 5),
            "se",
            round(x.std(ddof=1) / np.sqrt(len(x)), 5),
        )
