# hgap.py : is val/test history frozen before the feed? For a user's latest earlier train feed A and later feed B (train/val/test),
# offset = index in B's history (0 = most recent) where A's 3 most recent events appear as a run. Offset = new events between A and B.
# Compare per day gap: train->train pairs vs train->val, train->test. New events per day much lower for val/test = history gap.
import numpy as np, pandas as pd

D = "work/fresh_1113/data"


def ld(s):
    H = np.load(f"{D}/{s}/H.npy").astype(np.int64)
    hi = np.load(f"{D}/{s}/h_item_id.npy", mmap_mode="r")
    het = np.load(f"{D}/{s}/h_etype.npy", mmap_mode="r")
    u = np.load(f"{D}/{s}/user_id.npy")
    ts = np.load(f"{D}/{s}/ts.npy").astype(np.int64)
    st = np.r_[0, np.cumsum(H)[:-1]]
    return dict(H=H, hi=hi, het=het, u=u, ts=ts, st=st)


T = ld("train")
V = ld("val")
E = ld("test")


def hist(S, i):
    a = S["st"][i]
    return np.asarray(S["hi"][a : a + S["H"][i]]).astype(np.int64) * 4 + np.asarray(
        S["het"][a : a + S["H"][i]]
    ).astype(np.int64)


def offset(hA, hB):
    if len(hA) < 3 or len(hB) < 3:
        return -2
    k = hA[:3]
    c = np.flatnonzero((hB[:-2] == k[0]) & (hB[1:-1] == k[1]) & (hB[2:] == k[2]))
    return int(c[0]) if len(c) else -1


day = lambda ts: (ts + 3 * 3600) // 86400
rng = np.random.default_rng(0)
# latest train feed per user, with its ts
dfT = pd.DataFrame(
    {"u": T["u"], "ts": T["ts"], "i": np.arange(len(T["u"]))}
).sort_values(["u", "ts"])
last = dfT.groupby("u").tail(1).set_index("u")
rows = []
for name, S in [("val", V), ("test", E)]:
    idx = np.flatnonzero(np.isin(S["u"], last.index.values))
    idx = rng.choice(idx, min(3000, len(idx)), replace=False)
    for j in idx:
        r = last.loc[S["u"][j]]
        i = int(r["i"])
        hB = hist(S, j)
        hA = hist(T, i)
        rows.append(
            (
                name,
                int(day(S["ts"][j]) - day(r["ts"])),
                offset(hA, hB),
                len(hA),
                len(hB),
            )
        )
# train->train consecutive pairs
dfT["prev_i"] = dfT.groupby("u")["i"].shift(1)
dfT["prev_ts"] = dfT.groupby("u")["ts"].shift(1)
pr = dfT.dropna().sample(20000, random_state=0)
for _, r in pr.iterrows():
    hA = hist(T, int(r["prev_i"]))
    hB = hist(T, int(r["i"]))
    rows.append(
        (
            "train",
            int(day(r["ts"]) - day(r["prev_ts"])),
            offset(hA, hB),
            len(hA),
            len(hB),
        )
    )
R = pd.DataFrame(rows, columns=["split", "dd", "off", "HA", "HB"])
R["found"] = R.off >= 0
R["ddb"] = pd.cut(R.dd, [-1, 0, 1, 2, 3, 5, 8, 12, 20, 40])
g = R.groupby(["split", "ddb"], observed=True).agg(
    n=("off", "size"),
    found=("found", "mean"),
    off_med=("off", lambda x: np.median(x[x >= 0]) if (x >= 0).any() else np.nan),
    off_mean=("off", lambda x: x[x >= 0].mean() if (x >= 0).any() else np.nan),
    HB=("HB", "mean"),
)
print(g.round(2).to_string())
print(
    "same-day sanity (train, dd=0): fraction off==0",
    round(float((R[(R.split == "train") & (R.dd == 0)].off == 0).mean()), 3),
)
