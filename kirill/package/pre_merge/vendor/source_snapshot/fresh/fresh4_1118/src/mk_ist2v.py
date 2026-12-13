# fresh4 H15: item stats for test also from labeled val feeds (22, 24.09; shuffled display -> position-free expectation).
# Original test_ist2 (= test_ist2c) counts train only: gap 7-10 days, 46% cold. Val is 2-7 days before test and labeled.
# Val analog for the instrument: val stats = train <= 14.09 (val-vt, gap 8-10 like test->train) + a random sample of train feeds of 17-19.09
# of the size of val (gap 3-7 like test->val), position-free expectation. Outputs: val_ist2vr, test_ist2v (6 cols as ist2).
import numpy as np, time, os

D = "work/fresh_1113/data"
O = "work/fresh4_1118/data/feat"
t0 = time.time()
rate = np.load(f"{D}/istat_rate.npy")
PB = np.array([1, 2, 3, 5, 8, 12, 20, 30, 45, 60, 80, 100, 130, 160, 200, 250])
MB = np.array([8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256])
pb = lambda p: np.minimum(np.searchsorted(PB, p, side="right"), 16)
mb = lambda m: np.searchsorted(MB, m, side="right")
EM = np.array(
    [0.0] + [rate[pb(np.arange(m)), mb(np.full(m, m))].mean() for m in range(1, 2001)]
)  # position-free expected rate per feed size
M = np.load(f"{D}/train/M.npy").astype(np.int64)
off = np.r_[0, np.cumsum(M)]
N = len(M)
ci = np.load(f"{D}/train/c_item_id.npy", mmap_mode="r")
cy = np.load(f"{D}/train/c_target.npy", mmap_mode="r")
cp = np.load(f"{D}/train/c_pos.npy", mmap_mode="r")
ts = np.load(f"{D}/train/ts.npy").astype(np.int64)
day = (ts + 3 * 3600) // 86400
dom = np.array([int(time.strftime("%d", time.gmtime(int(d) * 86400))) for d in day])
cand = {s: np.load(f"{D}/{s}/c_item_id.npy") for s in ["val", "test"]}
Mv = np.load(f"{D}/val/M.npy").astype(np.int64)
Nv = len(Mv)
items = np.unique(np.concatenate(list(cand.values())))
NI = len(items)
rg = np.random.default_rng(15)
rec = np.flatnonzero((dom >= 17) & (dom <= 19))
samp = np.zeros(N, bool)
samp[rg.choice(rec, Nv, replace=False)] = True
print(
    "val feeds",
    Nv,
    "train 17-19 feeds",
    len(rec),
    "sampled",
    int(samp.sum()),
    flush=True,
)
K = ["all", "le14", "samp"]
n = {k: np.zeros(NI) for k in K}
c = {k: np.zeros(NI) for k in K}
e = {k: np.zeros(NI) for k in K}
CH = 200000
for a in range(0, N, CH):
    b = min(N, a + CH)
    r0, r1 = off[a], off[b]
    x = np.asarray(ci[r0:r1])
    j = np.searchsorted(items, x)
    j[j >= NI] = 0
    hit = items[j] == x
    y = np.asarray(cy[r0:r1]).astype(np.float64)
    Mr = np.repeat(M[a:b], M[a:b])
    ex = rate[pb(np.asarray(cp[r0:r1]).astype(np.int64)), mb(Mr)]
    exf = EM[np.minimum(Mr, 2000)]
    for k, m, ee in [
        ("all", hit, ex),
        ("le14", hit & np.repeat(dom[a:b] <= 14, M[a:b]), ex),
        ("samp", hit & np.repeat(samp[a:b], M[a:b]), exf),
    ]:
        n[k] += np.bincount(j[m], minlength=NI)
        c[k] += np.bincount(j[m], weights=y[m], minlength=NI)
        e[k] += np.bincount(j[m], weights=ee[m], minlength=NI)
print("train counted", round(time.time() - t0), flush=True)
jv = np.searchsorted(items, cand["val"])
yv = np.load(f"{D}/val/c_target.npy").astype(np.float64)
exv = EM[np.minimum(np.repeat(Mv, Mv), 2000)]
nV = np.bincount(jv, minlength=NI).astype(np.float64)
cV = np.bincount(jv, weights=yv, minlength=NI)
eV = np.bincount(jv, weights=exv, minlength=NI)


def build(s, nn_, cc, ee, tag):
    old = np.load(f"{D}/feat/{s}_ist2.npy")
    j = np.searchsorted(items, cand[s])
    nn_, cc, ee = nn_[j], cc[j], ee[j]
    X = np.column_stack(
        [
            np.log1p(nn_),
            np.log1p(cc),
            (cc + 1.0) / (np.maximum(ee, 0) + 1.0),
            20.0 * (cc + 0.5) / (nn_ + 25.0),
            old[:, 4],
            old[:, 5],
        ]
    ).astype(np.float16)
    np.save(f"{O}/{s}_ist2{tag}.npy", X)
    print(
        s,
        tag,
        "cold share",
        round(float((X[:, 0] == 0).mean()), 4),
        "orig",
        round(float((old[:, 0] == 0).mean()), 4),
        "| rows changed",
        round(
            float(
                (
                    np.abs(
                        X[:, :4].astype(np.float32) - old[:, :4].astype(np.float32)
                    ).max(1)
                    > 1e-3
                ).mean()
            ),
            4,
        ),
        flush=True,
    )


build("val", n["le14"] + n["samp"], c["le14"] + c["samp"], e["le14"] + e["samp"], "vr")
build("test", n["all"] + nV, c["all"] + cV, e["all"] + eV, "v")
# sanity: rebuilding test from "all" alone must reproduce the original
jt = np.searchsorted(items, cand["test"])
old = np.load(f"{D}/feat/test_ist2.npy")
print(
    "sanity test |log1p(n)-orig| max",
    float(np.abs(np.log1p(n["all"][jt]) - old[:, 0].astype(np.float64)).max()),
)
print(
    "val items in sample feeds: share of val-vt cold rows covered",
    round(
        float(
            ((n["le14"][jv] == 0) & (n["samp"][jv] > 0)).sum()
            / max(1, (n["le14"][jv] == 0).sum())
        ),
        4,
    ),
)
print(
    "test cold rows covered by val",
    round(
        float(
            ((n["all"][jt] == 0) & (nV[jt] > 0)).sum()
            / max(1, (n["all"][jt] == 0).sum())
        ),
        4,
    ),
)
print("ist2v done", round(time.time() - t0), flush=True)
