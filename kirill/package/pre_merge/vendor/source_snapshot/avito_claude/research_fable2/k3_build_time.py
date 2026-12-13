"""10.11 (Fable, section 18 of the branches note): k3_build_lag.py with the lag as arguments: k3_build_time.py all|s|merge LAG_MIN LAG_MAX TAG
(days; LAG_MAX > LAG_MIN - uniform per feed with the generator of stats_lag.py, else the constant LAG_MIN; TAG names the files:
k3/train_c_k3_<TAG>.npy). "past" = 0 0: every earlier train feed. Text of k3_build_lag.py below.
10.11 (Fable, section 18 of the branches note): K3 for train rows from the past only -> research_fable2/k3/train_c_k3_{TAG}.npy. CPU; new files only.

The table of k3_build.py has no time: a train row sees the histories of every later feed, so the feature exists for 87% of train rows against
62% of val and 55% of test rows. Here a train row of a feed at time t sees only the train feeds with timestamp < t - lag, with the lag of
stats_lag.py (the same generator and draws: uniform 2-10 days per feed), as the item statistics of the recipe (c_stats_lag.npy): val sits 2-5
days and test 6-10 days after the end of train. Val and test rows keep k3/<split>_c_k3.npy. Other rules as in k3_build.py: anonymous feeds are
not in the table, the feeds of the row's own user are removed.

k3_build_lag.py all | s   -> k3/train_c_k3_{TAG}_<tag>.npy (rows x 2: number of other users' earlier feeds with the item in history, cosine)
k3_build_lag.py merge     -> k3/train_c_k3_{TAG}.npy (rows x 4: n_all, cos_all, n_s, cos_s); removes the per-tag parts after the check.
"""

import json, os, sys, time

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import scipy.sparse as sps

MODE = sys.argv[1]
assert MODE in ("all", "s", "merge"), MODE
HOME = os.path.expanduser("~/avito_claude")
os.chdir(HOME)
PACK = "work/tmp/avito_claude/packed"
SRC = "research_fable2"
OUT = "research_fable2/k3"
LAG_MIN, LAG_MAX, TAG = float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
assert TAG not in ("lag", "diag", "all", "s") and TAG.isalnum(), TAG
t0 = time.time()
LOG = open(f"{OUT}/k3_build_{TAG}_{MODE}.log", "x")


def log(*a):
    s = f"[{time.time() - t0:7.1f}s] " + " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


def A(k):
    return np.load(f"{PACK}/train/{k}.npy", mmap_mode="r")


def new(path):
    assert not os.path.exists(path), path
    return path


R = len(A("c_item"))
if MODE == "merge":
    x = np.concatenate(
        [np.load(f"{OUT}/train_c_k3_{TAG}_{t}.npy") for t in ("all", "s")], 1
    )
    assert x.shape == (R, 4), x.shape
    assert (
        np.isfinite(x).all()
        and (x[:, 0] >= x[:, 2]).all()
        and (np.abs(x[:, [1, 3]]) <= 1.0001).all()
    )
    np.save(new(f"{OUT}/train_c_k3_{TAG}.npy"), x)
    chk = np.load(f"{OUT}/train_c_k3_{TAG}.npy", mmap_mode="r")
    assert chk.shape == x.shape and np.array_equal(np.asarray(chk[-1000:]), x[-1000:])
    res = {
        "rows": int(R),
        "with_all": round(float((x[:, 0] > 0).mean()), 4),
        "with_s": round(float((x[:, 2] > 0).mean()), 4),
        "n_all_q50_q90_q99": [
            float(v) for v in np.quantile(x[::7, 0], [0.5, 0.9, 0.99])
        ],
        "cos_all_mean": round(float(x[x[:, 0] > 0, 1].mean()), 4),
        "cos_s_mean": round(float(x[x[:, 2] > 0, 3].mean()), 4),
    }
    for t in ("all", "s"):
        os.remove(f"{OUT}/train_c_k3_{TAG}_{t}.npy")
    json.dump(res, open(new(f"{OUT}/k3_{TAG}_merge.json"), "w"), indent=1)
    log(json.dumps(res))
    log("DONE")
    sys.exit(0)

for f in (f"train_c_k3_{TAG}_{MODE}.npy", f"k3_build_{TAG}_{MODE}.json"):
    assert not os.path.exists(f"{OUT}/{f}"), f
ids = np.load(f"{SRC}/p17_item_ids.npy")
NI = len(ids)
hi = np.asarray(A("h_item"))
MAXID = int(max(int(ids.max()), int(hi.max()))) + 1
idx_of = np.full(MAXID, -1, np.int32)
idx_of[ids] = np.arange(NI, dtype=np.int32)
assert idx_of[0] == -1
nc = np.asarray(A("n_cand")).astype(np.int64)
NF = len(nc)
assert NF < (1 << 22) and NI < (1 << 26)
uid = np.asarray(A("user_id")).astype(np.int64)
known = uid > 0
fts = np.asarray(A("timestamp")).astype(np.int64)
trel = fts - fts.min()
assert int(trel.max()) < (1 << 31)
lag = (
    (np.random.default_rng(2026).uniform(LAG_MIN, LAG_MAX, NF) * 86400).astype(np.int64)
    if LAG_MAX > LAG_MIN
    else np.full(NF, int(LAG_MIN * 86400), np.int64)
)
cutf = trel - lag
Un = np.asarray(A("user_emb")).astype(np.float32)
Un /= np.maximum(np.linalg.norm(Un, axis=1, keepdims=True), 1e-6)
log(
    "train feeds",
    NF,
    "days",
    round(float(trel.max()) / 86400, 2),
    "feeds with a positive cut",
    round(float((cutf > 0).mean()), 4),
)
jh = np.where(hi > 0, idx_of[np.maximum(hi, 0)], -1)
fe = np.repeat(np.arange(NF, dtype=np.int32), np.asarray(A("n_hist")).astype(np.int64))
keep = (jh >= 0) & known[fe]
if MODE == "s":
    keep &= np.asarray(A("h_et")) != 1
ku = np.unique((jh[keep].astype(np.int64) << 22) | fe[keep])
del hi, jh, fe, keep
r = (ku >> 22).astype(np.int64)
c = (ku & ((1 << 22) - 1)).astype(np.int32)
del ku
o = np.argsort((r << 32) | trel[c], kind="stable")
key_s = ((r << 32) | trel[c])[o]
c_s = c[o]
del o, c  # pairs by (item, feed time); r keeps its order
ip = np.r_[0, np.cumsum(np.bincount(r, minlength=NI).astype(np.int64))]
log(
    "distinct (item, feed) pairs",
    len(r),
    "items with feeds",
    int((np.diff(ip) > 0).sum()),
)
key2 = (uid[c_s] << 26) | r
o2 = np.argsort(key2, kind="stable")
key2s = key2[o2]
feed2 = c_s[o2]
del key2, o2, r
cj = idx_of[np.asarray(A("c_item"))].astype(np.int64)
assert (cj >= 0).all()
cg = np.repeat(np.arange(NF, dtype=np.int32), nc)
cut = cutf[cg]
start = ip[cj]
q = (cj << 32) | np.maximum(cut, 0)
oq = np.argsort(q, kind="stable")
stop = np.empty(R, np.int64)
stop[oq] = np.searchsorted(key_s, q[oq], "left")
del q, oq, key_s
stop = np.where(cut > 0, stop, start)
assert (stop >= start).all() and (stop <= ip[cj + 1]).all()
q = (uid[cg] << 26) | cj
oq = np.argsort(q, kind="stable")
qs = q[oq]
del q
lo = np.empty(R, np.int64)
lo[oq] = np.searchsorted(key2s, qs, "left")
n_own = np.empty(R, np.int32)
n_own[oq] = (np.searchsorted(key2s, qs, "right") - lo[oq]).astype(np.int32)
del qs, oq, key2s
n_own[~known[cg]] = 0
log(
    "rows with earlier feeds",
    round(float((stop > start).mean()), 4),
    "rows with an own part at any time",
    int((n_own > 0).sum()),
)
ordc = np.argsort(cj, kind="stable")
cjs = cj[ordc]
out = np.zeros((R, 2), np.float32)
own_used = 0
PCH, SUB = 3_000_000, 1_000_000
a = 0
k = 0
while a < NI:
    b = int(min(NI, max(a + 1, np.searchsorted(ip, ip[a] + PCH, "right") - 1)))
    pa, pb = int(ip[a]), int(ip[b])
    C = np.zeros((pb - pa + 1, 128), np.float64)
    if pb > pa:
        np.cumsum(Un[c_s[pa:pb]], axis=0, dtype=np.float64, out=C[1:])
    r0, r1 = int(np.searchsorted(cjs, a)), int(np.searchsorted(cjs, b))
    for s0 in range(r0, r1, SUB):
        rows = ordc[s0 : min(s0 + SUB, r1)]
        v = (C[stop[rows] - pa] - C[start[rows] - pa]).astype(np.float32)
        un = Un[cg[rows]]
        n = stop[rows] - start[rows]
        no = n_own[rows].astype(np.int64)
        w = np.flatnonzero(no > 0)
        if len(
            w
        ):  # own feeds of the row's user with the item in history that are earlier than the row's cut
            L = no[w]
            ipo = np.r_[0, np.cumsum(L)]
            flat = np.repeat(lo[rows[w]] - ipo[:-1], L) + np.arange(ipo[-1])
            f2 = feed2[flat]
            ok = trel[f2] < np.repeat(cut[rows[w]], L)
            rr = np.repeat(np.arange(len(w)), L)[ok]
            if len(rr):
                S = (
                    sps.csr_matrix(
                        (np.ones(len(rr), np.float32), (rr, f2[ok])), shape=(len(w), NF)
                    )
                    @ Un
                )
                v[w] -= S
                n[w] -= np.bincount(rr, minlength=len(w))
                own_used += int(ok.sum())
        assert (n >= 0).all()
        nrm = np.sqrt(np.einsum("ij,ij->i", v, v))
        dot = np.einsum("ij,ij->i", v, un)
        out[rows, 0] = n
        out[rows, 1] = np.clip(
            np.where((n > 0) & (nrm > 1e-3), dot / np.maximum(nrm, 1e-6), 0.0),
            -1.0,
            1.0,
        )
    if k % 5 == 0:
        log("items", b, "of", NI, "pairs", pb, "rows done", r1, "of", R)
    a = b
    k += 1
assert np.isfinite(out).all()
np.save(new(f"{OUT}/train_c_k3_{TAG}_{MODE}.npy"), out)
res = {
    "mode": MODE,
    "pairs": int(len(c_s)),
    "rows": int(R),
    "with_feature": round(float((out[:, 0] > 0).mean()), 4),
    "own_feed_pairs_removed": int(own_used),
    "n_q50_q90_q99": [float(v_) for v_ in np.quantile(out[::7, 0], [0.5, 0.9, 0.99])],
    "cos_mean": round(float(out[out[:, 0] > 0, 1].mean()), 4),
    "train_days": round(float(trel.max()) / 86400, 2),
}
json.dump(res, open(new(f"{OUT}/k3_build_{TAG}_{MODE}.json"), "w"), indent=1)
log(json.dumps(res))
log("DONE")
