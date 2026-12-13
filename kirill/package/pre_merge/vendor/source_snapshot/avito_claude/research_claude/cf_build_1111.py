"""Collaborative item embeddings (TF-IDF + truncated SVD, one history per user) and per-row CF features. CPU only."""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "8"
import time, json, math
import numpy as np
import scipy.sparse as sp_
from sklearn.preprocessing import normalize
from sklearn.utils.extmath import randomized_svd

H = os.path.expanduser("~/avito_claude")
P = "work/tmp/avito_claude/packed"
OD = f"{H}/research_claude/cf1111"
os.makedirs(OD, exist_ok=False)
t0 = time.time()
T = {}


def log(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


def A(s, k):
    return np.load(f"{P}/{s}/{k}.npy", mmap_mode="r")


SPL = ("train", "val", "test")
SH = 27
MASK = (1 << SH) - 1
summ = {}
# ---------------- step 1: corpus
ts0 = time.time()
nh = {s: np.asarray(A(s, "n_hist")).astype(np.int64) for s in SPL}
nc = {s: np.asarray(A(s, "n_cand")).astype(np.int64) for s in SPL}
ho = {s: np.r_[0, np.cumsum(nh[s])] for s in SPL}
co = {s: np.r_[0, np.cumsum(nc[s])] for s in SPL}
U = np.concatenate([np.asarray(A(s, "user_id")).astype(np.int64) for s in SPL])
TS = np.concatenate([np.asarray(A(s, "timestamp")).astype(np.int64) for s in SPL])
sid = np.concatenate([np.full(len(nh[s]), i, np.int8) for i, s in enumerate(SPL)])
loc = np.concatenate([np.arange(len(nh[s])) for s in SPL])
order = np.lexsort((np.arange(len(U)), TS, U))
Us = U[order]
first = np.r_[True, Us[1:] != Us[:-1]] & (Us != 0)
chosen = order[first]
log("users with first feed", len(chosen), "feeds total", len(U))
uidx = np.full(len(U), -1, np.int64)
uidx[chosen] = np.arange(len(chosen))  # chosen sorted by user id
off = 0
uidx_s = {}
for s in SPL:
    uidx_s[s] = uidx[off : off + len(nh[s])]
    off += len(nh[s])
del U, TS, sid, loc, order, Us, first, uidx
keys = []
nmiss = 0
nev = 0
maxit = 0
minit = 1 << 60
for s in SPL:
    hi = A(s, "h_item")
    FB = 200_000
    nf = len(nh[s])
    for fa in range(0, nf, FB):
        fb = min(nf, fa + FB)
        ea, eb = ho[s][fa], ho[s][fb]
        it = np.asarray(hi[ea:eb]).astype(np.int64)
        fid = np.repeat(np.arange(fa, fb), nh[s][fa:fb])
        u = uidx_s[s][fid]
        m = u >= 0
        nev += int(m.sum())
        okm = m & (it > 0)
        nmiss += int((m & (it <= 0)).sum())
        if okm.any():
            maxit = max(maxit, int(it[okm].max()))
            minit = min(minit, int(it[okm].min()))
        k = (u[okm] << SH) | it[okm]
        keys.append(np.unique(k))
    log("corpus gathered", s)
assert maxit < (1 << SH)
keys = np.unique(np.concatenate(keys))
log(
    "unique (user,item) pairs",
    len(keys),
    "events in chosen histories",
    nev,
    "missing (<=0)",
    nmiss,
    "item id range",
    minit,
    maxit,
)
us = keys >> SH
its = (keys & MASK).astype(np.int64)
del keys
cnt = np.bincount(its, minlength=maxit + 1)  # users per item (pairs unique)
vocab0 = cnt >= 3
log("items with >=3 users", int(vocab0.sum()), "of distinct", int((cnt > 0).sum()))
m = vocab0[its]
us = us[m]
its = its[m]
ucnt = np.bincount(us, minlength=len(chosen))
keepu = ucnt >= 2
m = keepu[us]
us = us[m]
its = its[m]
n_users = int(keepu.sum())
log("users kept", n_users, "of", len(chosen), "pairs", len(us))
umap = np.cumsum(keepu) - 1
us = umap[us]
dfc = np.bincount(its, minlength=maxit + 1)
item_ids = np.nonzero(dfc > 0)[0].astype(np.int64)
dropped_zero = int(vocab0.sum()) - len(item_ids)
col = np.full(maxit + 1, -1, np.int64)
col[item_ids] = np.arange(len(item_ids))
cols = col[its]
V = len(item_ids)
df = dfc[item_ids].astype(np.float64)
indptr = np.r_[0, np.cumsum(np.bincount(us, minlength=n_users))]
X = sp_.csr_matrix(
    (np.ones(len(cols), np.float32), cols.astype(np.int32), indptr), shape=(n_users, V)
)
del us, its, cols, cnt, dfc, col
summ.update(
    vocab_size=V,
    n_users_corpus=n_users,
    nnz=int(X.nnz),
    items_dropped_zero_df_after_user_drop=dropped_zero,
    items_with_df_lt3_after_user_drop=int((df < 3).sum()),
    events_in_chosen_histories=nev,
    missing_events=nmiss,
)
T["step1_corpus"] = time.time() - ts0
log("matrix", X.shape, X.nnz)
# ---------------- step 2: tf-idf + svd
ts0 = time.time()
idf = np.log1p(n_users / df).astype(np.float32)
X.data *= idf[X.indices]
X = normalize(X, norm="l2", axis=1, copy=False)
Uu, S, Vt = randomized_svd(X, n_components=64, n_iter=4, random_state=0)
log("singular values", S[:5].tolist(), S[-1])
summ["singular_values_first5"] = S[:5].tolist()
summ["singular_value_last"] = float(S[-1])
summ["singular_values_all"] = S.tolist()
F = (Vt.T * np.sqrt(S)[None, :]).astype(np.float32)
del X, Uu, Vt
nr = np.linalg.norm(F, axis=1)
summ["zero_norm_factor_rows"] = int((nr == 0).sum())
F /= np.maximum(nr, 1e-12)[:, None]
F = np.ascontiguousarray(F, dtype=np.float32)
np.save(f"{OD}/item_factors.npy", F)
np.save(f"{OD}/item_ids.npy", item_ids)
T["step2_svd"] = time.time() - ts0
log("saved factors", F.shape)
# ---------------- step 3: tables
ts0 = time.time()


def build(sp, out_path):
    hi = A(sp, "h_item")
    ci = A(sp, "c_item")
    n = len(nh[sp])
    R = int(co[sp][-1])
    out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float32, shape=(R, 4))
    FB = 5000
    ev_all = 0
    ev_ok = 0
    ev_voc = 0
    rows_voc = 0
    ar64 = np.arange(64)
    for fa in range(0, n, FB):
        fb = min(n, fa + FB)
        b = fb - fa
        nhh = nh[sp][fa:fb]
        idx = ho[sp][fa:fb, None] + ar64[None, :]
        vm = ar64[None, :] < nhh[:, None]
        idx = np.where(vm, idx, 0)
        it = np.asarray(hi[ho[sp][fa] : ho[sp][fb]])
        itv = np.where(
            vm, it[np.clip(idx - ho[sp][fa], 0, len(it) - 1)].astype(np.int64), 0
        )
        pos = np.clip(np.searchsorted(item_ids, itv), 0, V - 1)
        val = (itv > 0) & (item_ids[pos] == itv)
        ev_all += int(vm.sum())
        ev_ok += int(((itv > 0) & vm).sum())
        ev_voc += int(val.sum())
        Hf = F[pos] * val[:, :, None].astype(np.float32)  # (b,64,64)
        c64 = val.sum(1).astype(np.float32)
        c8 = val[:, :8].sum(1).astype(np.float32)
        mean = Hf.sum(1) / np.maximum(c64, 1)[:, None]
        mn = np.linalg.norm(mean, axis=1)
        mean = mean / np.maximum(mn, 1e-12)[:, None]
        Hp = np.empty((b, 64, 9), np.float32)
        Hp[:, :, :8] = Hf[:, :8, :].transpose(0, 2, 1)
        Hp[:, :, 8] = mean
        ra, rb = co[sp][fa], co[sp][fb]
        cit = np.asarray(ci[ra:rb]).astype(np.int64)
        cp = np.clip(np.searchsorted(item_ids, cit), 0, V - 1)
        cv = (cit > 0) & (item_ids[cp] == cit)
        rows_voc += int(cv.sum())
        Fc = F[cp]
        Fc[~cv] = 0
        Sx = np.empty((rb - ra, 9), np.float32)
        lo = co[sp][fa : fb + 1] - ra
        for i in range(b):
            if lo[i + 1] > lo[i]:
                np.matmul(Fc[lo[i] : lo[i + 1]], Hp[i], out=Sx[lo[i] : lo[i + 1]])
        rf = np.repeat(np.arange(b), nc[sp][fa:fb])
        blk = np.zeros((rb - ra, 4), np.float32)
        r64 = c64[rf]
        r8 = c8[rf]
        blk[:, 0] = r64
        blk[:, 2] = r8
        ok1 = cv & (r64 > 0)
        ok3 = cv & (r8 > 0)
        blk[:, 1] = np.where(ok1, np.clip(Sx[:, 8], -1, 1), 0)
        mx = np.where(val[:, :8][rf], Sx[:, :8], -np.inf).max(1)
        blk[:, 3] = np.where(ok3, np.clip(mx, -1, 1), 0)
        out[ra:rb] = blk
        if (fa // FB) % 50 == 0:
            log(sp, "feeds", fb, "/", n)
    out.flush()
    del out
    return dict(
        rows=R,
        rows_in_vocab=rows_voc,
        row_vocab_share=rows_voc / R,
        events_top64=ev_all,
        events_top64_nonmissing=ev_ok,
        events_top64_in_vocab=ev_voc,
        hist_vocab_share_of_all=ev_voc / max(ev_all, 1),
        hist_vocab_share_of_nonmissing=ev_voc / max(ev_ok, 1),
    )


for sp in SPL:
    p = f"{OD}/{sp}_c_k3.npy"
    assert not os.path.exists(p)
    summ[sp] = build(sp, p)
    log(sp, "built", json.dumps(summ[sp]))
T["step3_tables"] = time.time() - ts0
# ---------------- checks
ts0 = time.time()
for sp in SPL:
    a = np.load(f"{OD}/{sp}_c_k3.npy", mmap_mode="r")
    R = a.shape[0]
    sm = np.zeros(4)
    sq = np.zeros(4)
    mn = np.full(4, np.inf)
    mx = np.full(4, -np.inf)
    z0 = 0
    bad = 0
    for s in range(0, R, 20_000_000):
        b = np.asarray(a[s : s + 20_000_000])
        bad += (
            int((~np.isfinite(b)).sum())
            + int((b[:, [0, 2]] < 0).sum())
            + int((np.abs(b[:, [1, 3]]) > 1).sum())
        )
        b64 = b.astype(np.float64)
        sm += b64.sum(0)
        sq += (b64**2).sum(0)
        mn = np.minimum(mn, b.min(0))
        mx = np.maximum(mx, b.max(0))
        z0 += int((b[:, 0] == 0).sum())
    mean = sm / R
    std = np.sqrt(np.maximum(sq / R - mean**2, 0))
    summ[sp]["cols"] = [
        dict(mean=float(mean[j]), std=float(std[j]), min=float(mn[j]), max=float(mx[j]))
        for j in range(4)
    ]
    summ[sp]["share_col0_zero"] = z0 / R
    summ[sp]["invalid_values"] = bad
    log(sp, "stats", json.dumps(summ[sp]["cols"]), "col0==0", z0 / R, "invalid", bad)
# brute force
sp = "val"
tab = np.load(f"{OD}/val_c_k3.npy", mmap_mode="r")
hi = A(sp, "h_item")
ci = A(sp, "c_item")
rng = np.random.default_rng(0)
maxd = 0.0


def fac(x):
    p = int(np.searchsorted(item_ids, x))
    return F[p].astype(np.float64) if (x > 0 and p < V and item_ids[p] == x) else None


for i in rng.choice(len(nh[sp]), 200, replace=False):
    ev = [int(x) for x in hi[ho[sp][i] : ho[sp][i + 1]][:64]]
    fs = [fac(x) for x in ev]
    v64 = [f for f in fs if f is not None]
    v8 = [f for f in fs[:8] if f is not None]
    mean = np.mean(v64, 0) if v64 else None
    for r in range(co[sp][i], co[sp][i + 1]):
        fc = fac(int(ci[r]))
        e = [float(len(v64)), 0.0, float(len(v8)), 0.0]
        if fc is not None and v64:
            e[1] = float(fc @ mean / max(np.linalg.norm(mean), 1e-12))
        if fc is not None and v8:
            e[3] = max(float(fc @ f) for f in v8)
        maxd = max(
            maxd, float(np.abs(np.asarray(tab[r], np.float64) - np.array(e)).max())
        )
summ["bruteforce_max_abs_diff"] = maxd
log("bruteforce", maxd)
# quintiles
y = np.asarray(A("val", "c_y")).astype(np.float64)
tb = np.asarray(tab)
cit = np.asarray(ci).astype(np.int64)
cp = np.clip(np.searchsorted(item_ids, cit), 0, V - 1)
cv = (cit > 0) & (item_ids[cp] == cit)
summ["val_pos_rate_in_vocab"] = float(y[cv].mean())
summ["val_pos_rate_not_in_vocab"] = float(y[~cv].mean())
summ["val_pos_rate_all"] = float(y.mean())
q5 = {}
for col_, cc in ((1, 0), (3, 2)):
    mk = cv & (tb[:, cc] > 0)
    v = tb[mk, col_]
    yy = y[mk]
    ed = np.quantile(v, [0.2, 0.4, 0.6, 0.8])
    bb = np.searchsorted(ed, v, side="right")
    q5[f"col{col_}"] = dict(
        rows=int(mk.sum()),
        edges=ed.tolist(),
        pos_rate=[float(yy[bb == k].mean()) for k in range(5)],
    )
summ["val_quintiles"] = q5
log("quintiles", json.dumps(q5))
# neighbours
top = np.argsort(-df)[:5]
nn = []
for t in top:
    s_ = F @ F[t]
    s_[t] = -9
    ix = np.argsort(-s_)[:5]
    nn.append(
        dict(
            item=int(item_ids[t]),
            users=int(df[t]),
            nbr=[int(item_ids[j]) for j in ix],
            cos=[round(float(s_[j]), 3) for j in ix],
        )
    )
summ["neighbours"] = nn
log("neighbours", json.dumps(nn))
T["checks"] = time.time() - ts0
T["total"] = time.time() - t0
summ["runtime_s"] = T
json.dump(summ, open(f"{OD}/cf_build_1111.json", "w"), indent=1)
log("DONE", json.dumps(T))
