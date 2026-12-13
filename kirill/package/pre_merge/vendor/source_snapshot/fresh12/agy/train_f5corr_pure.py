import json, time, warnings
import numba as nb
import numpy as np, polars as pl, lightgbm as lgb
from pathlib import Path

warnings.filterwarnings("ignore")

t0 = time.time()
W = Path("work/fresh_1113")
D = W / "data"
O4 = Path("work/fresh4_1118/data")
AGY = Path("work/fresh12_1126/agy")
CACHE = AGY / "cache"
HV = Path("work/fresh12_1126/ranker/artifacts")


@nb.njit(cache=False)
def _world_feats_sorted(item, ts, f5):
    n = len(item)
    out = np.full((n, 19), np.nan, dtype=np.float32)
    i = 0
    while i < n:
        # Find end of this item
        it = item[i]
        j = i + 1
        while j < n and item[j] == it:
            j += 1
        # Compress equal (item, ts) into unique timestamps g_ts, g_f5, g_k, g_start, g_end
        m = 0
        p = i
        while p < j:
            m += 1
            t_cur = ts[p]
            p += 1
            while p < j and ts[p] == t_cur:
                p += 1
        g_ts = np.empty(m, dtype=np.int64)
        g_f5 = np.empty(m, dtype=np.float32)
        g_k = np.empty(m, dtype=np.int64)
        g_s = np.empty(m, dtype=np.int64)
        g_e = np.empty(m, dtype=np.int64)
        idx = 0
        p = i
        tot_k = 0
        while p < j:
            g_s[idx] = p
            t_cur = ts[p]
            g_ts[idx] = t_cur
            g_f5[idx] = f5[p]
            q = p + 1
            while q < j and ts[q] == t_cur:
                q += 1
            g_e[idx] = q
            g_k[idx] = q - p
            tot_k += q - p
            idx += 1
            p = q

        # Suffix max / min of f5
        fmax = np.empty(m, dtype=np.float32)
        fmin = np.empty(m, dtype=np.float32)
        fmax[m - 1] = g_f5[m - 1]
        fmin[m - 1] = g_f5[m - 1]
        for a in range(m - 2, -1, -1):
            v = g_f5[a]
            fmax[a] = v if v > fmax[a + 1] else fmax[a + 1]
            fmin[a] = v if v < fmin[a + 1] else fmin[a + 1]

        # Runs of constant f5
        n_runs = 1
        for a in range(1, m):
            if g_f5[a] != g_f5[a - 1]:
                n_runs += 1
        r_ts0 = np.empty(n_runs, dtype=np.int64)
        r_ts1 = np.empty(n_runs, dtype=np.int64)
        r_f5 = np.empty(n_runs, dtype=np.float32)
        g_run = np.empty(m, dtype=np.int64)
        r = 0
        r_ts0[0] = g_ts[0]
        r_ts1[0] = g_ts[0]
        r_f5[0] = g_f5[0]
        g_run[0] = 0
        for a in range(1, m):
            if g_f5[a] != g_f5[a - 1]:
                r += 1
                r_ts0[r] = g_ts[a]
                r_ts1[r] = g_ts[a]
                r_f5[r] = g_f5[a]
            else:
                r_ts1[r] = g_ts[a]
            g_run[a] = r

        ts_last = g_ts[m - 1]
        cum_k = 0
        for a in range(m):
            k = g_k[a]
            cum_k += k
            fv = g_f5[a]
            tv = g_ts[a]
            ri = g_run[a]
            # 19 features in exact f5corr.py order:
            # 0:d_next, 1:dt_next, 2:d_prev, 3:dt_prev, 4:d_next2, 5:d_fmax, 6:d_fmin,
            # 7:n_after, 8:n_before, 9:n_same_ts, 10:span_after,
            # 11:d_nextrun, 12:dt_nextrun, 13:d_nextrun2, 14:dt_nextrun2, 15:d_prevrun,
            # 16:run_age, 17:run_left, 18:rel_nextrun
            f0 = (g_f5[a + 1] - fv) if a + 1 < m else np.nan
            f1 = float(g_ts[a + 1] - tv) if a + 1 < m else np.nan
            f2 = (fv - g_f5[a - 1]) if a > 0 else np.nan
            f3 = float(tv - g_ts[a - 1]) if a > 0 else np.nan
            f4 = (g_f5[a + 2] - fv) if a + 2 < m else np.nan
            f5_ = fmax[a] - fv
            f6 = fmin[a] - fv
            f7 = float(tot_k - cum_k)
            f8 = float(cum_k - k)
            f9 = float(k)
            f10 = float(ts_last - tv)
            f11 = (r_f5[ri + 1] - fv) if ri + 1 < n_runs else np.nan
            f12 = float(r_ts0[ri + 1] - tv) if ri + 1 < n_runs else np.nan
            f13 = (r_f5[ri + 2] - fv) if ri + 2 < n_runs else np.nan
            f14 = float(r_ts0[ri + 2] - tv) if ri + 2 < n_runs else np.nan
            f15 = (fv - r_f5[ri - 1]) if ri > 0 else np.nan
            f16 = float(tv - r_ts0[ri])
            f17 = float(r_ts1[ri] - tv)
            f18 = ((r_f5[ri + 1] - fv) / (fv + 0.02)) if ri + 1 < n_runs else np.nan
            for u in range(g_s[a], g_e[a]):
                out[u, 0] = f0
                out[u, 1] = f1
                out[u, 2] = f2
                out[u, 3] = f3
                out[u, 4] = f4
                out[u, 5] = f5_
                out[u, 6] = f6
                out[u, 7] = f7
                out[u, 8] = f8
                out[u, 9] = f9
                out[u, 10] = f10
                out[u, 11] = f11
                out[u, 12] = f12
                out[u, 13] = f13
                out[u, 14] = f14
                out[u, 15] = f15
                out[u, 16] = f16
                out[u, 17] = f17
                out[u, 18] = f18
        i = j
    return out


def world_feats_fast(item, ts, f5):
    ord_idx = np.lexsort((ts.astype(np.int64), item.astype(np.int64)))
    res_sorted = _world_feats_sorted(
        item[ord_idx].astype(np.int64),
        ts[ord_idx].astype(np.int64),
        f5[ord_idx].astype(np.float32),
    )
    out = np.empty_like(res_sorted)
    out[ord_idx] = res_sorted
    return out


def fz(s, fx):
    M = np.bincount(fx)
    st = np.r_[0, np.cumsum(M)[:-1]]
    mu = np.add.reduceat(s, st) / M
    d = s - mu[fx]
    sd = np.sqrt(np.add.reduceat(d * d, st) / M)
    return d / (sd[fx] + 1e-9)


names = json.loads((D / "feat/val_v1_names.json").read_text())
cf5, cf4, cM = names.index("f5"), names.index("f4"), names.index("M")

# Sanity check world_feats_fast against precomputed val_f5corrx_raw.npy!
Kv = np.load(D / "feat/val_v1_K.npy")
Xv = np.load(D / "feat/val_v1_X.npy", mmap_mode="r")
ts_val = np.load(D / "val/ts.npy")[Kv[:, 0]]
f5v = np.asarray(Xv[:, cf5])
Kt = np.load(D / "feat/test_v1_K.npy")
Xt = np.load(D / "feat/test_v1_X.npy", mmap_mode="r")
ts_tst = np.load(D / "test/ts.npy")[Kt[:, 0]]
f5t = np.asarray(Xt[:, cf5])

Fv_ref = np.load(O4 / "feat/val_f5corrx_raw.npy")
Fv_chk = world_feats_fast(
    np.concatenate([Kv[:, 1], Kt[:, 1]]),
    np.concatenate([ts_val, ts_tst]),
    np.concatenate([f5v, f5t]),
)[: len(Kv)]
diff = np.nanmax(np.abs(np.nan_to_num(Fv_chk) - np.nan_to_num(Fv_ref)))
nan_match = (np.isnan(Fv_chk) == np.isnan(Fv_ref)).mean()
print(
    f"world_feats_fast parity vs val_f5corrx_raw: max_diff={diff:.2e}, nan_match={nan_match:.6f} ({time.time() - t0:.1f}s)",
    flush=True,
)
assert (
    np.nanmean(np.abs(np.nan_to_num(Fv_chk) - np.nan_to_num(Fv_ref))) < 1e-5
    and nan_match > 0.99999
), "parity failed!"


def ctx_pure(f5, f4, ts):
    return np.column_stack([f5, f4, ((ts + 10800) % 86400) / 3600.0]).astype(np.float32)


Ktr = np.load(D / "feat/tr400_v1_K.npy")
Xtr = np.load(D / "feat/tr400_v1_X.npy", mmap_mode="r")
tsT = np.load(D / "train/ts.npy")
Pn = np.load(D / "feat/tr400_nn_full_c.npy").astype(np.float64)
zb_all = fz(Pn[:, 0] + 0.25 * Pn[:, 1], Ktr[:, 0])

dens = len(np.load(D / "test/ts.npy")) / 4.0
uf = np.unique(Ktr[:, 0])
dd = (tsT[uf].astype(np.int64) + 3 * 3600) // 86400
blk = (dd - dd.min()) // 4
rg = np.random.default_rng(7)
wid = np.full(len(uf), -1)
nx = 0
for bb in np.unique(blk):
    i = np.flatnonzero(blk == bb)
    nd = len(np.unique(dd[i]))
    k = max(1, int(round(len(i) / (dens * nd))))
    wid[i] = nx + rg.permutation(len(i)) % k
    nx += k
rw = wid[np.searchsorted(uf, Ktr[:, 0])]

XS, YS, FS, ZS, NX = [], [], [], [], []
for wi in range(nx):
    rows = np.flatnonzero(rw == wi)
    f5 = np.asarray(Xtr[rows, cf5])
    ts = tsT[Ktr[rows, 0]]
    F = world_feats_fast(Ktr[rows, 1], ts, f5)
    NX.append((~np.isnan(F[:, 0])).mean())
    XS.append(np.concatenate([F, ctx_pure(f5, np.asarray(Xtr[rows, cf4]), ts)], 1))
    YS.append(Ktr[rows, 2].astype(np.float32))
    FS.append(Ktr[rows, 0])
    ZS.append(zb_all[rows])
print(
    f"built {nx} worlds in {time.time() - t0:.1f}s, cov={np.mean(NX):.3f}", flush=True
)

X = np.concatenate(XS)
y = np.concatenate(YS)
f = np.concatenate(FS)
z = np.concatenate(ZS)
del XS
o = np.argsort(f, kind="stable")
X = X[o]
y = y[o]
f = f[o]
z = z[o]
grp = np.unique(f, return_counts=True)[1]

P = dict(
    objective="lambdarank",
    learning_rate=0.05,
    num_leaves=31,
    min_data_in_leaf=300,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=10,
    num_threads=8,
    verbose=-1,
    lambdarank_truncation_level=300,
    max_bin=127,
)
m_p10 = lgb.train(P, lgb.Dataset(X, y, group=grp, init_score=1.0 * z), 300)
m_p10.save_model(str(AGY / "f5corr_pure_sc10.txt"))
print(f"trained pure_sc10 in {time.time() - t0:.1f}s", flush=True)

fnames = [
    "d_next",
    "dt_next",
    "d_prev",
    "dt_prev",
    "d_next2",
    "d_fmax",
    "d_fmin",
    "n_after",
    "n_before",
    "n_same_ts",
    "span_after",
    "d_nextrun",
    "dt_nextrun",
    "d_nextrun2",
    "dt_nextrun2",
    "d_prevrun",
    "run_age",
    "run_left",
    "rel_nextrun",
    "f5",
    "f4",
    "hour",
]
gains = m_p10.feature_importance("gain")
for idx in np.argsort(-gains)[:10]:
    print(
        f"  gain {fnames[idx]:14s}: {100 * gains[idx] / gains.sum():5.2f}%", flush=True
    )

# Evaluate inside c28 on val (val∪test world)
sizes = np.load(D / "val/M.npy").astype(np.int64)
starts = np.cumsum(sizes) - sizes
feed_idx = np.repeat(np.arange(len(sizes)), sizes)
feed_ids = np.repeat(np.load(D / "val/feed_id.npy").astype(np.int32), sizes)
item_ids = np.load(D / "val/c_item_id.npy").astype(np.int32)
target = np.load(D / "val/c_target.npy").astype(np.float64)
clean = np.load(D / "feat/val_clean_feed_mask.npy").astype(bool)
ts_feed = np.load(D / "val/ts.npy").astype(np.int64)
day_msk = (ts_feed + 3 * 3600) // 86400
d2 = day_msk > day_msk.min() + 1
d1, d2m = clean & ~d2, clean & d2


def z_feed(x):
    m = np.add.reduceat(x, starts) / sizes
    s = np.sqrt(np.add.reduceat((x - m[feed_idx]) ** 2, starts) / sizes)
    return (x - m[feed_idx]) / np.maximum(s[feed_idx], 1e-8)


def fast_rk(x):
    out = np.empty(len(x), np.float64)
    for st, sz in zip(starts, sizes):
        sl = x[st : st + sz]
        out[st : st + sz] = np.searchsorted(np.sort(sl), sl, side="left")
    return out


disc = 1.0 / np.log2(np.arange(len(target)) - np.repeat(starts, sizes) + 2.0)


def dcg(key):
    order = np.lexsort((-key, feed_idx))
    return np.bincount(
        feed_idx, (2.0 ** target[order] - 1.0) * disc, minlength=len(sizes)
    )


ideal = dcg(target)


def ndcg(sc):
    return np.divide(dcg(sc), ideal, out=np.full(len(sizes), np.nan), where=ideal > 0)


vb = np.load(CACHE / "val_layer_base.npy")
va = np.load(CACHE / "val_layer_adjustment.npy")
vl = np.load(CACHE / "val_layer_lift.npy")
vm = np.load(CACHE / "val_mine.npy")
vn = np.load(CACHE / "val_networks.npy")
vg = np.load(CACHE / "val_g13.npy")
flat = HV / "data/flat/val"
feeds = pl.read_parquet(flat / "feeds.parquet", columns=["fidx", "feed_id"]).sort(
    "fidx"
)
hv_df = pl.DataFrame(
    {
        "feed_id": feeds["feed_id"]
        .to_numpy()[np.load(flat / "cand_fidx.npy")]
        .astype(np.int32),
        "item_id": np.load(flat / "cand_item_id.npy").astype(np.int32),
    }
).with_row_index("h")
idx_map = (
    pl.DataFrame({"feed_id": feed_ids, "item_id": item_ids})
    .with_row_index("r")
    .join(hv_df, on=["feed_id", "item_id"], how="left")
    .sort("r")["h"]
    .to_numpy()
)
pp4 = z_feed(
    sum(
        z_feed(
            np.load(HV / f"runs/predictions/nn_{m}_n2cpv3s3_val_oof.npy").astype(
                np.float64
            )[idx_map]
        )
        for m in ["p_noenc_s951", "p_noenc_s952", "p4_noenc_s993", "p4_noenc_s994"]
    )
)
za125 = z_feed(fast_rk(vb + 1.25 * (va + vl)))

X_v_pure = np.concatenate([Fv_ref, ctx_pure(f5v, np.asarray(Xv[:, cf4]), ts_val)], 1)
X_v_old = np.concatenate(
    [
        Fv_ref,
        np.column_stack(
            [
                f5v,
                np.asarray(Xv[:, cf4]),
                np.log(np.asarray(Xv[:, cM])),
                vm,
                ((ts_val + 10800) % 86400) / 3600.0,
            ]
        ).astype(np.float32),
    ],
    1,
)
c_old = lgb.Booster(model_file=str(D / "f5corr_model.txt")).predict(
    X_v_old, num_threads=8
)
c_pure = m_p10.predict(X_v_pure, num_threads=8)
np.save(CACHE / "val_f5corr_pure.npy", c_pure.astype(np.float64))


def fstd(x):
    m = np.add.reduceat(x, starts) / sizes
    return np.sqrt(np.add.reduceat((x - m[feed_idx]) ** 2, starts) / sizes).mean()


print(
    f"\nval_pure: mean={c_pure.mean():+.4f} std={c_pure.std():.4f} fstd={fstd(c_pure):.4f} (0.538*old fstd={fstd(0.538 * c_old):.4f}) | corr(zm)={np.corrcoef(c_pure, vm)[0, 1]:+.4f} corr(adj+lft)={np.corrcoef(c_pure, va + vl)[0, 1]:+.4f}",
    flush=True,
)

base = za125 + vm
means = np.add.reduceat(base, starts) / sizes
spread = np.sqrt(np.add.reduceat((base - means[feed_idx]) ** 2, starts) / sizes)


def score_c28(corr, lam):
    return (
        z_feed(za125 + (vm + lam * corr) + 0.04 * spread[feed_idx] * vn)
        + 0.18 * vg
        + 0.17 * pp4
    )


ref = ndcg(score_c28(c_old, 0.538))
print(
    f"=== F5CORR_PURE INSIDE C28 ON VAL (ref = 0.538*old: {ref[clean].mean():.5f}) ===",
    flush=True,
)
for lam in [0.0, 0.4, 0.538, 0.7, 0.85, 1.0, 1.25]:
    g = ndcg(score_c28(c_pure, lam)) - ref
    print(
        f"  pure lam={lam:5.3f} (fstd={fstd(lam * c_pure):.4f}) | cln={g[clean].mean():+.5f}±{g[clean].std() / np.sqrt(clean.sum()):.5f} | d1={g[d1].mean():+.5f} d2={g[d2m].mean():+.5f}",
        flush=True,
    )

Ft = world_feats_fast(Kt[:, 1], ts_tst, f5t)
X_t_pure = np.concatenate([Ft, ctx_pure(f5t, np.asarray(Xt[:, cf4]), ts_tst)], 1)
c_t_pure = m_p10.predict(X_t_pure, num_threads=8)
np.save(CACHE / "test_f5corr_pure.npy", c_t_pure.astype(np.float64))
ta = np.load(CACHE / "test_layer_adjustment.npy")
tl = np.load(CACHE / "test_layer_lift.npy")
zm_t = np.load(CACHE / "test_z_mine.npy")
nf = ~np.load(CACHE / "test_future.npy")
print(
    f"test_pure: mean={c_t_pure[nf].mean():+.4f} std={c_t_pure[nf].std():.4f} | corr(zm)={np.corrcoef(c_t_pure[nf], zm_t[nf])[0, 1]:+.4f} corr(adj+lft)={np.corrcoef(c_t_pure[nf], (ta + tl)[nf])[0, 1]:+.4f} in {time.time() - t0:.1f}s",
    flush=True,
)
print("TRAIN_F5CORR_PURE_DONE", flush=True)
