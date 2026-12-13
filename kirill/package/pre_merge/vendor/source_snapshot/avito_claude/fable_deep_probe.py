import numpy as np, json, time, sys, datetime as dt

sys.path.insert(0, "work/avito_claude")
from train_nn import Split, ndcg_feed

RUNS = "work/avito_claude/runs"
MSK = 3 * 3600
va = Split("val", stats=True)
te = Split("test", stats=True)
out = {}
t0 = time.time()


def frank(sp, s):
    n = len(sp)
    co = sp.c_off
    r = np.empty(len(s))
    for i in range(n):
        a, b = co[i], co[i + 1]
        x = s[a:b].astype(np.float64)
        z = (x - x.mean()) / (x.std() + 1e-9)
        r[a:b] = x.argsort(kind="stable").argsort() / max(b - a - 1, 1) + 1e-7 * z
    return r


def ld(sp, split, name):
    return frank(sp, np.load(f"{RUNS}/{name}/{split}_scores.npy"))


def lines_for(sp, split):
    return {
        "lag": (ld(sp, split, "ftval_lagc2_s0") + ld(sp, split, "ftval_lagc2_s1")) / 2,
        "main": (ld(sp, split, "ftval_t4c4_s0") + ld(sp, split, "ftval_t4c4_s1")) / 2,
        "s102": ld(sp, split, "seed102_lag/snapshots/c3"),
        "ssl": (
            ld(sp, split, "ftval_sslc1_lr1e-5_s0")
            + ld(sp, split, "ftval_sslc1_lr1e-5_s1")
        )
        / 2,
    }


LV = lines_for(va, "val")
LT = lines_for(te, "test")
base_v = (LV["lag"] * 2 + LV["main"] * 2 + LV["s102"] * 2) / 6
base_t = (LT["lag"] * 2 + LT["main"] * 2 + LT["s102"] * 2) / 6
n = len(va)
co = va.c_off
y = np.asarray(va.a["c_y"]).astype(np.float64)


def nd(s):
    return np.array(
        [ndcg_feed(s[co[i] : co[i + 1]], y[co[i] : co[i + 1]]) for i in range(n)]
    )


nb = nd(base_v)
ndl = {k: nd(v) for k, v in LV.items()}
# случайный NDCG на ленту (ожидание по 30 перестановкам)
rng = np.random.default_rng(0)
rnd = np.array(
    [
        np.mean(
            [
                ndcg_feed(rng.random(co[i + 1] - co[i]), y[co[i] : co[i + 1]])
                for _ in range(30)
            ]
        )
        for i in range(n)
    ]
)


def feats(sp):
    ts = np.asarray(sp.a["timestamp"]).astype(np.int64)
    fid = np.repeat(np.arange(len(sp)), sp.n_cand)
    st = np.asarray(sp.st)
    nc = sp.n_cand.astype(float)
    F = {
        "hour": ((ts + MSK) % 86400) // 3600,
        "day": (ts + MSK) // 86400,
        "ncand": nc,
        "nhist": sp.n_hist.astype(float),
        "cold": np.bincount(fid, weights=(st[:, 0] == 0), minlength=len(sp)) / nc,
        "hu0": np.bincount(fid, weights=(st[:, 16] == 0), minlength=len(sp)) / nc,
        "uid0": (np.asarray(sp.a["user_id"]) == 0).astype(float),
        "cf1": np.bincount(
            fid, weights=np.asarray(sp.a["c_f"][:, 0]).astype(float), minlength=len(sp)
        )
        / nc,
        "cf3": np.bincount(
            fid, weights=np.asarray(sp.a["c_f"][:, 2]).astype(float), minlength=len(sp)
        )
        / nc,
        "cmiss": np.bincount(
            fid, weights=np.asarray(sp.a["c_emb"]) < 0, minlength=len(sp)
        )
        / nc,
        "ts": ts,
    }
    return F


FV = feats(va)
FT = feats(te)
npos = np.add.reduceat(y, co[:-1])
FV["npos"] = npos
# 1. четверти val по времени: состав и NDCG
q = np.quantile(FV["ts"], [0.25, 0.5, 0.75])
qi = np.searchsorted(q, FV["ts"], side="right")


def grp(mask, name):
    d = {
        "feeds": int(mask.sum()),
        "ndcg_base": round(float(nb[mask].mean()), 4),
        "ndcg_random": round(float(rnd[mask].mean()), 4),
        "lift": round(float(nb[mask].mean() / rnd[mask].mean()), 3),
        "ncand_med": float(np.median(FV["ncand"][mask])),
        "ncand_mean": round(float(FV["ncand"][mask].mean()), 1),
        "nhist_med": float(np.median(FV["nhist"][mask])),
        "cold": round(float(FV["cold"][mask].mean()), 3),
        "hu0": round(float(FV["hu0"][mask].mean()), 3),
        "uid0": round(float(FV["uid0"][mask].mean()), 3),
        "npos_mean": round(float(npos[mask].mean()), 3),
        "hour_mean": round(float(FV["hour"][mask].mean()), 2),
        "ssl_minus_lag": round(float((ndl["ssl"] - ndl["lag"])[mask].mean()), 5),
    }
    out.setdefault(name, {})
    return d


for k in range(4):
    m = qi == k
    out.setdefault("val_quarters", {})[f"q{k + 1}"] = grp(m, "x")
    out["val_quarters"][f"q{k + 1}"]["t_start"] = dt.datetime.utcfromtimestamp(
        int(FV["ts"][m].min()) + MSK
    ).strftime("%a %H:%M")
    out["val_quarters"][f"q{k + 1}"]["t_end"] = dt.datetime.utcfromtimestamp(
        int(FV["ts"][m].max()) + MSK
    ).strftime("%a %H:%M")
# по часам (val) и по дням
for h in range(0, 24, 2):
    m = (FV["hour"] >= h) & (FV["hour"] < h + 2)
    if m.sum() > 100:
        out.setdefault("val_by_hour", {})[f"{h:02d}-{h + 2:02d}"] = grp(m, "x")
for d in np.unique(FV["day"]):
    m = FV["day"] == d
    if m.sum() > 100:
        out.setdefault("val_by_day", {})[
            dt.datetime.utcfromtimestamp(int(d) * 86400).strftime("%a")
        ] = grp(m, "x")
# по длине ленты: lift
for lo, hi in ((5, 20), (21, 50), (51, 100), (101, 200), (201, 400)):
    m = (FV["ncand"] >= lo) & (FV["ncand"] <= hi)
    out.setdefault("val_by_len", {})[f"{lo}-{hi}"] = grp(m, "x")
# 2. test: состав public / private и по часам
pb = np.sort(FT["ts"])[int(0.3 * len(te))]
pub = FT["ts"] < pb


def tgrp(m):
    return {
        "feeds": int(m.sum()),
        "ncand_med": float(np.median(FT["ncand"][m])),
        "ncand_mean": round(float(FT["ncand"][m].mean()), 1),
        "nhist_med": float(np.median(FT["nhist"][m])),
        "cold": round(float(FT["cold"][m].mean()), 3),
        "hu0": round(float(FT["hu0"][m].mean()), 3),
        "uid0": round(float(FT["uid0"][m].mean()), 3),
        "hour_mean": round(float(FT["hour"][m].mean()), 2),
        "cf1": round(float(FT["cf1"][m].mean()), 3),
        "cmiss": round(float(FT["cmiss"][m].mean()), 3),
    }


out["test_public"] = tgrp(pub)
out["test_private"] = tgrp(~pub)
out["val_all"] = {
    **tgrp.__globals__["grp"](np.ones(n, bool), "x"),
    "cf1": round(float(FV["cf1"].mean()), 3),
    "cmiss": round(float(FV["cmiss"].mean()), 3),
}
for h in range(0, 24, 2):
    m = (FT["hour"] >= h) & (FT["hour"] < h + 2)
    if m.sum() > 100:
        out.setdefault("test_by_hour", {})[f"{h:02d}-{h + 2:02d}"] = {
            **tgrp(m),
            "public_share": round(float(pub[m].mean()), 3),
        }
# 3. перевзвешивание val под public и под private: классификатор на признаках состава (без времени)
from sklearn.ensemble import HistGradientBoostingClassifier

cols = ["ncand", "nhist", "cold", "hu0", "uid0", "cf1", "cf3", "cmiss"]
Xv = np.stack([FV[c] for c in cols], 1)
Xt = np.stack([FT[c] for c in cols], 1)


def iw(mask_t, label):
    X = np.vstack([Xv, Xt[mask_t]])
    Y = np.r_[np.zeros(n), np.ones(int(mask_t.sum()))]
    # честно: OOF по двум половинам случайно
    p = np.zeros(n)
    idx = rng.permutation(n)
    A = np.zeros(n, bool)
    A[idx[: n // 2]] = True
    for fit in (A, ~A):
        Xf = np.vstack([Xv[fit], Xt[mask_t]])
        Yf = np.r_[np.zeros(int(fit.sum())), np.ones(int(mask_t.sum()))]
        clf = HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200
        ).fit(Xf, Yf)
        p[~fit] = clf.predict_proba(Xv[~fit])[:, 1]
    w = p / (1 - p + 1e-9) * (n / mask_t.sum())
    w = np.clip(w, 0, 20)
    w /= w.mean()
    from sklearn.metrics import roc_auc_score

    r = {
        "ess": round(float(w.sum() ** 2 / (w**2).sum()), 0),
        "base_plain": round(float(nb.mean()), 5),
        "base_iw": round(float((nb * w).sum() / w.sum()), 5),
        "random_iw": round(float((rnd * w).sum() / w.sum()), 5),
    }
    for k in ("lag", "main", "s102", "ssl"):
        r[f"{k}_iw"] = round(float((ndl[k] * w).sum() / w.sum()), 5)
        r[f"{k}_plain"] = round(float(ndl[k].mean()), 5)
    pair = nd((base_v * 6 + LV["ssl"] * 2) / 8)
    r["base+ssl2_plain"] = round(float(pair.mean()), 5)
    r["base+ssl2_iw"] = round(float((pair * w).sum() / w.sum()), 5)
    rep = nd((LV["lag"] * 2 + LV["main"] * 2 + LV["ssl"] * 2) / 6)
    r["ssl_replaces_s102_plain"] = round(float(rep.mean()), 5)
    r["ssl_replaces_s102_iw"] = round(float((rep * w).sum() / w.sum()), 5)
    out[label] = r
    print(label, r, flush=True)


iw(pub, "iw_public")
iw(~pub, "iw_private")


# 4. расхождение линий на test против val (без меток): Спирмен по лентам
def agree(sp, A, B):
    r = np.empty(len(sp))
    for i in range(len(sp)):
        a, b = sp.c_off[i], sp.c_off[i + 1]
        r[i] = np.corrcoef(A[a:b], B[a:b])[0, 1] if b - a > 2 else 1
    return r


for a, b in (("ssl", "lag"), ("ssl", "main"), ("lag", "main"), ("s102", "lag")):
    av = agree(va, LV[a], LV[b])
    at = agree(te, LT[a], LT[b])
    out.setdefault("line_agreement", {})[f"{a}-{b}"] = {
        "val": round(float(av.mean()), 4),
        "test_public": round(float(at[pub].mean()), 4),
        "test_private": round(float(at[~pub].mean()), 4),
        "val_cold_q4": round(
            float(av[FV["cold"] > np.quantile(FV["cold"], 0.75)].mean()), 4
        ),
        "test_cold_q4": round(
            float(at[FT["cold"] > np.quantile(FT["cold"], 0.75)].mean()), 4
        ),
    }


# top-1 согласие
def top1(sp, A, B):
    return np.array(
        [
            np.argmax(A[sp.c_off[i] : sp.c_off[i + 1]])
            == np.argmax(B[sp.c_off[i] : sp.c_off[i + 1]])
            for i in range(len(sp))
        ]
    )


out["top1_agree_ssl_lag"] = {
    "val": float(top1(va, LV["ssl"], LV["lag"]).mean()),
    "test": float(top1(te, LT["ssl"], LT["lag"]).mean()),
}
# 5. промахи у верха: позитив на месте 2-5, кто стоит первым
cat = np.asarray(va.a["c_cat"])
st = np.asarray(va.st)
cf = np.asarray(va.a["c_f"]).astype(float)
hit1 = 0
near = []
for i in range(n):
    a, b = co[i], co[i + 1]
    s = base_v[a:b]
    yy = y[a:b]
    o = np.argsort(-s)
    if yy[o[0]] > 0:
        hit1 += 1
        continue
    pr = np.flatnonzero(yy[o] > 0)
    if len(pr) and pr[0] <= 4:
        p = o[pr[0]]
        q0 = o[0]
        near.append(
            [
                cat[a + p] == cat[a + q0],
                st[a + p, 0] == 0,
                st[a + q0, 0] == 0,
                st[a + p, 16] == 0,
                st[a + q0, 16] == 0,
                cf[a + p, 0] - cf[a + q0, 0],
                cf[a + p, 2] - cf[a + q0, 2],
                np.log1p(st[a + p, 0]) - np.log1p(st[a + q0, 0]),
                np.log1p(st[a + p, 16]) - np.log1p(st[a + q0, 16]),
                b - a,
            ]
        )
near = np.array(near, float)
out["top_misses"] = {
    "hit@1_share": hit1 / n,
    "pos_at_2_5_share": len(near) / n,
    "same_cat_as_top1": float(near[:, 0].mean()),
    "pos_cold": float(near[:, 1].mean()),
    "top1neg_cold": float(near[:, 2].mean()),
    "pos_hu0": float(near[:, 3].mean()),
    "top1neg_hu0": float(near[:, 4].mean()),
    "f1_pos_minus_top1": float(near[:, 5].mean()),
    "f3_pos_minus_top1": float(near[:, 6].mean()),
    "logcand_pos_minus_top1": float(near[:, 7].mean()),
    "loghu_pos_minus_top1": float(near[:, 8].mean()),
    "ncand_mean": float(near[:, 9].mean()),
}
out["val_cold_share_all"] = float(FV["cold"].mean())
out["sec"] = time.time() - t0
json.dump(out, open("logs/fable_deep_probe.json", "w"), indent=1)
print(json.dumps(out, indent=1))
