import numpy as np, json, time, sys

sys.path.insert(0, "work/avito_claude")
from train_nn import Split, ndcg_feed

RUNS = "work/avito_claude/runs"
PACK = "work/tmp/avito_claude/packed"
va = Split("val", stats=True)
out = {}
t0 = time.time()
n = len(va)
co = va.c_off
y = np.asarray(va.a["c_y"]).astype(np.float64)
ts = np.asarray(va.a["timestamp"])


def frank(s):
    r = np.empty(len(s))
    for i in range(n):
        a, b = co[i], co[i + 1]
        x = s[a:b].astype(np.float64)
        z = (x - x.mean()) / (x.std() + 1e-9)
        r[a:b] = x.argsort(kind="stable").argsort() / max(b - a - 1, 1) + 1e-7 * z
    return r


def nd(s):
    return np.array(
        [ndcg_feed(s[co[i] : co[i + 1]], y[co[i] : co[i + 1]]) for i in range(n)]
    )


def ld(name):
    return frank(np.load(f"{RUNS}/{name}/val_scores.npy"))


lines = {
    "lag": (ld("ftval_lagc2_s0") + ld("ftval_lagc2_s1")) / 2,
    "main": (ld("ftval_t4c4_s0") + ld("ftval_t4c4_s1")) / 2,
    "s102": ld("seed102_lag/snapshots/c3"),
    "ssl": (ld("ftval_sslc1_lr1e-5_s0") + ld("ftval_sslc1_lr1e-5_s1")) / 2,
}
base = (lines["lag"] * 2 + lines["main"] * 2 + lines["s102"] * 2) / 6
nb = nd(base)
out["base_val_all"] = float(nb.mean())
half = ts < np.median(ts)


def crossfit(feat, ws, name, base=base):
    """add w*feat, w chosen on one half, evaluated on the other; returns oof gain"""
    res = {}
    gain = 0.0
    for fit, ev in ((half, ~half), (~half, half)):
        best = None
        for w in ws:
            v = nd(base + w * feat)[fit].mean()
            if best is None or v > best[0]:
                best = (v, w)
        g = nd(base + best[1] * feat)[ev].mean() - nb[ev].mean()
        gain += g / 2
        res[f"w_fit{'A' if fit is half else 'B'}"] = best[1]
        res[f"gain_ev"] = res.get("gain_ev", []) + [round(float(g), 5)]
    res["oof_gain"] = round(float(gain), 5)
    out[name] = res
    print(name, res, flush=True)


# D. транс�дуктивная популярность по модели: средний ранг того же объявления в других лентах val (по base)
item = np.asarray(va.a["c_item"]).astype(np.int64)
fid = np.repeat(np.arange(n), va.n_cand)
u, inv, cnt = np.unique(item, return_inverse=True, return_counts=True)
sumr = np.bincount(inv, weights=base)
other_n = cnt[inv] - 1
mean_other = np.where(other_n > 0, (sumr[inv] - base) / np.maximum(other_n, 1), 0.5)
feat = np.where(other_n > 0, mean_other - 0.5, 0.0)
out["D_coverage_other_feeds"] = float((other_n > 0).mean())
crossfit(feat, [0.02, 0.05, 0.1, 0.2, 0.3, 0.5], "D_model_pop_other_feeds")
crossfit(
    feat * (other_n >= 3),
    [0.02, 0.05, 0.1, 0.2, 0.3, 0.5],
    "D_model_pop_other_feeds_ge3",
)


# D2: и средний ранг по другим лентам, центрированный внутри ленты
def center(x):
    r = np.empty_like(x)
    for i in range(n):
        a, b = co[i], co[i + 1]
        r[a:b] = x[a:b] - x[a:b].mean()
    return r


crossfit(center(feat), [0.02, 0.05, 0.1, 0.2, 0.3, 0.5], "D_model_pop_centered")
# E. поправка по категории: log(доля контактов категории / общая), оценена на другой половине
cat = np.asarray(va.a["c_cat"]).astype(np.int64)
rowhalf = half[fid]
for fit_name, fit in (("A", half), ("B", ~half)):
    m = fit[fid]
    rate = np.bincount(cat[m], weights=y[m], minlength=64) / np.maximum(
        np.bincount(cat[m], minlength=64), 1
    )
    out[f"E_cat_rate_{fit_name}"] = [round(float(v), 4) for v in rate[:40]]
# cross-fit: feature built from the *other* half's rates
rateA = np.bincount(cat[half[fid]], weights=y[half[fid]], minlength=64) / np.maximum(
    np.bincount(cat[half[fid]], minlength=64), 1
)
rateB = np.bincount(cat[~half[fid]], weights=y[~half[fid]], minlength=64) / np.maximum(
    np.bincount(cat[~half[fid]], minlength=64), 1
)
g = y.mean()
lrA = np.log((rateA + 1e-3) / (g + 1e-3))
lrB = np.log((rateB + 1e-3) / (g + 1e-3))
feat = np.where(half[fid], lrB[cat], lrA[cat])  # для лент половины A - ставки из B
crossfit(center(feat), [0.01, 0.02, 0.05, 0.1, 0.2], "E_category_offset")
# F. комплементарность линий по лентам и гейт
nds = {k: nd(v) for k, v in lines.items()}
out["F_line_val"] = {k: float(v.mean()) for k, v in nds.items()}
stack = np.stack([nds[k] for k in lines], 1)
out["F_oracle_best_line"] = float(stack.max(1).mean())
pair = nd((lines["lag"] + lines["ssl"]) / 2)
out["F_lag_ssl_pair"] = float(pair.mean())
out["F_oracle_base_vs_sslpair"] = float(np.maximum(nb, pair).mean())
# gate features per feed
ncand = va.n_cand.astype(float)
nhist = va.n_hist.astype(float)
st = np.asarray(va.st)
cold = np.bincount(fid, weights=(st[:, 0] == 0), minlength=n) / ncand
hist_users0 = np.bincount(fid, weights=(st[:, 16] == 0), minlength=n) / ncand
uid0 = (np.asarray(va.a["user_id"]) == 0).astype(float)
ncat = np.array([len(np.unique(cat[co[i] : co[i + 1]])) for i in range(n)])


def ent(s):
    e = np.empty(n)
    for i in range(n):
        x = s[co[i] : co[i + 1]]
        p = np.exp((x - x.max()) * 8)
        p /= p.sum()
        e[i] = -(p * np.log(p + 1e-12)).sum() / np.log(len(x))
    return e


def agree(a, b):
    r = np.empty(n)
    for i in range(n):
        xa = a[co[i] : co[i + 1]]
        xb = b[co[i] : co[i + 1]]
        r[i] = np.corrcoef(xa, xb)[0, 1] if len(xa) > 2 else 1
    return r


X = np.stack(
    [
        np.log1p(ncand),
        np.log1p(nhist),
        cold,
        hist_users0,
        uid0,
        ncat / ncand,
        ent(lines["ssl"]),
        ent(lines["lag"]),
        agree(lines["ssl"], lines["lag"]),
        agree(lines["ssl"], lines["main"]),
    ],
    1,
)
# target: ssl - base per-feed ndcg difference; gate weight w(x) in [0,4] via regression on half, eval other half
target = nd((base * 6 + lines["ssl"] * 1) / 7) - nb  # gain of adding ssl x1
try:
    import lightgbm as lgb

    gain = 0
    for fit, ev in ((half, ~half), (~half, half)):
        m = lgb.LGBMRegressor(
            n_estimators=200,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=100,
            subsample=0.8,
            colsample_bytree=0.8,
            verbose=-1,
        ).fit(X[fit], target[fit])
        pred = m.predict(X[ev])
        # вес ssl по предсказанию: 0 если pred<0, 1 если 0..q50, 3 если выше
        wfeed = np.where(
            pred <= 0, 0.0, np.where(pred < np.quantile(pred[pred > 0], 0.5), 1.0, 3.0)
        )
        wrow = wfeed[fid]
        mix = (base * 6 + lines["ssl"] * wrow) / (6 + wrow)
        g = nd(mix)[ev].mean() - nb[ev].mean()
        gain += g / 2
        out.setdefault("F_gate", []).append(
            {
                "gain_ev": round(float(g), 5),
                "share_w0": float((wfeed == 0).mean()),
                "share_w3": float((wfeed == 3).mean()),
                "corr_pred_target": float(np.corrcoef(pred, target[ev])[0, 1]),
            }
        )
    out["F_gate_oof_gain"] = round(float(gain), 5)
    out["F_ssl_x1_uniform_gain"] = float(
        (nd((base * 6 + lines["ssl"]) / 7) - nb).mean()
    )
except Exception as e:
    out["F_gate_error"] = str(e)
out["sec"] = time.time() - t0
json.dump(out, open("logs/fable_val_probe.json", "w"), indent=1)
print(json.dumps(out, indent=1))
