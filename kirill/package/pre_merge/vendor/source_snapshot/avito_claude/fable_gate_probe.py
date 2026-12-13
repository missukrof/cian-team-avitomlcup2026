import numpy as np, json, time, sys

sys.path.insert(0, "work/avito_claude")
from train_nn import Split, ndcg_feed

RUNS = "work/avito_claude/runs"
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
half = ts < np.median(ts)
fid = np.repeat(np.arange(n), va.n_cand)
ncand = va.n_cand.astype(float)
nhist = va.n_hist.astype(float)
st = np.asarray(va.st)
cat = np.asarray(va.a["c_cat"])
cold = np.bincount(fid, weights=(st[:, 0] == 0), minlength=n) / ncand
hu0 = np.bincount(fid, weights=(st[:, 16] == 0), minlength=n) / ncand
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


top_agree = np.array(
    [
        len(
            set(np.argsort(-lines["ssl"][co[i] : co[i + 1]])[:5])
            & set(np.argsort(-base[co[i] : co[i + 1]])[:5])
        )
        / 5
        for i in range(n)
    ]
)
X = np.stack(
    [
        np.log1p(ncand),
        np.log1p(nhist),
        cold,
        hu0,
        uid0,
        ncat / ncand,
        ent(lines["ssl"]),
        ent(lines["lag"]),
        ent(base),
        agree(lines["ssl"], lines["lag"]),
        agree(lines["ssl"], lines["main"]),
        agree(lines["ssl"], base),
        top_agree,
    ],
    1,
)
names = [
    "log_ncand",
    "log_nhist",
    "cold",
    "hist_users0",
    "uid0",
    "ncat_frac",
    "ent_ssl",
    "ent_lag",
    "ent_base",
    "agr_ssl_lag",
    "agr_ssl_main",
    "agr_ssl_base",
    "top5_agree",
]
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    HistGradientBoostingClassifier,
)
from sklearn.linear_model import Ridge

nd_lines = {k: nd(v) for k, v in lines.items()}
# (1) гейт веса SSL: цель = прирост от добавления ssl x1 к базе
target = nd((base * 6 + lines["ssl"]) / 7) - nb
out["ssl_x1_uniform_gain"] = float(target.mean())


def run_gate(target, mixfun, label):
    res = {"gain_ev": []}
    gain = 0
    for fit, ev in ((half, ~half), (~half, half)):
        m = HistGradientBoostingRegressor(
            max_iter=200,
            learning_rate=0.03,
            max_leaf_nodes=15,
            min_samples_leaf=100,
            l2_regularization=1.0,
        ).fit(X[fit], target[fit])
        p = m.predict(X[ev])
        res["corr"] = res.get("corr", []) + [float(np.corrcoef(p, target[ev])[0, 1])]
        pred = np.zeros(n)
        pred[ev] = p
        g = nd(mixfun(pred, ev))[ev].mean() - nb[ev].mean()
        gain += g / 2
        res["gain_ev"].append(round(float(g), 5))
    res["oof_gain"] = round(float(gain), 5)
    out[label] = res
    print(label, res, flush=True)


def mix_w(pred, ev, wmax=3.0):
    wfeed = np.zeros(n)
    q = np.quantile(pred[ev][pred[ev] > 0], 0.5) if (pred[ev] > 0).any() else 0
    wf = np.where(pred <= 0, 0.0, np.where(pred < q, 1.0, wmax))
    wfeed[ev] = wf[ev]
    wrow = wfeed[fid]
    return (base * 6 + lines["ssl"] * wrow) / (6 + wrow)


run_gate(target, mix_w, "gate_ssl_weight_0_1_3")
# (2) гейт "какая линия лучше": мультикласс по argmax NDCG линий, смесь = softmax-веса по вероятностям
L = ["lag", "main", "s102", "ssl"]
Y = np.stack([nd_lines[k] for k in L], 1)
best = Y.argmax(1)
res = {"gain_ev": []}
gain = 0
for fit, ev in ((half, ~half), (~half, half)):
    clf = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.03,
        max_leaf_nodes=15,
        min_samples_leaf=100,
        l2_regularization=1.0,
    ).fit(X[fit], best[fit])
    P = clf.predict_proba(X[ev])
    W = np.zeros((n, 4))
    W[ev] = P
    mix = sum(lines[k] * W[fid, j] for j, k in enumerate(L)) / np.maximum(
        W[fid].sum(1), 1e-9
    )
    g = nd(mix)[ev].mean() - nb[ev].mean()
    gain += g / 2
    res["gain_ev"].append(round(float(g), 5))
    res["acc"] = res.get("acc", []) + [float((P.argmax(1) == best[ev]).mean())]
res["oof_gain"] = round(float(gain), 5)
res["best_line_dist"] = np.bincount(best, minlength=4).tolist()
out["gate_best_line_softmax"] = res
print(res, flush=True)
# (3) насколько разброс NDCG по лентам между линиями - шум: корреляция NDCG линий по лентам
out["ndcg_corr_lines"] = {
    f"{a}-{b}": float(np.corrcoef(nd_lines[a], nd_lines[b])[0, 1])
    for a in L
    for b in L
    if a < b
}
# (4) контроль оракула на шуме: оракул между двумя зёрнами одной линии
s0, s1 = ld("ftval_lagc2_s0"), ld("ftval_lagc2_s1")
out["oracle_two_seeds_same_line"] = float(np.maximum(nd(s0), nd(s1)).mean())
out["two_seeds_mean"] = float((nd(s0).mean() + nd(s1).mean()) / 2)
out["two_seeds_avg_scores"] = float(nd((s0 + s1) / 2).mean())
# (5) ранг-смесь: сколько даёт NDCG-оптимальная по лентам смесь без гейта - "лучшая из 5 фикс. весов" по half
out["sec"] = time.time() - t0
json.dump(out, open("logs/fable_gate_probe.json", "w"), indent=1)
print(json.dumps(out, indent=1))
