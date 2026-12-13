import numpy as np, json, time, sys

sys.path.insert(0, "work/avito_claude")
from train_nn import Split, ndcg_feed

MSK = 3 * 3600
t0 = time.time()
out = {}
tr = Split("train", stats=True)
va = Split("val", stats=True)
tr.st = np.load("work/tmp/avito_claude/packed/train/c_stats_lag.npy", mmap_mode="r")


def feats_for(sp, feeds, H=64):
    X = []
    Y = []
    G = []
    P = []
    emb = sp.emb
    st = sp.st
    for g, i in enumerate(feeds):
        a, b = sp.c_off[i], sp.c_off[i + 1]
        ha, hb = sp.h_off[i], min(sp.h_off[i + 1], sp.h_off[i] + H)
        ce = np.asarray(sp.a["c_emb"][a:b])
        cv = emb[np.maximum(ce, 0)].astype(np.float32)
        cv[ce < 0] = 0
        cn = cv / (np.linalg.norm(cv, axis=1, keepdims=True) + 1e-6)
        he = np.asarray(sp.a["h_emb"][ha:hb])
        hv = (
            emb[np.maximum(he, 0)].astype(np.float32)
            if hb > ha
            else np.zeros((0, 128), np.float32)
        )
        if hb > ha:
            hv[he < 0] = 0
        hn = hv / (np.linalg.norm(hv, axis=1, keepdims=True) + 1e-6)
        S = cn @ hn.T if hb > ha else np.zeros((b - a, 0), np.float32)
        mx = S.max(1) if S.shape[1] else np.zeros(b - a)
        mx8 = S[:, :8].max(1) if S.shape[1] else np.zeros(b - a)
        mean = S.mean(1) if S.shape[1] else np.zeros(b - a)
        hc = np.asarray(sp.a["h_cat"][ha:hb])
        cc = np.asarray(sp.a["c_cat"][a:b])
        catsh = (cc[:, None] == hc[None, :]).mean(1) if hb > ha else np.zeros(b - a)
        ue = np.asarray(sp.a["user_emb"][i]).astype(np.float32)
        un = ue / (np.linalg.norm(ue) + 1e-6)
        ucos = cn @ un
        f = np.asarray(sp.a["c_f"][a:b]).astype(np.float32)
        s = np.asarray(st[a:b])
        x = np.column_stack(
            [
                mx,
                mx8,
                mean,
                catsh,
                ucos,
                f,
                np.log1p(s[:, 0]),
                np.log1p(s[:, 3]),
                np.log(np.clip(s[:, 5], 1e-2, 1e2)),
                np.log1p(s[:, 16]),
                np.full(b - a, np.log1p(b - a)),
                np.full(b - a, np.log1p(hb - ha)),
            ]
        )
        # центрирование внутри ленты для первых 10 признаков
        x = np.hstack([x, x[:, :10] - x[:, :10].mean(0)])
        X.append(x)
        Y.append(np.asarray(sp.a["c_y"][a:b]))
        G.append(np.full(b - a, g))
    return (
        np.vstack(X).astype(np.float32),
        np.concatenate(Y).astype(np.float32),
        np.concatenate(G),
    )


ts = np.asarray(tr.a["timestamp"]).astype(np.int64)
wd = ((ts + MSK) // 86400 + 3) % 7
wk = np.isin(wd, [5, 6])
hour = ((ts + MSK) % 86400) // 3600
rng = np.random.default_rng(0)
# обучение: будни 12-14.09 и 17-18.09 (чтобы lag-статистики были не пустые), 60k лент; оценка: будни и выходные (19.09 сб, 13.09 вс), по 25k
day = (ts + MSK) // 86400
d0 = day.min()
tr_wkday = np.flatnonzero(~wk & np.isin(day - d0, [6, 7, 8, 11, 12]))
ev_wkday = np.flatnonzero(~wk & np.isin(day - d0, [8, 12]))
ev_wkend = np.flatnonzero(wk & np.isin(day - d0, [7, 13]))
fit = rng.choice(tr_wkday, 60000, replace=False)
fitset = set(fit.tolist())
ev1 = rng.choice([i for i in ev_wkday if i not in fitset], 25000, replace=False)
ev2 = rng.choice(ev_wkend, 25000, replace=False)
print("sel", time.time() - t0, flush=True)
Xf, Yf, Gf = feats_for(tr, fit)
print("feats fit", Xf.shape, time.time() - t0, flush=True)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sc = StandardScaler().fit(Xf)
clf = LogisticRegression(C=1.0, max_iter=300).fit(sc.transform(Xf), Yf)


def evaluate(sp, feeds, label):
    X, Y, G = feats_for(sp, feeds)
    p = clf.decision_function(sc.transform(X))
    nd = []
    rd = []
    for g in range(len(feeds)):
        m = G == g
        nd.append(ndcg_feed(p[m], Y[m].astype(np.float64)))
        rd.append(
            np.mean(
                [
                    ndcg_feed(rng.random(m.sum()), Y[m].astype(np.float64))
                    for _ in range(10)
                ]
            )
        )
    nd = np.array(nd)
    rd = np.array(rd)
    hrs = (
        (np.asarray(sp.a["timestamp"])[feeds].astype(np.int64) + MSK) % 86400
    ) // 3600
    byh = {}
    for h in range(0, 24, 4):
        m = (hrs >= h) & (hrs < h + 4)
        if m.sum() > 300:
            byh[f"{h:02d}-{h + 4:02d}"] = [
                int(m.sum()),
                round(float(nd[m].mean()), 4),
                round(float(nd[m].mean() / rd[m].mean()), 3),
            ]
    r = {
        "feeds": len(feeds),
        "ndcg": round(float(nd.mean()), 4),
        "random": round(float(rd.mean()), 4),
        "lift": round(float(nd.mean() / rd.mean()), 4),
        "se": round(float(nd.std() / np.sqrt(len(nd))), 4),
        "by_hour": byh,
    }
    out[label] = r
    print(label, r, flush=True)


evaluate(tr, ev1, "train_weekday_holdout")
evaluate(tr, ev2, "train_weekend")
# val целиком (рандомизированный порядок) - для масштаба lift простого ранкера
vf = np.arange(len(va))
evaluate(va, vf, "val_all")
tsv = np.asarray(va.a["timestamp"]).astype(np.int64)
q = np.quantile(tsv, [0.25, 0.5, 0.75])
qi = np.searchsorted(q, tsv, side="right")
for k in range(4):
    evaluate(va, np.flatnonzero(qi == k), f"val_q{k + 1}")
out["sec"] = time.time() - t0
json.dump(out, open("logs/fable_weekend_probe.json", "w"), indent=1)
print(json.dumps(out, indent=1))
