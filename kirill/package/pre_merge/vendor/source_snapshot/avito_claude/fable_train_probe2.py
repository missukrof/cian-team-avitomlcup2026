import numpy as np, json, time

PACK = "work/tmp/avito_claude/packed"


def load(s):
    d = f"{PACK}/{s}"
    meta = json.load(open(f"{d}/meta.json"))
    return {k: np.load(f"{d}/{k}.npy", mmap_mode="r") for k in meta if k != "feeds"}


tr = load("train")
va = load("val")
out = {}
t0 = time.time()
nc = np.asarray(tr["n_cand"])
nh = np.asarray(tr["n_hist"])
co = np.concatenate([[0], np.cumsum(nc, dtype=np.int64)])
ho = np.concatenate([[0], np.cumsum(nh, dtype=np.int64)])
y = np.asarray(tr["c_y"])
pos = np.asarray(tr["c_pos"])
u = np.asarray(tr["user_id"])
ts = np.asarray(tr["timestamp"])
out["train_ts_min_max"] = [int(ts.min()), int(ts.max())]
out["train_ts_mod128_share"] = float((ts % 128 == 0).mean())
# A. пары соседних лент: позиция позитива в истории следующей, новые события, разрыв по времени
order = np.lexsort((ts, u))
us = u[order]
same = (us[1:] == us[:-1]) & (us[1:] != 0)
i1 = order[:-1][same]
i2 = order[1:][same]
rng = np.random.default_rng(1)
sel = rng.choice(len(i1), 40000, replace=False)
h_item = tr["h_item"]
c_item = tr["c_item"]
pos_in_hist = []
new_events = []
gaps = []
depth_vs_gap = []
for k in sel:
    a, b = i1[k], i2[k]
    hb = np.asarray(h_item[ho[b] : ho[b + 1]])
    ha = np.asarray(h_item[ho[a] : ho[a + 1]])
    if len(hb) == 0:
        continue
    gaps.append(int(ts[b] - ts[a]))
    # новые события: префикс hb до первого события, равного ha[0] (история прошлой ленты начинается в новой с некоторой позиции)
    if len(ha):
        m = np.flatnonzero(hb == ha[0])
        nnew = int(m[0]) if len(m) else len(hb)
    else:
        nnew = len(hb)
    new_events.append(nnew)
    ci = np.asarray(c_item[co[a] : co[a + 1]])
    cy = np.asarray(y[co[a] : co[a + 1]])
    for it in ci[cy > 0]:
        m = np.flatnonzero(hb == it)
        if len(m):
            pos_in_hist.append(int(m[0]))
            depth_vs_gap.append((int(m[0]), int(ts[b] - ts[a]), nnew))
pos_in_hist = np.array(pos_in_hist)
new_events = np.array(new_events)
gaps = np.array(gaps)
out["pos_first_occurrence_q"] = np.quantile(
    pos_in_hist, [0.1, 0.25, 0.5, 0.75, 0.9, 0.99]
).tolist()
out["pos_le8_share"] = float((pos_in_hist <= 7).mean())
out["pos_le32_share"] = float((pos_in_hist <= 31).mean())
out["new_events_between_feeds_q"] = np.quantile(
    new_events, [0.1, 0.25, 0.5, 0.75, 0.9]
).tolist()
out["gap_sec_q"] = np.quantile(gaps, [0.1, 0.25, 0.5, 0.75, 0.9]).tolist()
d = np.array(depth_vs_gap)
for lo, hi, name in (
    (0, 600, "gap<10m"),
    (600, 3600, "10m-1h"),
    (3600, 86400, "1h-1d"),
    (86400, 10**9, ">1d"),
):
    m = (d[:, 1] >= lo) & (d[:, 1] < hi)
    if m.sum():
        out[f"pos_median_{name}"] = [
            int(m.sum()),
            float(np.median(d[m, 0])),
            float(np.median(d[m, 2])),
        ]
print("A", time.time() - t0, flush=True)
# B. кривые осмотра по длине ленты: CTR по позиции в корзинах n_cand
L = np.repeat(nc, nc)
P = np.minimum(pos, 299)
curves = {}
for lo, hi in ((5, 20), (21, 50), (51, 100), (101, 200), (201, 10000)):
    m = (L >= lo) & (L <= hi)
    cnt = np.bincount(P[m], minlength=300)
    s = np.bincount(P[m], weights=y[m], minlength=300)
    ctr = s / np.maximum(cnt, 1)
    curves[f"{lo}-{hi}"] = {
        "feeds_share": float(((nc >= lo) & (nc <= hi)).mean()),
        "ctr_pos": [
            round(float(x), 5) for x in ctr[[0, 1, 2, 4, 9, 19, 29, 49, 99, 149, 199]]
        ],
        "n_pos0": int(cnt[0]),
    }
out["exam_by_len"] = curves
print("B", time.time() - t0, flush=True)
# C. f1-f5: связь с позицией прода и с меткой в train (pos<5) и val
f = np.asarray(tr["c_f"]).astype(np.float32)
fv = np.asarray(va["c_f"]).astype(np.float32)
yv = np.asarray(va["c_y"]).astype(np.float64)
rs = rng.choice(len(nc), 100000, replace=False)
res = {}
for j in range(5):
    x = f[:, j]
    q = np.quantile(x[::50], np.linspace(0, 1, 11))
    q[-1] += 1e-6
    b = np.clip(np.searchsorted(q, x, side="right") - 1, 0, 9)
    top = pos < 5
    ctr_tr_top = [float(y[top & (b == k)].mean()) for k in range(10)]
    ctr_tr_all = [float(y[b == k].mean()) for k in range(10)]
    bv = np.clip(np.searchsorted(q, fv[:, j], side="right") - 1, 0, 9)
    ctr_va = [float(yv[bv == k].mean()) for k in range(10)]
    # доля в топ-5 прода по децилю
    top_share = [float(top[b == k].mean()) for k in range(10)]
    # сравнение по корреляции Спирмена f с pos внутри ленты (выборка лент)
    rho = []
    for i in rs[:20000]:
        a, b2 = co[i], co[i + 1]
        if b2 - a < 10:
            continue
        xx = x[a:b2]
        pp = pos[a:b2]
        if xx.std() == 0:
            continue
        rho.append(
            np.corrcoef(np.argsort(np.argsort(xx)), np.argsort(np.argsort(pp)))[0, 1]
        )
    res[f"f{j + 1}"] = {
        "ctr_train_top5_by_decile": [round(v, 4) for v in ctr_tr_top],
        "ctr_train_all_by_decile": [round(v, 4) for v in ctr_tr_all],
        "ctr_val_by_decile": [round(v, 4) for v in ctr_va],
        "top5_share_by_decile": [round(v, 3) for v in top_share],
        "spearman_with_pos_median": float(np.median(rho)),
        "val_mean": float(fv[:, j].mean()),
        "train_mean": float(x.mean()),
    }
out["f_curves"] = res
out["sec"] = time.time() - t0
json.dump(out, open("logs/fable_train_probe2.json", "w"), indent=1)
print(json.dumps(out, indent=1))
