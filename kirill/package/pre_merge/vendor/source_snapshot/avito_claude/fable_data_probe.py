import numpy as np, json, sys, time

sys.path.insert(0, "work/avito_claude")
PACK = "work/tmp/avito_claude/packed"


def load(s):
    d = f"{PACK}/{s}"
    meta = json.load(open(f"{d}/meta.json"))
    return {k: np.load(f"{d}/{k}.npy", mmap_mode="r") for k in meta if k != "feeds"}


va, te = load("val"), load("test")
out = {}
# 1. пользователи: сколько лент на пользователя в test, пересечение val/test
for name, sp in (("val", va), ("test", te)):
    u = np.asarray(sp["user_id"])
    u = u[u != 0]
    uu, c = np.unique(u, return_counts=True)
    out[f"{name}_feeds"] = int(len(sp["user_id"]))
    out[f"{name}_users_nonzero"] = int(len(uu))
    out[f"{name}_feeds_of_repeat_users"] = int(c[c > 1].sum())
    out[f"{name}_uid0_feeds"] = int((np.asarray(sp["user_id"]) == 0).sum())
common = np.intersect1d(
    np.unique(np.asarray(va["user_id"])), np.unique(np.asarray(te["user_id"]))
)
out["val_test_common_users"] = int(len(common) - (1 if 0 in common else 0))
# 2. кандидаты test, бывшие кандидатами val: CTR в val
cv = np.asarray(va["c_item"]).astype(np.int64)
yv = np.asarray(va["c_y"]).astype(np.float64)
ct = np.asarray(te["c_item"]).astype(np.int64)
u, inv = np.unique(cv, return_inverse=True)
P = np.bincount(inv, weights=yv)
N = np.bincount(inv)
idx = np.searchsorted(u, ct)
idx = np.minimum(idx, len(u) - 1)
hit = u[idx] == ct
out["test_cand_rows"] = int(len(ct))
out["test_cand_seen_in_val"] = float(hit.mean())
out["test_seen_val_pos_rows"] = float((hit & (P[idx] > 0)).mean())
out["test_seen_val_shows_median"] = float(np.median(N[idx][hit]))
# по времени test: децили
ts = np.repeat(np.asarray(te["timestamp"]), np.asarray(te["n_cand"]))
q = np.quantile(ts, [0.3])
out["test_seen_val_public"] = float(hit[ts < q[0]].mean())
out["test_seen_val_private"] = float(hit[ts >= q[0]].mean())
# то же для val: кандидаты val, бывшие в val раньше (другая лента раньше по времени)
tsv = np.repeat(np.asarray(va["timestamp"]), np.asarray(va["n_cand"]))
# 3. история: уникальные объявления, длина, повторы
for name, sp in (("val", va), ("test", te)):
    nh = np.asarray(sp["n_hist"])
    out[f"{name}_hist_full256"] = float((nh >= 256).mean())
    out[f"{name}_hist0"] = float((nh == 0).mean())
    hi = np.asarray(sp["h_item"])
    ho = np.concatenate([[0], np.cumsum(nh)])
    uniq = []
    for i in range(0, len(nh), max(1, len(nh) // 3000)):
        a, b = ho[i], ho[i + 1]
        if b > a:
            uniq.append(len(np.unique(hi[a:b])) / (b - a))
    out[f"{name}_hist_unique_share_sample"] = float(np.mean(uniq))
    et = np.asarray(sp["h_et"])
    out[f"{name}_et_dist"] = np.bincount(et, minlength=11)[:11].tolist()
    src = np.asarray(sp["h_src"])
    out[f"{name}_src_dist"] = np.bincount(src, minlength=13)[:13].tolist()
# 4. ленты val: позитивы по типам события? нет меток типа. Доля лент с 1 позитивом и распределение n_cand
ncv = np.asarray(va["n_cand"])
co = np.concatenate([[0], np.cumsum(ncv)])
npos = np.add.reduceat(yv, co[:-1])
out["val_npos_hist"] = np.bincount(npos.astype(int), minlength=6)[:6].tolist()
out["val_ncand_q"] = np.quantile(ncv, [0.1, 0.5, 0.9]).tolist()
out["test_ncand_q"] = np.quantile(np.asarray(te["n_cand"]), [0.1, 0.5, 0.9]).tolist()
# 5. категории: сколько кандидатов val в категории, которой нет в истории; доля позитивов среди них — уже есть. Пропускаем.
# 6. c_stats val vs test: колонки 0-2 (train/val/test cand counts) - доля test-кандидатов, виденных в test (другие ленты test)
st = np.load(f"{PACK}/test/c_stats.npy", mmap_mode="r")
sv = np.load(f"{PACK}/val/c_stats.npy", mmap_mode="r")
out["test_col2_gt1_share"] = float((np.asarray(st[:, 2]) > 1).mean())
out["val_col1_gt1_share"] = float((np.asarray(sv[:, 1]) > 1).mean())
out["test_col0_0_share"] = float((np.asarray(st[:, 0]) == 0).mean())
out["val_col0_0_share"] = float((np.asarray(sv[:, 0]) == 0).mean())
json.dump(out, open("work/avito_claude/logs/fable_data_probe.json", "w"), indent=1)
print(json.dumps(out, indent=1))
