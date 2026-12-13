import numpy as np, json

PACK = "work/tmp/avito_claude/packed"
MSK = 3 * 3600


def load(s):
    d = f"{PACK}/{s}"
    meta = json.load(open(f"{d}/meta.json"))
    return {k: np.load(f"{d}/{k}.npy", mmap_mode="r") for k in meta if k != "feeds"}


tr, va, te = load("train"), load("val"), load("test")
out = {}
ut = np.asarray(tr["user_id"])
uu, uc = np.unique(ut[ut != 0], return_counts=True)
for name, sp in (("val", va), ("test", te)):
    u = np.asarray(sp["user_id"])
    idx = np.searchsorted(uu, u)
    idx = np.minimum(idx, len(uu) - 1)
    hit = (uu[idx] == u) & (u != 0)
    out[f"{name}_feeds_user_in_train"] = float(hit.mean())
    if name == "test":
        ts = np.asarray(sp["timestamp"])
        b = np.sort(ts)[int(0.3 * len(ts))]
        out["test_public_user_in_train"] = float(hit[ts < b].mean())
        out["test_private_user_in_train"] = float(hit[ts >= b].mean())
        # распределение числа лент train у пользователей test
        out["test_user_train_feeds_q"] = np.quantile(uc[idx[hit]], [0.5, 0.9]).tolist()
        # по дням test
        day = (ts.astype(np.int64) + MSK) // 86400
        out["test_user_in_train_by_day"] = {
            int(d): round(float(hit[day == d].mean()), 3) for d in np.unique(day)
        }
    # история: тип событий, доля пустых эмбеддингов, уникальность
    nh = np.asarray(sp["n_hist"])
    out[f"{name}_nhist_q"] = np.quantile(nh, [0.1, 0.25, 0.5]).tolist()
# пользователи train: сколько лент на пользователя
out["train_users"] = int(len(uu))
out["train_feeds_per_user_q"] = np.quantile(uc, [0.5, 0.9, 0.99]).tolist()
# val/test пользователи с >=2 лентами в train: когда их последняя лента train (дней до val/test)
tst = np.asarray(tr["timestamp"]).astype(np.int64)
last = np.zeros(len(uu), np.int64)
np.maximum.at(last, np.searchsorted(uu, ut[ut != 0]), tst[ut != 0])
for name, sp in (("val", va), ("test", te)):
    u = np.asarray(sp["user_id"])
    idx = np.searchsorted(uu, u)
    idx = np.minimum(idx, len(uu) - 1)
    hit = (uu[idx] == u) & (u != 0)
    gap = (np.asarray(sp["timestamp"]).astype(np.int64)[hit] - last[idx[hit]]) / 86400
    if hit.sum():
        out[f"{name}_days_since_last_train_feed_q"] = (
            np.quantile(gap, [0.1, 0.5, 0.9]).round(2).tolist()
        )
json.dump(out, open("logs/fable_users_probe.json", "w"), indent=1)
print(json.dumps(out, indent=1))
