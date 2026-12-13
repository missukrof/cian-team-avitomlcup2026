import numpy as np, json, time

PACK = "work/tmp/avito_claude/packed"


def load(s):
    d = f"{PACK}/{s}"
    meta = json.load(open(f"{d}/meta.json"))
    return {k: np.load(f"{d}/{k}.npy", mmap_mode="r") for k in meta if k != "feeds"}


tr = load("train")
out = {}
t0 = time.time()
nc = np.asarray(tr["n_cand"])
nh = np.asarray(tr["n_hist"])
co = np.concatenate([[0], np.cumsum(nc, dtype=np.int64)])
ho = np.concatenate([[0], np.cumsum(nh, dtype=np.int64)])
y = np.asarray(tr["c_y"])
npos = np.add.reduceat(y.astype(np.int32), co[:-1])
out["train_feeds"] = int(len(nc))
out["train_feeds_npos0"] = float((npos == 0).mean())
out["train_npos_hist"] = np.bincount(np.minimum(npos, 6), minlength=7).tolist()
out["train_ncand_q"] = np.quantile(nc, [0.1, 0.5, 0.9]).tolist()
out["train_hist_full256"] = float((nh >= 256).mean())
print("npos done", time.time() - t0, flush=True)
# пары лент одного пользователя: позитивы/негативы ранней ленты -> тип события в истории поздней ленты
u = np.asarray(tr["user_id"])
ts = np.asarray(tr["timestamp"])
order = np.lexsort((ts, u))
us = u[order]
same = (us[1:] == us[:-1]) & (us[1:] != 0)
i1 = order[:-1][same]
i2 = order[1:][same]  # соседние по времени ленты одного пользователя
out["train_user_feed_pairs"] = int(len(i1))
rng = np.random.default_rng(0)
sel = rng.choice(len(i1), min(40000, len(i1)), replace=False)
et_pos = np.zeros(16, np.int64)
et_neg = np.zeros(16, np.int64)
et_all = np.zeros(16, np.int64)
n_pos = n_neg = f_pos = f_neg = 0
h_item = tr["h_item"]
h_et = tr["h_et"]
c_item = tr["c_item"]
for k in sel:
    a, b = i1[k], i2[k]
    hi = np.asarray(h_item[ho[b] : ho[b + 1]])
    he = np.asarray(h_et[ho[b] : ho[b + 1]])
    if len(hi) == 0:
        continue
    et_all += np.bincount(he, minlength=16)[:16]
    ci = np.asarray(c_item[co[a] : co[a + 1]])
    cy = np.asarray(y[co[a] : co[a + 1]])
    srt = np.argsort(hi)
    hs = hi[srt]
    idx = np.searchsorted(hs, ci)
    idx = np.minimum(idx, len(hs) - 1)
    hit = hs[idx] == ci
    n_pos += int((cy > 0).sum())
    n_neg += int((cy == 0).sum())
    f_pos += int((hit & (cy > 0)).sum())
    f_neg += int((hit & (cy == 0)).sum())
    for j in np.flatnonzero(hit):
        # все события этого объявления в истории
        m = hi == ci[j]
        if cy[j] > 0:
            et_pos += np.bincount(he[m], minlength=16)[:16]
        else:
            et_neg += np.bincount(he[m], minlength=16)[:16]
out["pairs_sampled"] = int(len(sel))
out["pos_rows"] = n_pos
out["neg_rows"] = n_neg
out["pos_found_in_next_hist"] = f_pos / max(n_pos, 1)
out["neg_found_in_next_hist"] = f_neg / max(n_neg, 1)
out["et_events_from_pos"] = et_pos[:11].tolist()
out["et_events_from_neg"] = et_neg[:11].tolist()
out["et_all_next_hist"] = et_all[:11].tolist()
with np.errstate(divide="ignore", invalid="ignore"):
    out["et_pos_share_over_all"] = (
        (et_pos[:11] / np.maximum(et_all[:11], 1)).round(4).tolist()
    )
    out["et_pos_over_neg"] = (
        (et_pos[:11] / np.maximum(et_neg[:11], 1)).round(3).tolist()
    )
out["sec"] = time.time() - t0
json.dump(out, open("work/avito_claude/logs/fable_train_probe.json", "w"), indent=1)
print(json.dumps(out, indent=1))
